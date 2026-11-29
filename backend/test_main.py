import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.modules["chromadb"] = SimpleNamespace(
    PersistentClient=lambda **kwargs: SimpleNamespace(
        get_or_create_collection=lambda *args, **options: Mock()
    )
)
import main


class ApiReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.api_key = patch.object(main, "API_KEY", "test-key")
        self.api_key.start()
        self.client = TestClient(main.app)
        self.headers = {"X-API-Key": "test-key"}

    def tearDown(self):
        self.api_key.stop()

    def test_blank_questions_are_rejected(self):
        response = self.client.post(
            "/search",
            headers=self.headers,
            json={"question": "   "},
        )
        self.assertEqual(response.status_code, 422)

    def test_api_blocks_non_loopback_clients_without_a_key(self):
        client = TestClient(main.app, client=("192.168.1.25", 54321))
        with patch.object(main, "API_KEY", ""):
            response = client.get("/documents")
        self.assertEqual(response.status_code, 403)

    def test_upload_size_limit_returns_413(self):
        with patch.object(main, "MAX_UPLOAD_BYTES", 10):
            response = self.client.post(
                "/documents",
                headers=self.headers,
                files={"file": ("large.pdf", b"x" * 20, "application/pdf")},
            )
        self.assertEqual(response.status_code, 413)

    def test_malformed_pdf_returns_a_clear_400(self):
        response = self.client.post(
            "/documents",
            headers=self.headers,
            files={"file": ("invalid.pdf", b"not a PDF", "application/pdf")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid or unreadable PDF file")

    def test_search_returns_a_clear_404_when_no_chunks_match(self):
        collection = Mock()
        collection.count.return_value = 1
        with patch.object(main, "collection", collection), patch.object(
            main, "retrieve", side_effect=HTTPException(404, "No matching documents or indexed chunks found")
        ):
            response = self.client.post(
                "/search",
                headers=self.headers,
                json={"question": "question"},
            )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "No matching documents or indexed chunks found",
        )

    def test_unknown_document_is_rejected_before_embedding(self):
        collection = Mock()
        collection.get.return_value = {"ids": []}
        with patch.object(main, "collection", collection), patch.object(main, "embed") as embed:
            with self.assertRaises(HTTPException) as raised:
                main.retrieve("question", "unknown-doc")
        self.assertEqual(raised.exception.status_code, 404)
        embed.assert_not_called()

    def test_upload_rejects_files_over_the_configured_limit(self):
        with patch.object(main, "MAX_UPLOAD_BYTES", 1):
            response = self.client.post(
                "/documents",
                headers=self.headers,
                files={"file": ("large.pdf", b"xx", "application/pdf")},
            )
        self.assertEqual(response.status_code, 413)

    def test_citations_are_limited_to_retrieved_sources_and_unverified_is_explicit(self):
        collection = Mock()
        collection.count.return_value = 1
        matches = [{
            "text": "Retrieved passage.",
            "metadata": {"filename": "paper.pdf", "page": 7},
            "distance": 0.1,
        }]
        model_response = {
            "message": {
                "content": json.dumps({"answer": "A model answer.", "citations": ["S1", "S9"]})
            }
        }
        with (
            patch.object(main, "collection", collection),
            patch.object(main, "retrieve", return_value=matches),
            patch.object(main.ollama, "chat", return_value=model_response),
        ):
            response = self.client.post(
                "/ask",
                headers=self.headers,
                json={"question": "question"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["citations"],
            [{"filename": "paper.pdf", "page": 7}],
        )
        self.assertFalse(response.json()["verified"])

    def test_indexing_failure_removes_previously_added_batches(self):
        fake_reader = Mock(
            is_encrypted=False,
            pages=[Mock(extract_text=Mock(return_value="Extractable text"))],
        )
        collection = Mock()
        collection.add.side_effect = [None, RuntimeError("embedding failed")]
        pieces = ["x" * 100 for _ in range(33)]
        with (
            patch.object(main, "PdfReader", return_value=fake_reader),
            patch.object(main, "chunk_text", return_value=pieces),
            patch.object(main, "embed", return_value=[[0.0] for _ in range(32)]),
            patch.object(main, "collection", collection),
        ):
            with self.assertRaises(HTTPException) as raised:
                main.index_document("paper.pdf", b"pdf bytes")
        self.assertEqual(raised.exception.status_code, 500)
        stored_doc_id = collection.add.call_args_list[0].kwargs["metadatas"][0]["doc_id"]
        collection.delete.assert_called_once_with(where={"doc_id": stored_doc_id})

    def test_page_limit_is_checked_before_extraction(self):
        pages = [Mock(extract_text=Mock(side_effect=AssertionError)) for _ in range(2)]
        fake_reader = Mock(is_encrypted=False, pages=pages)
        with (
            patch.object(main, "MAX_UPLOAD_PAGES", 1),
            patch.object(main, "PdfReader", return_value=fake_reader),
        ):
            with self.assertRaises(HTTPException) as raised:
                main.index_document("paper.pdf", b"pdf bytes")
        self.assertEqual(raised.exception.status_code, 413)

    def test_encrypted_pdf_is_rejected_with_clear_error(self):
        fake_reader = Mock(is_encrypted=True)
        with patch.object(main, "PdfReader", return_value=fake_reader):
            with self.assertRaises(HTTPException) as raised:
                main.index_document("locked.pdf", b"pdf bytes")
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("Encrypted PDFs are not supported", raised.exception.detail)

    def test_image_only_pdf_is_rejected_with_clear_error(self):
        fake_reader = Mock(
            is_encrypted=False,
            pages=[Mock(extract_text=Mock(return_value=None))],
        )
        with patch.object(main, "PdfReader", return_value=fake_reader):
            with self.assertRaises(HTTPException) as raised:
                main.index_document("scanned.pdf", b"pdf bytes")
        self.assertEqual(raised.exception.status_code, 422)
        self.assertIn("require OCR", raised.exception.detail)

    def test_suggested_question_pages_are_validated_and_malformed_items_skipped(self):
        collection = Mock()
        collection.count.return_value = 1
        collection.get.return_value = {
            "documents": ["Indexed passage."],
            "metadatas": [{"filename": "paper.pdf", "page": 2}],
        }
        model_response = {
            "message": {
                "content": json.dumps({"questions": [
                    None,
                    {"question": "Wrong page", "pages": [99]},
                    {"question": "Supported question", "pages": [2, 99, True, 2.0, 10**400]},
                ]})
            }
        }
        with (
            patch.object(main, "collection", collection),
            patch.object(main.ollama, "chat", return_value=model_response),
        ):
            response = self.client.post(
                "/suggested-questions",
                headers=self.headers,
                json={},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["questions"],
            [{"question": "Supported question", "pages": [2]}],
        )


if __name__ == "__main__":
    unittest.main()
