import io
import json
import unittest
import urllib.error
from unittest.mock import patch

import eval as retrieval_eval


class RetrievalEvaluationTests(unittest.TestCase):
    def test_nonempty_results_are_not_a_page_hit_unless_expected_page_is_present(self):
        self.assertTrue(retrieval_eval.has_expected_page([3, 5], {2, 5}))
        self.assertFalse(retrieval_eval.has_expected_page([3, 5], {1, 2, 4}))

    def test_manual_cases_require_a_checked_answer_and_expected_pages(self):
        content = json.dumps([
            {"question": "What is defined?", "answer": "A checked answer.", "expected_pages": [2]}
        ])
        with io.StringIO(content) as cases:
            with patch("builtins.open", return_value=cases):
                loaded = retrieval_eval.load_cases("unused.json")
        self.assertEqual(loaded[0]["expected_pages"], [2])

        invalid = json.dumps([{"question": "What is defined?", "expected_pages": [2]}])
        with io.StringIO(invalid) as cases:
            with patch("builtins.open", return_value=cases):
                with self.assertRaisesRegex(ValueError, "manually checked answer"):
                    retrieval_eval.load_cases("unused.json")

    def test_empty_retrieval_404_is_treated_as_no_results(self):
        response = io.BytesIO(
            b'{"detail":"No matching documents or indexed chunks found"}'
        )
        error = urllib.error.HTTPError(
            "http://localhost/search", 404, "Not Found", {}, response
        )
        with patch.object(retrieval_eval, "request_json", side_effect=error):
            self.assertEqual(retrieval_eval.search("http://localhost", "query", 4), [])


if __name__ == "__main__":
    unittest.main()
