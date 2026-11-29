"""Compare retrieval against generated suggestions and manually checked questions."""
import argparse
import json
import os
import sys
import urllib.request

OFF_TOPIC_QUESTIONS = [
    "Who won the world cup 2025?",
    "Who won?",
    "What is the capital of France?",
]


def request_json(url, payload=None, timeout=120, api_key=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def get_suggestions(url, doc_id=None, api_key=None):
    return request_json(
        url + "/suggested-questions",
        {"doc_id": doc_id},
        timeout=180,
        api_key=api_key,
    )["questions"]


def search(url, question, top_k, doc_id=None, api_key=None):
    try:
        return request_json(
            url + "/search",
            {"question": question, "doc_id": doc_id, "top_k": top_k},
            api_key=api_key,
        )
    except urllib.error.HTTPError as error:
        if error.code == 404:
            try:
                details = json.load(error)
            except json.JSONDecodeError:
                raise error
            finally:
                error.close()
            if details.get("detail") == "No matching documents or indexed chunks found":
                return []
        raise


def has_expected_page(expected_pages, retrieved_pages):
    return bool(set(expected_pages).intersection(retrieved_pages))


def load_cases(path):
    with open(path, encoding="utf-8") as case_file:
        cases = json.load(case_file)
    if not isinstance(cases, list):
        raise ValueError("The evaluation file must contain a JSON array")
    for index, case in enumerate(cases, start=1):
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("question"), str)
            or not case["question"].strip()
            or not isinstance(case.get("answer"), str)
            or not case["answer"].strip()
            or not isinstance(case.get("expected_pages"), list)
            or not case["expected_pages"]
            or any(
                not isinstance(page, int) or isinstance(page, bool) or page < 1
                for page in case["expected_pages"]
            )
        ):
            raise ValueError(
                f"Case {index} needs a question, manually checked answer, and positive integer expected_pages"
            )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default="http://localhost:8000")
    parser.add_argument(
        "--cases",
        help="JSON array of manually checked question/answer/expected_pages cases",
    )
    parser.add_argument(
        "--doc-id",
        help="Limit generated questions and default manual cases to this document",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("API_KEY"),
        help="API key for LAN access (defaults to the API_KEY environment variable)",
    )
    parser.add_argument(
        "--top-k",
        default="1,2,4,8",
        help="Comma-separated retrieval counts to compare (default: 1,2,4,8)",
    )
    args = parser.parse_args()
    url = args.url.rstrip("/")
    try:
        top_ks = sorted({int(value) for value in args.top_k.split(",")})
        if not top_ks or top_ks[0] < 1 or top_ks[-1] > 50:
            raise ValueError("top-k values must be between 1 and 50")
        cases = load_cases(args.cases) if args.cases else []
    except (ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    try:
        stored = request_json(url + "/health", timeout=10, api_key=args.api_key)["chunks_stored"]
    except Exception as error:
        sys.exit(f"Cannot reach the backend at {url}: {error}")
    if stored == 0:
        sys.exit("The database is empty. Upload a PDF first.")
    print(f"Backend OK, {stored} chunks stored.\n")

    try:
        suggestions = get_suggestions(url, args.doc_id, args.api_key)
    except Exception as error:
        sys.exit(f"Could not generate suggested questions: {error}")
    evaluations = [
        {
            "question": item["question"],
            "expected_pages": item["pages"],
            "doc_id": args.doc_id,
            "kind": "generated",
        }
        for item in suggestions
    ]
    evaluations.extend({
        **case,
        "doc_id": case.get("doc_id", args.doc_id),
        "kind": "manual",
    } for case in cases)

    if not cases:
        print(
            "No manual benchmark cases supplied. Generated questions are a smoke test, "
            "not verified ground truth; add checked cases with --cases <file>."
        )
    for top_k in top_ks:
        hits = 0
        print(f"Retrieval at top-k {top_k}")
        print(f"{'result':<8} {'expected':<12} {'retrieved pages':<18} question")
        for case in evaluations:
            results = search(url, case["question"], top_k, case["doc_id"], args.api_key)
            found_pages = {result["page"] for result in results}
            hit = has_expected_page(case["expected_pages"], found_pages)
            hits += hit
            print(
                f"{'HIT' if hit else 'MISS':<8} "
                f"{str(case['expected_pages']):<12} {str(sorted(found_pages)):<18} "
                f"[{case['kind']}] {case['question']}"
            )
            if case["kind"] == "manual":
                print(f"         Verified answer: {case['answer']}")
        if evaluations:
            print(f"         page hit rate: {hits}/{len(evaluations)}\n")

    distances = []
    for question in OFF_TOPIC_QUESTIONS:
        results = search(url, question, max(top_ks), api_key=args.api_key)
        if results:
            distances.append(min(result["distance"] for result in results))
    if distances:
        print(f"Closest off-topic distance at top-k {max(top_ks)}: {min(distances):.3f}")


if __name__ == "__main__":
    main()
