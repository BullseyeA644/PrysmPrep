"""Compare retrieval modes on labeled queries and optionally review Gemini answers."""

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean

from src.config import (
    BASE_DIR,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_RERANKER_MODEL,
    DEMO_CSV_PATH,
)
from src.ingestion import ingest_csv
from src.llm import generate_answer
from src.vector_store import build_index, search_chunks


REVIEW_CRITERIA = {
    "faithfulness": "Are the answer's factual claims supported by their cited passages?",
    "context_relevance": "Does the retrieved context contain the evidence the question calls for?",
    "answer_relevance": "Does the answer directly and sufficiently address the question?",
}


def retrieval_scores(results, relevant_ids):
    retrieved_ids = {item["id"] for item in results}
    matches = len(retrieved_ids & relevant_ids)
    return {
        "precision": matches / len(retrieved_ids) if retrieved_ids else 0.0,
        "recall": matches / len(relevant_ids),
    }


def review_answer(query, results, answer):
    print(f"\nQuestion: {query}", file=sys.stderr)
    for number, item in enumerate(results, start=1):
        print(f"[S{number}] {item['text']}", file=sys.stderr)
    print(f"\nAnswer: {answer}", file=sys.stderr)
    scores = {}
    for metric, criterion in REVIEW_CRITERIA.items():
        print(f"{criterion} (0 = no, 0.5 = partly, 1 = yes): ", file=sys.stderr, end="", flush=True)
        rating = sys.stdin.readline().strip()
        while rating not in {"0", "0.5", "1"}:
            if not rating:
                raise ValueError("Review ended before all ratings were entered.")
            print("Enter 0, 0.5, or 1: ", file=sys.stderr, end="", flush=True)
            rating = sys.stdin.readline().strip()
        scores[metric] = float(rating)
    return scores


def load_benchmark(chunks_path, cases_path):
    if chunks_path:
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
    else:
        chunks, _, document = ingest_csv(DEMO_CSV_PATH.read_bytes(), DEMO_CSV_PATH.name)
        cases = json.loads((BASE_DIR / "data" / "demo_evaluation.json").read_text(encoding="utf-8"))
        for case in cases:
            case["relevant_ids"] = [f"{document['doc_id']}-row{row}" for row in case.pop("relevant_rows")]

    chunks_by_id = {chunk["id"]: chunk for chunk in chunks}
    if not cases or not chunks or len(chunks_by_id) != len(chunks):
        raise ValueError("Use a non-empty corpus with unique chunk IDs and at least one labeled case.")
    for case in cases:
        query = case["query"]
        subject, year = case.get("subject"), case.get("year")
        relevant = set(case["relevant_ids"])
        if not query.strip() or not relevant or relevant - chunks_by_id.keys():
            raise ValueError(f"Invalid query or relevant IDs: {query!r}")
        if any(
            (subject and chunks_by_id[chunk_id].get("subject") != subject)
            or (year is not None and chunks_by_id[chunk_id].get("year") != year)
            for chunk_id in relevant
        ):
            raise ValueError(f"Relevant IDs conflict with filters for {query!r}")
    return chunks, cases


def evaluate(chunks, cases, embedding_model, reranker, top_k, answer_review=None):
    index = build_index(chunks, embedding_model)
    report = {"top_k": top_k, "query_count": len(cases), "modes": {}}
    for mode, ranker in (("embedding", None), ("reranked", reranker)):
        if mode == "reranked" and ranker is None:
            continue
        rows = []
        for case in cases:
            query = case["query"]
            results = search_chunks(
                query, embedding_model, index, chunks, top_k=top_k,
                subject=case.get("subject"), year=case.get("year"), reranker=ranker,
            )
            scores = retrieval_scores(results, set(case["relevant_ids"]))
            if answer_review:
                scores.update(answer_review(query, results))
            rows.append({"query": query, "retrieved_ids": [item["id"] for item in results], "scores": scores})
        averages = {metric: mean(row["scores"][metric] for row in rows) for metric in rows[0]["scores"]}
        report["modes"][mode] = {"averages": averages, "queries": rows}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, help="Corpus JSON, such as storage/chunks.json")
    parser.add_argument("--cases", type=Path, help="JSON queries and relevant chunk IDs for a custom corpus")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--embedding-only", action="store_true")
    parser.add_argument("--review-answers", action="store_true", help="Generate Gemini answers and score them interactively")
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    args = parser.parse_args()
    if args.top_k < 1 or bool(args.chunks) != bool(args.cases):
        parser.error("Provide a positive --top-k and pass --chunks and --cases together.")

    answer_review = None
    if args.review_answers:
        from dotenv import load_dotenv

        load_dotenv(BASE_DIR / ".env")
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            parser.error("--review-answers requires GEMINI_API_KEY.")

        def answer_review(query, results):
            if not results:
                return {metric: 0.0 for metric in REVIEW_CRITERIA}
            answer = generate_answer(query, results, api_key, args.gemini_model)
            return review_answer(query, results, answer)

    try:
        chunks, cases = load_benchmark(args.chunks, args.cases)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedding_model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL)
    reranker = None if args.embedding_only else CrossEncoder(DEFAULT_RERANKER_MODEL)
    report = evaluate(chunks, cases, embedding_model, reranker, args.top_k, answer_review)
    report["models"] = {"embedding": DEFAULT_EMBEDDING_MODEL}
    if reranker is not None:
        report["models"]["reranker"] = DEFAULT_RERANKER_MODEL
    if answer_review:
        report["models"]["generation"] = args.gemini_model
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
