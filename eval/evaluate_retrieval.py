"""Retrieval evaluation harness for Markdown Answer Desk.

Measures the EXISTING retrieval pipeline -- app.retrieve_debug(), which
app.retrieve() itself calls -- against a labeled test set. It adds no new
retriever, embedding model, reranker, or LLM: every ranked list printed here
is exactly what /api/ask would have received. For "unanswerable" questions
it also calls the real /api/ask route (via Flask's test client) to check
the system abstains instead of forcing an answer, again reusing the
production code path rather than reimplementing any of it.

Usage (from the project root, with the project's virtualenv active):

    python eval/evaluate_retrieval.py
    python eval/evaluate_retrieval.py --verbose
    python eval/evaluate_retrieval.py --category numerical --verbose
    python eval/evaluate_retrieval.py --out eval/results/latest.json
    python eval/evaluate_retrieval.py --no-abstention-check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as backend  # noqa: E402  (reuses retrieve_debug() and the real /api/ask route)

DEFAULT_DATASET = Path(__file__).resolve().parent / "dataset.json"
RANKS = (1, 3, 4)
METHODS = ("bm25", "semantic", "hybrid")


def load_dataset(path: Path):
    items = json.loads(path.read_text(encoding="utf-8"))
    for item in items:
        item.setdefault("expected_chunk", None)
    return items


def rank_of(chunk_id, ranked_ids):
    if chunk_id is None:
        return None
    try:
        return ranked_ids.index(chunk_id) + 1
    except ValueError:
        return None


def hit_at_k(rank, k):
    return rank is not None and rank <= k


def evaluate_question(item, check_abstention=True):
    question = item["question"]
    expected = item.get("expected_chunk")
    category = item.get("category", "uncategorized")

    debug = backend.retrieve_debug(question)
    bm25_ids = debug["bm25_ranked"]
    semantic_ids = debug["semantic_ranked"]
    hybrid_ids = [row[0] for row in debug["hybrid_top"]]

    record = {
        "id": item.get("id"),
        "question": question,
        "category": category,
        "expected_chunk": expected,
        "bm25_ranked": bm25_ids,
        "semantic_ranked": semantic_ids,
        "hybrid_ranked": hybrid_ids,
    }

    if expected is not None:
        ranks = {
            "bm25": rank_of(expected, bm25_ids),
            "semantic": rank_of(expected, semantic_ids),
            "hybrid": rank_of(expected, hybrid_ids),
        }
        record["rank"] = ranks
        for method in METHODS:
            for k in RANKS:
                record[f"{method}_recall@{k}"] = hit_at_k(ranks[method], k)
        record["retrieval_failed"] = not hit_at_k(ranks["hybrid"], 4)
    else:
        record["rank"] = {"bm25": None, "semantic": None, "hybrid": None}
        if check_abstention:
            response = backend.app.test_client().post("/api/ask", json={"question": question})
            payload = response.get_json() or {}
            record["system_answer"] = payload.get("answer")
            record["correctly_abstained"] = payload.get("answer") is None
        else:
            record["system_answer"] = None
            record["correctly_abstained"] = None

    return record


def method_summary(records, method):
    n = len(records)
    out = {"n": n}
    for k in RANKS:
        hits = sum(1 for r in records if r.get(f"{method}_recall@{k}"))
        out[f"recall@{k}"] = (hits / n) if n else 0.0
    return out


def summarize(records):
    answerable = [r for r in records if r["expected_chunk"] is not None]

    overall = {method: method_summary(answerable, method) for method in METHODS}
    overall["n"] = len(answerable)
    overall["retrieval_failures"] = sum(1 for r in answerable if r["retrieval_failed"])

    by_category = {}
    for cat in sorted({r["category"] for r in records}):
        cat_records = [r for r in records if r["category"] == cat]
        cat_answerable = [r for r in cat_records if r["expected_chunk"] is not None]
        if cat_answerable:
            by_category[cat] = {
                "n": len(cat_answerable),
                "unanswerable_category": False,
                **{method: method_summary(cat_answerable, method) for method in METHODS},
            }
        else:
            checked = [r for r in cat_records if r.get("correctly_abstained") is not None]
            by_category[cat] = {
                "n": len(cat_records),
                "unanswerable_category": True,
                "checked": len(checked),
                "correctly_abstained": sum(1 for r in checked if r["correctly_abstained"]),
            }

    return {"overall": overall, "by_category": by_category}


def fmt_pct(x):
    return f"{x * 100:5.1f}%"


def print_question_detail(record):
    print("\nQuestion:")
    print(f"  {record['question']}")
    print(f"Category: {record['category']}")

    if record["expected_chunk"] is not None:
        print(f"Expected chunk: {record['expected_chunk']}")

        for method, label, key in (
            ("bm25", "BM25", "bm25_ranked"),
            ("semantic", "Semantic", "semantic_ranked"),
            ("hybrid", "Hybrid", "hybrid_ranked"),
        ):
            ids = record[key]
            rank = record["rank"][method]
            note = f" (expected chunk rank: {rank})" if rank and rank > 5 else ""
            print(f"\n{label}:{note}")
            if not ids:
                print("  (no candidates)")
            for i, cid in enumerate(ids[:5], 1):
                marker = "  <- CORRECT" if cid == record["expected_chunk"] else ""
                print(f"  {i}. {cid}{marker}")
            if rank is None:
                print(f"  expected chunk not retrieved by {label.lower()}")

        print()
        for k in RANKS:
            row = "  ".join(
                f"{m.capitalize()}: {'PASS' if record[f'{m}_recall@{k}'] else 'FAIL'}" for m in METHODS
            )
            print(f"Recall@{k}:  {row}")
    else:
        print("Expected chunk: (none -- unanswerable)")
        for label, key in (("BM25", "bm25_ranked"), ("Semantic", "semantic_ranked"), ("Hybrid", "hybrid_ranked")):
            ids = record[key][:5]
            print(f"{label} top candidates: {', '.join(ids) if ids else '(none)'}")
        if record["correctly_abstained"] is None:
            print("\nAbstention check: skipped (--no-abstention-check)")
        else:
            status = "PASS" if record["correctly_abstained"] else "FAIL"
            print(f"\nSystem answer: {record['system_answer']!r}")
            print(f"Correctly identified as unanswerable: {status}")


def print_summary(summary):
    overall = summary["overall"]
    print("\n" + "=" * 64)
    print(" RETRIEVAL EVALUATION -- Markdown Answer Desk")
    print("=" * 64)
    print(f"\nAnswerable questions evaluated: {overall['n']}")
    print(f"Retrieval failures (hybrid, expected chunk never reaches Top 4): {overall['retrieval_failures']}")

    print(f"\n{'Method':<10}{'Recall@1':>10}{'Recall@3':>10}{'Recall@4':>10}")
    for method in METHODS:
        m = overall[method]
        print(f"{method.capitalize():<10}{fmt_pct(m['recall@1']):>10}{fmt_pct(m['recall@3']):>10}{fmt_pct(m['recall@4']):>10}")

    print("\n--- By category ---")
    for cat, data in summary["by_category"].items():
        if data["unanswerable_category"]:
            print(f"\n{cat} (n={data['n']}, unanswerable)")
            print(f"  correctly abstained: {data['correctly_abstained']}/{data['checked']}")
        else:
            print(f"\n{cat} (n={data['n']})")
            for method in METHODS:
                m = data[method]
                print(f"  {method:<10}Recall@1 {fmt_pct(m['recall@1'])}  Recall@3 {fmt_pct(m['recall@3'])}  Recall@4 {fmt_pct(m['recall@4'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to the labeled test set JSON.")
    parser.add_argument("--category", type=str, default=None, help="Only run questions in this category.")
    parser.add_argument("--verbose", action="store_true", help="Print per-question retrieval detail.")
    parser.add_argument("--out", type=Path, default=None, help="Write full JSON results (summary + records) to this path.")
    parser.add_argument("--no-abstention-check", action="store_true",
                         help="Skip calling the real /api/ask for unanswerable questions (avoids loading RoBERTa).")
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    if args.category:
        items = [i for i in items if i.get("category") == args.category]
    if not items:
        print(f"No questions matched the given filters in {args.dataset}")
        return

    records = [evaluate_question(item, check_abstention=not args.no_abstention_check) for item in items]
    summary = summarize(records)

    if args.verbose:
        for r in records:
            print_question_detail(r)
            print("-" * 64)

    print_summary(summary)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
        print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
