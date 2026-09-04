"""QA answer-quality evaluation harness for Markdown Answer Desk.

Complements eval/evaluate_retrieval.py, which only measures whether the right
CHUNK was retrieved. This measures whether the final ANSWER text is correct --
by calling the real /api/ask route (Flask test client), exactly what a user
would get, so no logic is duplicated or reimplemented here.

Retrieval Recall@1/@4 is also reported alongside the QA metrics (reusing
retrieve_debug(), same as evaluate_retrieval.py) specifically so a retrieval
miss is never misread as a QA-model failure, or vice versa -- see the
"retrieval_ok" field on each record.

Usage (from the project root, with the project's virtualenv active):

    python eval/evaluate_qa.py
    python eval/evaluate_qa.py --dataset eval/dataset_reconx.json --verbose
    python eval/evaluate_qa.py --out eval/results/qa_latest.json
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as backend  # noqa: E402  (reuses retrieve_debug() and the real /api/ask route)

DEFAULT_DATASET = Path(__file__).resolve().parent / "dataset_reconx.json"
RANKS = (1, 4)

# -- SQuAD-style normalization, so wording differences that don't change
# meaning (casing, punctuation, "a"/"the") don't count as mismatches. --------
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    text = (text or "").lower()
    text = text.translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    gold_counts = {}
    for t in gold_tokens:
        gold_counts[t] = gold_counts.get(t, 0) + 1
    for t, c in gold_counts.items():
        overlap += min(c, common.get(t, 0))
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def contains_gold(pred: str, gold: str) -> bool:
    """Looser than EM: true if every gold token appears in the prediction.
    The app deliberately widens prose answers to their containing paragraph
    (see extract_paragraph in app.py) rather than returning the minimal
    SQuAD-style span -- a good UX choice, but it means classic EM will read
    as 0 for most correct prose answers by design. This is the metric that
    actually reflects "is the fact in there," and is reported alongside EM
    rather than instead of it, so that design tradeoff doesn't get
    misdiagnosed as a QA-model failure.
    """
    gold_tokens = set(normalize_answer(gold).split())
    if not gold_tokens:
        return False
    pred_tokens = set(normalize_answer(pred).split())
    return gold_tokens <= pred_tokens


def load_dataset(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank_of(chunk_id, ranked_ids):
    if chunk_id is None:
        return None
    try:
        return ranked_ids.index(chunk_id) + 1
    except ValueError:
        return None


def evaluate_question(client, item):
    question = item["question"]
    expected_chunk = item.get("expected_chunk")
    expected_answer = item.get("expected_answer")
    category = item.get("category", "uncategorized")

    debug = backend.retrieve_debug(question)
    hybrid_ids = [row[0] for row in debug["hybrid_top"]]
    retrieval_rank = rank_of(expected_chunk, hybrid_ids)
    retrieval_ok = expected_chunk is None or (retrieval_rank is not None and retrieval_rank <= 4)

    response = client.post("/api/ask", json={"question": question})
    payload = response.get_json() or {}
    system_answer = payload.get("answer")
    system_literal = payload.get("answer_literal")
    confidence = payload.get("confidence")
    returned_chunk = payload.get("chunk_id")

    record = {
        "id": item.get("id"),
        "question": question,
        "category": category,
        "expected_chunk": expected_chunk,
        "expected_answer": expected_answer,
        "retrieval_rank": retrieval_rank,
        "retrieval_ok": retrieval_ok,
        "system_answer": system_answer,
        "system_literal": system_literal,
        "returned_chunk": returned_chunk,
        "confidence": confidence,
    }

    if expected_chunk is None:
        # Unanswerable: correctness is abstention, not text match.
        record["should_abstain"] = True
        record["correctly_abstained"] = system_answer is None
        record["false_positive"] = system_answer is not None
    else:
        record["should_abstain"] = False
        record["answered"] = system_answer is not None
        record["false_negative"] = system_answer is None  # abstained when it shouldn't have
        if expected_answer is not None and system_literal:
            record["exact_match"] = exact_match(system_literal, expected_answer)
            record["f1"] = token_f1(system_literal, expected_answer)
            record["contains_gold"] = contains_gold(system_literal, expected_answer)
        elif expected_answer is not None:
            record["exact_match"] = False
            record["f1"] = 0.0
            record["contains_gold"] = False

    return record


def summarize(records):
    answerable = [r for r in records if not r["should_abstain"]]
    unanswerable = [r for r in records if r["should_abstain"]]
    scored = [r for r in answerable if "exact_match" in r]  # has a gold answer to score against

    summary = {
        "n_total": len(records),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "n_scored_for_em_f1": len(scored),
        "retrieval_recall@1": sum(1 for r in answerable if r["retrieval_rank"] == 1) / len(answerable) if answerable else None,
        "retrieval_recall@4": sum(1 for r in answerable if r["retrieval_ok"]) / len(answerable) if answerable else None,
        "answer_rate": sum(1 for r in answerable if r["answered"]) / len(answerable) if answerable else None,
        "false_negative_rate": sum(1 for r in answerable if r["false_negative"]) / len(answerable) if answerable else None,
        "exact_match": sum(1 for r in scored if r["exact_match"]) / len(scored) if scored else None,
        "f1": sum(r["f1"] for r in scored) / len(scored) if scored else None,
        "contains_gold": sum(1 for r in scored if r["contains_gold"]) / len(scored) if scored else None,
        "no_answer_accuracy": sum(1 for r in unanswerable if r["correctly_abstained"]) / len(unanswerable) if unanswerable else None,
        "false_positive_rate": sum(1 for r in unanswerable if r["false_positive"]) / len(unanswerable) if unanswerable else None,
        "avg_confidence": (
            sum(r["confidence"] for r in records if r["confidence"] is not None)
            / max(1, sum(1 for r in records if r["confidence"] is not None))
        ),
    }
    return summary


def fmt(x, pct=True):
    if x is None:
        return "   n/a"
    return f"{x * 100:5.1f}%" if pct else f"{x:6.3f}"


def print_summary(summary, label):
    print(f"\n=== {label} ===")
    print(f"  Answerable: {summary['n_answerable']}   Unanswerable: {summary['n_unanswerable']}   "
          f"Scored for EM/F1: {summary['n_scored_for_em_f1']}")
    print(f"  Retrieval Recall@1:   {fmt(summary['retrieval_recall@1'])}")
    print(f"  Retrieval Recall@4:   {fmt(summary['retrieval_recall@4'])}")
    print(f"  Answer rate:          {fmt(summary['answer_rate'])}  (of questions that should be answered)")
    print(f"  Exact Match:          {fmt(summary['exact_match'])}")
    print(f"  Token F1:             {fmt(summary['f1'])}")
    print(f"  Contains-gold:        {fmt(summary['contains_gold'])}  (looser than EM -- see contains_gold() docstring)")
    print(f"  No-answer accuracy:   {fmt(summary['no_answer_accuracy'])}")
    print(f"  False-positive rate:  {fmt(summary['false_positive_rate'])}")
    print(f"  Avg confidence:       {fmt(summary['avg_confidence'], pct=False)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--label", type=str, default="RESULT")
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    client = backend.app.test_client()
    records = [evaluate_question(client, item) for item in items]
    summary = summarize(records)

    if args.verbose:
        for r in records:
            print(f"\n[{r['id']}] ({r['category']}) {r['question']}")
            print(f"  expected_chunk={r['expected_chunk']!r}  returned_chunk={r['returned_chunk']!r}  "
                  f"retrieval_rank={r['retrieval_rank']}")
            print(f"  system_literal={r['system_literal']!r}")
            if "exact_match" in r:
                print(f"  expected_answer={r['expected_answer']!r}  EM={r['exact_match']}  F1={r['f1']:.2f}  "
                      f"contains_gold={r['contains_gold']}")
            if r["should_abstain"]:
                print(f"  should_abstain=True  correctly_abstained={r['correctly_abstained']}")
            print(f"  confidence={r['confidence']}")

    print_summary(summary, args.label)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
        print(f"\nFull results written to {args.out}")

    return summary, records


if __name__ == "__main__":
    main()
