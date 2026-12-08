
import json
from pathlib import Path

from scripts.hybrid_retrieve import (
    load_contexts,
    dense_search,
    bm25_search,
    reciprocal_rank_fusion,
)

QA_FILE = Path("data/hotpotqa/qa_data.json")

K_VALUES = [1, 3, 5, 10]
CANDIDATE_K = 20


def get_document_key(doc):
    """Return a sentence's unique evaluation key."""

    return (
        str(doc["title_id"]),
        int(doc["position"]),
    )


def calculate_metrics(results, gold_ids):
    """Calculate Recall@K and Precision@K for one question."""

    gold = {
        (str(item[0]), int(item[1]))
        for item in gold_ids
    }

    ranked_ids = [get_document_key(doc) for doc in results]
    metrics = {}

    for k in K_VALUES:
        top_results = ranked_ids[:k]

        relevant = sum(
            1 for document_id in top_results
            if document_id in gold
        )

        recall = relevant / len(gold) if gold else 0.0
        precision = (
            relevant / len(top_results)
            if top_results
            else 0.0
        )

        metrics[k] = {
            "recall": recall,
            "precision": precision,
        }

    return metrics


def main():
    """Compare dense, BM25, and hybrid retrieval."""

    if not QA_FILE.exists():
        raise FileNotFoundError(f"QA file not found: {QA_FILE}")

    with QA_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    contexts = load_contexts()

    methods = ["Dense", "BM25", "Hybrid RRF"]
    totals = {
        method: {
            k: {"recall": 0.0, "precision": 0.0}
            for k in K_VALUES
        }
        for method in methods
    }

    evaluated = 0

    for number, (question_id, record) in enumerate(
        questions.items(), start=1
    ):
        gold_ids = record.get("supporting_ids", [])

        if not gold_ids:
            continue

        question = record["question"]

        # Retrieve candidates from each method.
        dense_results = dense_search(
            question, top_k=CANDIDATE_K
        )

        bm25_results = bm25_search(
            question, contexts, top_k=CANDIDATE_K
        )

        hybrid_results = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
        )

        # Compare the same top-K cutoffs.
        result_sets = {
            "Dense": dense_results,
            "BM25": bm25_results,
            "Hybrid RRF": hybrid_results,
        }

        for method, results in result_sets.items():
            metrics = calculate_metrics(results, gold_ids)

            for k in K_VALUES:
                totals[method][k]["recall"] += metrics[k]["recall"]
                totals[method][k]["precision"] += metrics[k]["precision"]

        evaluated += 1

        if number % 10 == 0:
            print(f"Processed {number}/{len(questions)} questions")

    if evaluated == 0:
        print("No questions could be evaluated.")
        return

    print("\n========== RETRIEVAL COMPARISON ==========")
    print(f"Questions evaluated: {evaluated}")

    print(
        f"\n{'Method':<12} {'K':>3} "
        f"{'Recall':>10} {'Precision':>12}"
    )
    print("-" * 42)

    for method in methods:
        for k in K_VALUES:
            recall = totals[method][k]["recall"] / evaluated
            precision = totals[method][k]["precision"] / evaluated

            print(
                f"{method:<12} {k:>3} "
                f"{recall:>9.2%} {precision:>11.2%}"
            )

        print()


if __name__ == "__main__":
    main()
