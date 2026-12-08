
import csv
import json
import time
from pathlib import Path

from scripts.hybrid_retrieve import hybrid_search


QA_FILE = Path("data/hotpotqa/qa_data.json")
OUTPUT_DIR = Path("results")

TOP_K = 10
K_VALUES = [1, 3, 5, 10]

RESULTS_JSON = OUTPUT_DIR / "retrieval_only_results.json"
RESULTS_CSV = OUTPUT_DIR / "retrieval_only_results.csv"
SUMMARY_JSON = OUTPUT_DIR / "retrieval_only_summary.json"


def document_key(doc):
    """Return the HotpotQA sentence ID."""
    return (
        str(doc.get("title_id", "")),
        int(doc.get("position", -1)),
    )


def parse_supporting_ids(supporting_ids):
    """Convert supporting IDs into comparable tuples."""
    result = set()

    for item in supporting_ids or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            result.add((str(item[0]), int(item[1])))

    return result


def calculate_metrics(retrieved_docs, supporting_ids):
    """Calculate Recall@K and Precision@K."""
    relevant_ids = parse_supporting_ids(supporting_ids)
    metrics = {}

    for k in K_VALUES:
        top_docs = retrieved_docs[:k]
        retrieved_ids = {
            document_key(doc) for doc in top_docs
        }

        relevant_found = len(retrieved_ids & relevant_ids)

        metrics[f"recall@{k}"] = (
            relevant_found / len(relevant_ids)
            if relevant_ids else 0.0
        )

        metrics[f"precision@{k}"] = (
            relevant_found / len(top_docs)
            if top_docs else 0.0
        )

    return metrics


def save_json(path, data):
    """Write JSON through a temporary file."""
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    temp_path.replace(path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not QA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {QA_FILE}")

    with open(QA_FILE, "r", encoding="utf-8") as file:
        qa_data = json.load(file)

    results = []
    totals = {
        f"{metric}@{k}": 0.0
        for k in K_VALUES
        for metric in ("recall", "precision")
    }

    start_time = time.time()
    total_questions = len(qa_data)

    for index, (question_id, item) in enumerate(
        qa_data.items(), start=1
    ):
        question = item.get("question", "")
        supporting_ids = item.get("supporting_ids", [])

        print(
            f"\n[{index}/{total_questions}] {question}",
            flush=True,
        )

        try:
            retrieved_docs = hybrid_search(
                question,
                top_k=TOP_K,
            ) or []
        except Exception as exc:
            # Preserve completed results before stopping.
            save_json(RESULTS_JSON, results)
            raise RuntimeError(
                f"Retrieval failed for question {question_id}"
            ) from exc

        metrics = calculate_metrics(
            retrieved_docs,
            supporting_ids,
        )

        for name, value in metrics.items():
            totals[name] += value

        row = {
            "question_id": question_id,
            "question": question,
            "supporting_ids": supporting_ids,
            "retrieved_ids": [
                list(document_key(doc))
                for doc in retrieved_docs
            ],
            **metrics,
        }

        results.append(row)

        # Save after every question.
        save_json(RESULTS_JSON, results)

        with open(
            RESULTS_CSV,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            fieldnames = list(results[0].keys())
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for result in results:
                writer.writerow({
                    key: (
                        json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (list, dict))
                        else value
                    )
                    for key, value in result.items()
                })

        print(
            "Recall@10: "
            f"{metrics['recall@10']:.2%} | "
            "Precision@10: "
            f"{metrics['precision@10']:.2%}"
        )

    completed = len(results)
    average_metrics = {
        name: value / completed if completed else 0.0
        for name, value in totals.items()
    }

    summary = {
        "total_questions": total_questions,
        "completed_questions": completed,
        "retrieval_method": "Hybrid RRF",
        "top_k": TOP_K,
        "average_metrics": average_metrics,
        "elapsed_seconds": round(time.time() - start_time, 2),
    }

    save_json(SUMMARY_JSON, summary)

    print("\n========== RETRIEVAL EVALUATION ==========")
    print(f"Completed: {completed}/{total_questions}")

    for name, value in average_metrics.items():
        print(f"{name}: {value:.2%}")

    print("\nSaved:")
    print(RESULTS_JSON)
    print(RESULTS_CSV)
    print(SUMMARY_JSON)


if __name__ == "__main__":
    main()
