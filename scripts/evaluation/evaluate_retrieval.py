
import csv
import json
import re
import string
import time
from pathlib import Path

from scripts.hybrid_retrieve import hybrid_search
from scripts.generate_answer import generate_answer


# ---------------- CONFIGURATION ----------------

QA_FILE = Path("data/hotpotqa/qa_data.json")
OUTPUT_DIR = Path("results")

TOP_K = 10
K_VALUES = [1, 3, 5, 10]


# ---------------- HELPER FUNCTIONS ----------------

def document_key(doc):
    """Return the unique key for a retrieved sentence."""
    return str(doc["title_id"]), int(doc["position"])


def normalize_answer(answer):
    """Normalize an answer for basic exact-match evaluation."""
    answer = str(answer or "").lower()
    answer = answer.translate(str.maketrans("", "", string.punctuation))
    answer = re.sub(r"\b(a|an|the)\b", " ", answer)
    return " ".join(answer.split())


def calculate_metrics(results, supporting_ids):
    """Calculate Recall@K and Precision@K for retrieved sentences."""
    gold_ids = {
        (str(item[0]), int(item[1]))
        for item in supporting_ids
    }

    ranked_ids = [document_key(doc) for doc in results]
    metrics = {}

    for k in K_VALUES:
        top_ids = ranked_ids[:k]
        relevant = sum(doc_id in gold_ids for doc_id in top_ids)

        metrics[f"recall@{k}"] = (
            relevant / len(gold_ids) if gold_ids else 0.0
        )
        metrics[f"precision@{k}"] = (
            relevant / len(top_ids) if top_ids else 0.0
        )

    return metrics


def json_safe_document(doc):
    """Convert a retrieved document into a JSON-serializable dictionary."""
    return {
        "title": doc.get("title", ""),
        "title_id": doc["title_id"],
        "position": doc["position"],
        "text": doc.get("text", ""),
        "score": doc.get("score"),
    }


# ---------------- MAIN EVALUATION ----------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not QA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {QA_FILE}")

    with QA_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        print("No questions found in the dataset.")
        return

    results = []
    evaluated = 0
    correct_answers = 0

    metric_totals = {
        f"{metric}@{k}": 0.0
        for k in K_VALUES
        for metric in ("recall", "precision")
    }

    total_questions = len(questions)
    start_time = time.time()

    for number, (question_id, record) in enumerate(
        questions.items(), start=1
    ):
        question = record["question"]
        actual_answer = str(record.get("answer", ""))
        supporting_ids = record.get("supporting_ids", [])

        print(f"\n[{number}/{total_questions}] {question}")

        # 1. Hybrid retrieval: Dense + BM25 + RRF
        retrieved_docs = hybrid_search(
            question,
            top_k=TOP_K,
        )

        # 2. Calculate retrieval metrics
        metrics = calculate_metrics(
            retrieved_docs,
            supporting_ids,
        )

        # 3. Generate an answer using retrieved context
        agent_answer = generate_answer(
            question,
            retrieved_docs,
        )

        # 4. Basic normalized exact-match answer evaluation
        is_correct = (
            normalize_answer(agent_answer)
            == normalize_answer(actual_answer)
        )

        if is_correct:
            correct_answers += 1

        evaluated += 1

        # 5. Store results for this question
        row = {
            "question_id": question_id,
            "question": question,
            "actual_answer": actual_answer,
            "agent_answer": agent_answer,
            "is_correct": is_correct,
            "supporting_ids": supporting_ids,
            "retrieved_ids": [
                {
                    "title_id": doc["title_id"],
                    "position": doc["position"],
                }
                for doc in retrieved_docs
            ],
            "retrieved_context": [
                json_safe_document(doc)
                for doc in retrieved_docs
            ],
            **metrics,
        }

        results.append(row)

        for metric_name, value in metrics.items():
            metric_totals[metric_name] += value

        print(f"Actual answer:    {actual_answer}")
        print(f"Generated answer: {agent_answer}")
        print(f"Correct:          {is_correct}")

        # Save after each question so completed work is preserved
        # if a later API request fails.
        json_path = OUTPUT_DIR / "hybrid_retrieval_results.json"
        csv_path = OUTPUT_DIR / "hybrid_retrieval_results.csv"

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)

        csv_fields = list(results[0].keys())

        with csv_path.open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=csv_fields,
            )
            writer.writeheader()

            for saved_row in results:
                csv_row = saved_row.copy()

                for field in (
                    "supporting_ids",
                    "retrieved_ids",
                    "retrieved_context",
                ):
                    csv_row[field] = json.dumps(
                        csv_row[field],
                        ensure_ascii=False,
                    )

                writer.writerow(csv_row)

    # ---------------- FINAL SUMMARY ----------------

    summary = {
        "questions_evaluated": evaluated,
        "correct_answers": correct_answers,
        "answer_accuracy": (
            correct_answers / evaluated if evaluated else 0.0
        ),
        "retrieval_metrics": {},
        "elapsed_seconds": round(time.time() - start_time, 2),
    }

    for k in K_VALUES:
        summary["retrieval_metrics"][f"Recall@{k}"] = (
            metric_totals[f"recall@{k}"] / evaluated
            if evaluated else 0.0
        )
        summary["retrieval_metrics"][f"Precision@{k}"] = (
            metric_totals[f"precision@{k}"] / evaluated
            if evaluated else 0.0
        )

    summary_path = OUTPUT_DIR / "hybrid_evaluation_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n========== FINAL EVALUATION ==========")
    print(f"Questions evaluated: {evaluated}")
    print(f"Correct answers:     {correct_answers}")
    print(f"Answer accuracy:     {summary['answer_accuracy']:.2%}")

    print("\nRetrieval metrics:")
    for k in K_VALUES:
        print(
            f"Recall@{k}: "
            f"{summary['retrieval_metrics'][f'Recall@{k}']:.2%} | "
            f"Precision@{k}: "
            f"{summary['retrieval_metrics'][f'Precision@{k}']:.2%}"
        )

    print("\nFiles saved:")
    print(f"Detailed JSON: {json_path}")
    print(f"Detailed CSV:  {csv_path}")
    print(f"Summary JSON:  {summary_path}")


if __name__ == "__main__":
    main()
