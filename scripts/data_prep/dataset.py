
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

MAX_QUESTIONS = 100  # Set to None for the full training split

OUTPUT_DIR = Path("data/hotpotqa")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

context_data = {}
qa_data = {}

title_to_id = {}
title_to_sentences = {}
next_title_id = 1
next_context_id = 1

train_data = ds["train"]

if MAX_QUESTIONS is not None:
    train_data = train_data.select(
        range(min(MAX_QUESTIONS, len(train_data)))
    )

for example in tqdm(train_data, desc="Processing HotpotQA"):
    titles = example["context"]["title"]
    sentence_lists = example["context"]["sentences"]

    # Register each unique article once.
    for title, sentences in zip(titles, sentence_lists):
        if title not in title_to_id:
            title_id = str(next_title_id)
            next_title_id += 1

            title_to_id[title] = title_id
            title_to_sentences[title] = sentences

            # One record per sentence.
            for position, sentence in enumerate(sentences):
                context_id = str(next_context_id)
                next_context_id += 1

                context_data[context_id] = {
                    "context_id": context_id,
                    "title_id": title_id,
                    "title": title,
                    "position": position,
                    "text": sentence,
                }
        else:
            # A title should consistently identify the same article.
            if title_to_sentences[title] != sentences:
                raise ValueError(
                    f"Conflicting sentence content for title: {title!r}"
                )

    # Build the ground-truth supporting sentence pairs.
    supporting_ids = []
    fact_titles = example["supporting_facts"]["title"]
    fact_positions = example["supporting_facts"]["sent_id"]

    for title, position in zip(fact_titles, fact_positions):
        sentences = title_to_sentences.get(title)

        if (
            sentences is None
            or not isinstance(position, int)
            or position < 0
            or position >= len(sentences)
        ):
            continue

        pair = [title_to_id[title], position]

        if pair not in supporting_ids:
            supporting_ids.append(pair)

    qa_data[example["id"]] = {
        "question_id": example["id"],
        "question": example["question"],
        "answer": example["answer"],
        "supporting_ids": supporting_ids,
    }

# Save files.
with (OUTPUT_DIR / "context_data.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(context_data, f, ensure_ascii=False, indent=2)

with (OUTPUT_DIR / "qa_data.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(qa_data, f, ensure_ascii=False, indent=2)

print("\nDataset processing completed!")
print(f"Unique sentence records: {len(context_data)}")
print(f"Questions: {len(qa_data)}")
print(f"Unique articles: {len(title_to_id)}")
print(f"Output directory: {OUTPUT_DIR}")
