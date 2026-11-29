"""Step 1: collect the domain dataset (customer support).

Downloads the Bitext customer-support dataset from Hugging Face and saves a
balanced sample (60 records per intent, 27 intents = 1,620 documents) as the
search corpus. Each document = customer question + agent answer.

Run from the repo root:
    python data/collect.py
"""
from pathlib import Path

import pandas as pd
from datasets import load_dataset

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
PER_INTENT = 60
SEED = 42
OUT = Path("data/raw/support_docs.csv")


def main() -> None:
    ds = load_dataset(DATASET_ID, split="train")
    full = ds.to_pandas()
    full["source_idx"] = full.index  # keep the original row id so later steps can avoid overlap
    print(f"Full dataset: {full.shape[0]:,} rows, {full['intent'].nunique()} intents")

    corpus = (
        full.groupby("intent")
        .sample(n=PER_INTENT, random_state=SEED)  # balanced: same number per intent
        .sample(frac=1, random_state=SEED)  # shuffle
        .reset_index(drop=True)
    )
    corpus["doc_id"] = corpus.index
    corpus["text"] = corpus["instruction"].str.strip() + " " + corpus["response"].str.strip()

    cols = ["doc_id", "source_idx", "category", "intent", "instruction", "response", "text"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    corpus[cols].to_csv(OUT, index=False)

    print(f"Saved {len(corpus):,} documents to {OUT}")
    print(corpus["category"].value_counts())


if __name__ == "__main__":
    main()
