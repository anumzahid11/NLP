# Customer Support Assistant: Semantic Search + Fine-tuned LLM

An end-to-end NLP project for the **customer support** domain:
text preprocessing and EDA → **Word2Vec trained from scratch** (Gensim) → embedding visualization (PCA / t-SNE)
→ **semantic search** (cosine similarity + **Top2Vec**, top 5 results) → **instruction dataset** (432 examples)
→ **Llama-3.2-1B fine-tuned with Unsloth QLoRA** → base vs fine-tuned evaluation → **Gradio app**.

## Assessment checklist

| Requirement | Where |
|---|---|
| Domain dataset, 500+ documents | `data/collect.py` → `data/raw/support_docs.csv` (1,620 docs, 11 categories, 27 intents) |
| Cleaning, tokenization, stopwords, lemmatization, vocabulary | `src/text_utils.py`, `notebooks/01_preprocessing_eda.ipynb` |
| EDA: word frequencies, document statistics | `notebooks/01_preprocessing_eda.ipynb`, `reports/figures/` |
| Word2Vec from scratch (Skip-gram + CBOW, Gensim) | `notebooks/02_word2vec.ipynb` → `models/word2vec.model` |
| Similarity evaluation, PCA/t-SNE, limitations | `notebooks/02_word2vec.ipynb` |
| Documents → vectors with our embeddings, cosine similarity | `src/search.py`, `notebooks/03_semantic_search.ipynb` |
| Top-5 retrieval with Top2Vec | `notebooks/03_semantic_search.ipynb` → `models/top2vec.model` |
| Instruction dataset, 300+ examples | `notebooks/04_instruction_dataset.ipynb` → `data/instructions/` (432 train / 81 test) |
| LLM 1B–3B fine-tuned with Unsloth LoRA/QLoRA | `notebooks/05_finetune_unsloth.ipynb` (Llama-3.2-1B-Instruct, 4-bit, r=16) |
| Base vs fine-tuned evaluation on unseen questions | `notebooks/06_evaluation.ipynb` → `reports/eval_*.csv` |
| Saved weights / adapters | `models/lora_adapter/` (and optionally the Hugging Face Hub) |
| Working application | `app/app.py` (Gradio) |

## Project structure

```
nlp-semantic-assistant/
├── data/
│   ├── collect.py              # Step 1: download + sample the dataset
│   ├── raw/support_docs.csv    # 1,620 documents (search corpus)
│   ├── processed/              # corpus.csv (tokens), vocab.json
│   └── instructions/           # train.jsonl, test.jsonl
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb     # local
│   ├── 02_word2vec.ipynb              # local
│   ├── 03_semantic_search.ipynb       # local
│   ├── 04_instruction_dataset.ipynb   # local
│   ├── 05_finetune_unsloth.ipynb      # Google Colab, T4 GPU
│   └── 06_evaluation.ipynb            # Google Colab, T4 GPU
├── src/
│   ├── text_utils.py           # preprocessing pipeline
│   ├── search.py               # Word2Vec doc vectors, cosine search, Top2Vec embedder
│   └── prompts.py              # prompt format shared by training, eval and app
├── models/                     # word2vec.model, top2vec.model, lora_adapter/
├── app/app.py                  # Gradio application
├── reports/                    # figures + evaluation results
└── requirements.txt
```

## Setup

**Requirements:** Python 3.10–3.12, git, and a free Google account for Colab (steps 5–6 need a GPU).

```bash
git clone https://github.com/YOUR_USERNAME/nlp-semantic-assistant.git
cd nlp-semantic-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
NLTK data (stopwords, WordNet, punkt) downloads automatically the first time `src/text_utils.py` is imported.

## Reproduce the results

Run every command from the repo root.

| Step | Command / action | Output |
|---|---|---|
| 1. Collect data | `python data/collect.py` | `data/raw/support_docs.csv` |
| 2. Preprocess + EDA | run `notebooks/01_preprocessing_eda.ipynb` | `data/processed/`, figures |
| 3. Word2Vec | run `notebooks/02_word2vec.ipynb` | `models/word2vec.model`, PCA/t-SNE plots |
| 4. Semantic search | run `notebooks/03_semantic_search.ipynb` | `models/top2vec.model` |
| 5. Instruction data | run `notebooks/04_instruction_dataset.ipynb` | `data/instructions/*.jsonl` |
| 6. Push to GitHub | `git add . && git commit -m "data + embeddings" && git push` | Colab can now clone the repo |
| 7. Fine-tune | open `05_finetune_unsloth.ipynb` in Colab (`File → Open notebook → GitHub`), set **Runtime → T4 GPU**, replace `YOUR_USERNAME`, run all | `lora_adapter.zip` downloads |
| 8. Add adapter | unzip into the repo so `models/lora_adapter/adapter_model.safetensors` exists, then commit | |
| 9. Evaluate | run `06_evaluation.ipynb` in Colab (upload `lora_adapter.zip` if it's a new session) | `reports/eval_*.csv` |
| 10. App | `python app/app.py` | http://127.0.0.1:7860 |

Start Jupyter with `jupyter notebook` (or open the notebooks in VS Code).

### Running the app

```bash
python app/app.py --no-llm     # search only: fast, no model download
python app/app.py              # search + fine-tuned LLM (downloads the 1B base model, ~2.5 GB; CPU works but is slow)
python app/app.py --adapter YOUR_HF_USERNAME/llama-3.2-1b-support-lora   # adapter from the Hugging Face Hub
```
On Colab (GPU, fast): `!pip install -q -r requirements.txt` then `!python app/app.py --share` and open the public link.

## Methods

- **Dataset:** [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (26.9k Q&A pairs, CDLA-Sharing-1.0 license). We sample 60 per intent (1,620 documents). Each document is the customer question plus the agent answer.
- **Preprocessing:** lowercase; remove `{{placeholders}}`, URLs, e-mails, digits and punctuation; NLTK tokenization; English stopwords **except negations**; WordNet lemmatization (noun then verb); vocabulary of tokens with frequency ≥ 2.
- **Word2Vec:** Gensim Skip-gram (main) and CBOW (comparison), 100-dim, window 5, min_count 3, 10 negative samples, 30 epochs.
- **Search:** document vector = mean of word vectors; ranking by cosine similarity. Top2Vec uses the same Word2Vec model through a custom `embedding_model` callable, then UMAP + HDBSCAN for topics and cosine similarity for `query_documents`.
- **Instruction data:** questions not in the search corpus, each paired with the top-1 document our search engine retrieves (RAG format) and the reference answer. 16 per intent for training (432), 3 per intent held out (81).
- **Fine-tuning:** `unsloth/Llama-3.2-1B-Instruct`, 4-bit QLoRA, LoRA r=16 / alpha=16 on all attention + MLP projections, 3 epochs, lr 2e-4, effective batch size 16, loss on assistant tokens only.
- **Evaluation:** ROUGE-L and MiniLM semantic similarity against reference answers on the 81 unseen test questions, plus 8 hand-written questions compared side by side.

## Results

_Fill in after running the notebooks._

| Metric | Base | Fine-tuned |
|---|---|---|
| ROUGE-L | | |
| Semantic similarity | | |
| Search P@5 (Word2Vec / Top2Vec) | | |

## Limitations

- Word2Vec on ~1.6k short documents gives noisy vectors for rare words, has no vectors for unseen words or typos, and gives one vector per word regardless of meaning. Averaging ignores word order and negation.
- Bitext data is synthetic and templated, so the model learns one house style and no real store policies.
- A 1B model can still hallucinate. ROUGE rewards template wording, so read the qualitative examples alongside the scores.

## Acknowledgements
Gensim, NLTK, Top2Vec, Unsloth, Hugging Face Transformers/PEFT/TRL, Gradio, Bitext.
