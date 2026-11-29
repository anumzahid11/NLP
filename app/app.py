"""Customer Support Assistant: semantic search + fine-tuned LLM (Gradio app).

1. Retrieves the top-5 most similar support documents with our Word2Vec embeddings
   (manual cosine similarity, or Top2Vec).
2. Sends the question + the best document to the fine-tuned Llama-3.2-1B (LoRA adapter)
   to generate an answer.

Run from the repo root:
    python app/app.py                      # local, http://127.0.0.1:7860
    python app/app.py --share              # public link (use this on Colab)
    python app/app.py --no-llm             # search only (no model download, works on any laptop)
    python app/app.py --adapter YOUR_HF_USERNAME/llama-3.2-1b-support-lora
"""
import argparse
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import gradio as gr
import pandas as pd
from gensim.models import Word2Vec

from NLP.src.prompts import build_messages
from NLP.src.search import Word2VecEmbedder, Word2VecSearch

BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct"

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", default=str(ROOT / "models/lora_adapter"),
                    help="Local folder or Hugging Face repo id of the LoRA adapter")
parser.add_argument("--no-llm", action="store_true", help="Only run semantic search")
parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
parser.add_argument("--port", type=int, default=7860)
args = parser.parse_args()

# ---------- retrieval ----------
corpus = pd.read_csv(ROOT / "data/raw/support_docs.csv")
wv = Word2Vec.load(str(ROOT / "models/word2vec.model")).wv
w2v_engine = Word2VecSearch(wv, corpus)

top2vec_model = None
if (ROOT / "models/top2vec.model").exists():
    from top2vec import Top2Vec
    top2vec_model = Top2Vec.load(str(ROOT / "models/top2vec.model"))
    top2vec_model.set_embedding_model(Word2VecEmbedder(wv))  # custom embedders must be re-attached after loading


def retrieve(query: str, method: str, k: int = 5) -> pd.DataFrame:
    if method == "Top2Vec" and top2vec_model is not None:
        _, scores, ids = top2vec_model.query_documents(query, num_docs=k)
        res = corpus.set_index("doc_id").loc[list(ids)].reset_index()
        res.insert(0, "score", [round(float(s), 4) for s in scores])
        res.insert(0, "rank", range(1, len(res) + 1))
        return res
    return w2v_engine.search(query, k=k)


# ---------- generation ----------
@lru_cache(maxsize=1)
def load_llm():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, args.adapter).to(device).eval()
    return model, tokenizer, device


def generate_answer(question: str, context: str, max_new_tokens: int = 300) -> str:
    import torch
    model, tokenizer, device = load_llm()
    msgs = build_messages(question, context)
    inputs = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------- UI ----------
def answer(query: str, method: str, use_llm: bool):
    if not query.strip():
        return "Please type a question.", pd.DataFrame()
    results = retrieve(query, method)
    table = results[["rank", "score", "category", "intent", "instruction", "response"]]
    if args.no_llm or not use_llm:
        reply = f"**Best match ({results.iloc[0]['intent']}):**\n\n{results.iloc[0]['response']}"
    else:
        reply = generate_answer(query, results.iloc[0]["response"])
    return reply, table


with gr.Blocks(title="Customer Support Assistant") as demo:
    gr.Markdown("# 🛎️ Customer Support Assistant\n"
                "Semantic search over 1,620 support documents (our Word2Vec embeddings) + a Llama-3.2-1B model "
                "fine-tuned with Unsloth QLoRA.")
    with gr.Row():
        query = gr.Textbox(label="Your question", placeholder="e.g. I was charged twice for my order", scale=4)
        method = gr.Radio(["Word2Vec cosine", "Top2Vec"], value="Word2Vec cosine", label="Search method", scale=1)
    use_llm = gr.Checkbox(value=not args.no_llm, interactive=not args.no_llm,
                          label="Generate an answer with the fine-tuned LLM (slow on CPU)")
    btn = gr.Button("Ask", variant="primary")
    reply = gr.Markdown(label="Answer")
    table = gr.Dataframe(label="Top 5 retrieved documents", wrap=True)
    gr.Examples(["I want my money back for a damaged item", "how do I change my delivery address",
                 "I forgot my password", "where can I download my invoice", "I want to talk to a real person"],
                inputs=query)
    btn.click(answer, [query, method, use_llm], [reply, table])
    query.submit(answer, [query, method, use_llm], [reply, table])

if __name__ == "__main__":
    demo.launch(share=args.share, server_port=args.port)
