from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

import os

import chromadb
from chromadb.config import Settings

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.core.config import CONFIG
from src.rag.embeddings import embed_texts


def get_chroma_collection(persist_dir: Path, collection_name: str = "docs"):
    """
    Connect to the Chroma persistent client and return the given collection.
    """
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        return client.get_collection(collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not get Chroma collection '{collection_name}'. "
            f"Have you run ingestion?"
        ) from exc


def retrieve_context(question: str, top_k: int) -> Dict[str, Any]:
    """
    Retrieve top_k chunks from the vector store for the given question.
    """
    persist_dir = Path(CONFIG.get("rag", "persist_dir", default="data/vector_store/default"))
    embedding_model_name = CONFIG.get(
        "rag",
        "embedding_model_name",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )

    print(f"[RAG] Using vector store at: {persist_dir}", flush=True)
    print(f"[RAG] Embedding model: {embedding_model_name}", flush=True)

    collection = get_chroma_collection(persist_dir, collection_name="docs")

    question_embedding = embed_texts(
        [question],
        model_name=embedding_model_name,
        batch_size=1,
    )[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
    )

    contexts: List[Dict[str, Any]] = []
    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    for doc, meta in zip(documents[0], metadatas[0]):
        contexts.append({"text": doc, "metadata": meta})

    return {
        "question": question,
        "contexts": contexts,
    }


def build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    """
    Build a simple prompt that includes retrieved context + question.
    """
    context_texts = [ctx["text"] for ctx in contexts]
    context_block = "\n\n---\n\n".join(context_texts)

    prompt = f"""You are a helpful assistant that answers questions using the provided context.
If the answer is not clearly contained in the context, say you don't know.

Context:
{context_block}

Question:
{question}

Answer in a concise and clear way:
"""
    return prompt


def load_base_model(use_small: bool = False) -> Tuple[AutoTokenizer, AutoModelForCausalLM, str]:
    """
    Load the base (or small) HF model for generation.
    """
    base_model_name = CONFIG.get(
        "models",
        "base_model_name",
        default="mistralai/Mistral-7B-Instruct-v0.2",
    )
    small_model_name = CONFIG.get(
        "models",
        "small_model_name",
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    )
    device_pref = CONFIG.get("models", "device", default="auto")
    dtype_str = CONFIG.get("models", "dtype", default="bfloat16")

    model_name = small_model_name if use_small else base_model_name

    if device_pref == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_pref == "cpu":
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)
    if device == "cpu":
        torch_dtype = torch.float32

    hf_token = os.getenv("HF_TOKEN")
    auth_kwargs = {}
    if hf_token:
        auth_kwargs["token"] = hf_token

    print(f"[RAG] Loading model: {model_name} on device={device}, dtype={torch_dtype}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, **auth_kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch_dtype,
        **auth_kwargs,
    ).to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model, device


def generate_answer(
    question: str,
    contexts: List[Dict[str, Any]],
    use_small: bool = False,
) -> str:
    """
    Generate an answer using the base (or small) model with RAG context.
    """
    tokenizer, model, device = load_base_model(use_small=use_small)
    prompt = build_prompt(question, contexts)

    max_new_tokens = int(CONFIG.get("models", "max_new_tokens", default=512))
    temperature = float(CONFIG.get("models", "temperature", default=0.3))

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if full_text.startswith(prompt):
        answer = full_text[len(prompt):].strip()
    else:
        answer = full_text.strip()
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the RAG index (ChromaDB) and optionally generate an answer with the base model.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Question to ask. If omitted, you will be prompted interactively.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of context chunks to retrieve (default: config.rag.top_k).",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="If set, also load the base model and generate an answer.",
    )
    parser.add_argument(
        "--small-model",
        action="store_true",
        help="Use the smaller model (models.small_model_name) instead of the base model.",
    )

    args = parser.parse_args()

    print("[RAG] query_engine main() starting...", flush=True)

    question = args.question
    if not question:
        question = input("Enter your question: ").strip()
    if not question:
        print("[RAG] No question provided, aborting.", flush=True)
        return

    top_k_cfg = int(CONFIG.get("rag", "top_k", default=5))
    top_k = args.top_k or top_k_cfg

    print(f"[RAG] Question: {question}", flush=True)
    print(f"[RAG] Retrieving top_k={top_k} chunks...", flush=True)

    result = retrieve_context(question, top_k=top_k)
    contexts = result["contexts"]

    if not contexts:
        print("[RAG] No context found. Have you run ingestion?", flush=True)
        return

    print("=== Retrieved Context Chunks ===", flush=True)
    for i, ctx in enumerate(contexts):
        meta = ctx["metadata"]
        text = ctx["text"]
        src = meta.get("source", "unknown")
        page = meta.get("page", "n/a")
        chunk_idx = meta.get("chunk_index", "n/a")
        print(f"\n[Context {i}] source={src}, page={page}, chunk={chunk_idx}", flush=True)
        print("-" * 80, flush=True)
        print(text[:1000], flush=True)

    if not args.generate:
        print("\n[RAG] Generation disabled (--generate not set). Context retrieval is working.", flush=True)
        return

    print("\n[RAG] Generating answer using the base model...\n", flush=True)
    answer = generate_answer(question, contexts, use_small=args.small_model)
    print("=== Answer ===", flush=True)
    print(answer, flush=True)
    print("==================", flush=True)


if __name__ == "__main__":
    main()
