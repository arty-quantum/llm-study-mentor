# llm_study_mentor

**llm_study_mentor** is a Docker-first reference project for building a simple, local **Study Mentor / Docs Copilot** on top of your own document library.

You can use it with any subject area — for example:

- University notes for **Physics** and **Chemistry**
- PDFs of **Linear Algebra** or **Calculus** textbooks
- Internal training material for a team or company

This version of the project focuses on one clear capability:

> Store your documents in MinIO → build a vector index with embeddings →  
> → ask questions via a CLI and get answers backed by retrieved context from your own docs,  
> optionally using a small Hugging Face LLM (TinyLlama) locally.

There is **no web UI** and **no fine-tuning** built in yet. The goal is to provide a clean, understandable baseline that you can run as-is, or extend in your own branches (e.g., to add LoRA/QLoRA training or a web interface).

---

## 1. What This Project Does

At a high level, `llm_study_mentor` lets you:

1. Run a **MinIO** server locally (via Docker) and treat it as your personal S3 for documents.
2. Upload PDFs / `.txt` / `.md` files to a MinIO bucket (e.g. course material for Physics and Chemistry).
3. Run an **ingestion pipeline** that:
   - Reads documents from MinIO,
   - Extracts text,
   - Splits text into overlapping chunks,
   - Creates embeddings for each chunk using a sentence-transformers model,
   - Stores chunks + embeddings in **ChromaDB** (a local vector database).
4. Use a **RAG (Retrieval-Augmented Generation) CLI** that:
   - Embeds your question,
   - Retrieves the most relevant chunks from Chroma,
   - Shows you which docs/pages those chunks came from,
   - Optionally calls a local Hugging Face LLM (TinyLlama) and asks it to answer using the retrieved context.

Everything runs inside containers, so you don’t need to manage a Python virtual environment on your host.

Typical example:

> “I have two buckets of lecture notes in MinIO — `Physics/` and `Chemistry/` — and I want to ask:  
> ‘Explain Gauss’s law as it is presented in this corpus.’  
> The CLI prints the relevant textbook passages and, if you enable generation, a short summary answer.”

---

## 2. High-Level Architecture

Data and control flow in this repo:

1. **Documents in MinIO**
   - You upload your PDF/text files into a MinIO bucket (default name: `docs`).
   - You can organize them under prefixes like `Physics/`, `Chemistry/`, `LinearAlgebra/`.

2. **Ingestion pipeline (inside the `app` container)**
   - Lists objects in the `docs` bucket (optionally limited by a prefix, e.g. `Physics/`).
   - Streams each object from MinIO.
   - Extracts text (from PDF, plain text, or markdown).
   - Breaks the text into overlapping chunks (configurable size and overlap).
   - Embeds each chunk using a Sentence-Transformers model.
   - Stores chunks and embeddings in a local **ChromaDB** index under `data/vector_store/`.

3. **RAG query engine (also in the `app` container)**
   - Reads your question from CLI arguments (or prompts interactively).
   - Embeds the question with the same embedding model.
   - Queries Chroma for top-k nearest chunks.
   - Prints the retrieved chunks, showing the MinIO object key (e.g. `Physics/Electromagnetism/lecture_01.pdf`), page number, and chunk index.
   - Optionally constructs a prompt including those chunks and calls a Hugging Face LLM (TinyLlama) to generate a short answer.

The intention is that the code is readable and modifiable, so you can later plug in your own models, add fine-tuning, or build an HTTP API on top.

---

## 3. Project Layout

Assuming the repo directory is named `llm_study_mentor/`:

```text
llm_study_mentor/
  README.md

  config/
    app_config.example.yaml     # Example configuration
    app_config.yaml             # Main config (can be customized)

  data/
    eval/                       # Reserved for evaluation outputs if you add them
    lora_datasets/              # Reserved for future fine-tuning datasets if you add them
    processed/                  # Optional space for intermediate processed data
    raw_docs/                   # Optional local-source docs (if you implement local mode)
    vector_store/               # Persistent ChromaDB index lives here

  docker/
    .env                        # Local Docker env file (NOT committed to Git)
    .env.example                # Template for Docker env
    docker-compose.yml          # Defines MinIO + app services
    Dockerfile                  # Builds the Python app image

  scripts/
    run_ingest.sh               # Shell wrapper: run ingestion inside the app container
    run_rag_cli.sh              # Shell wrapper: run RAG CLI inside the app container
    # (You can add more helper scripts here as needed)

  src/
    core/
      __init__.py
      config.py                 # YAML-backed configuration loader
      minio_utils.py            # MinIO client & helpers for listing/reading objects

    evaluation/
      __init__.py               # Placeholder (you can add eval scripts here later)

    ingestion/
      __init__.py
      chunking.py               # Functions to split text into fixed-size overlapping chunks
      ingest_docs.py            # Main ingestion logic and CLI entry point

    rag/
      __init__.py
      embeddings.py             # Wrapper around sentence-transformers for embedding text
      query_engine.py           # Main RAG query CLI: retrieval + optional generation
```

Nothing in the code depends on the repo folder name, so you can rename it if you want. The layout is designed so that adding new modules (e.g., `src/training/` or `src/web/`) is straightforward.

---

## 4. Tech Stack

- **Language**: Python 3.10 (inside Docker)
- **Object Storage**: MinIO (S3-compatible)
- **Vector Store**: ChromaDB (embedded, persisted under `data/vector_store/`)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **LLMs (used in this repo)**:
  - **Small model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (works on CPU; used when you pass `--small-model`)
  - **Base model name** (config placeholder): `mistralai/Mistral-7B-Instruct-v0.2` (for users who later want to use a larger model)
- **Infra**:
  - Docker + docker-compose for reproducible environment
  - Hugging Face Hub for model downloads on first run

You do **not** need to manage any host venv; everything runs inside containers built from `docker/Dockerfile`.

---

## 5. Configuration (`config/app_config.yaml`)

The main configuration file is:

```text
config/app_config.yaml
```

If it does not exist, you can copy from the example:

```bash
cp config/app_config.example.yaml config/app_config.yaml
```

The file is YAML and safe to commit (no secrets). It controls which models are used, how chunking works, and how the app connects to MinIO.

Key sections:

```yaml
app:
  project_name: "LLM Study Mentor"
  environment: "local"    # For future use (e.g., different settings per environment)

models:
  base_model_name: "mistralai/Mistral-7B-Instruct-v0.2"
  small_model_name: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
  device: "auto"          # "cuda", "cpu", or "auto"
  dtype: "bfloat16"       # "float16", "bfloat16", or "float32"
  max_new_tokens: 256
  temperature: 0.3

rag:
  source: "minio"         # "minio" (default); a "local" mode could be added later
  persist_dir: "data/vector_store/default"
  embedding_model_name: "sentence-transformers/all-MiniLM-L6-v2"
  chunk_size: 512
  chunk_overlap: 64
  top_k: 5                # Number of context chunks to retrieve

minio:
  enabled: true
  endpoint: "http://minio:9000"
  access_key_env: "MINIO_ACCESS_KEY"
  secret_key_env: "MINIO_SECRET_KEY"
  region_env: "MINIO_REGION"
  docs_bucket_env: "MINIO_DOCS_BUCKET"
  artifacts_bucket_env: "MINIO_ARTIFACTS_BUCKET"
  docs_prefix: ""         # Example: "Physics/" to ingest only physics notes
```

### How MinIO settings work

- `endpoint` points at the MinIO service inside Docker (`http://minio:9000` from the app container).
- `*_env` tells the Python code **which environment variables** to read for credentials and bucket names.
- Those environment variables are defined in `docker/.env` (see next section).

You can change the bucket names or model names here to adapt the project to your own environment.

---

## 6. Docker Environment (`docker/.env`)

Docker-related environment variables live in:

```text
docker/.env
```

This file should **not** be committed to Git. Use `docker/.env.example` as a public template and copy it locally:

```bash
cd docker
cp .env.example .env
# Then edit .env as needed
cd ..
```

Typical entries:

```bash
# MinIO root credentials and region
MINIO_ROOT_USER=minioadmin
MINIO_ROOT_PASSWORD=minioadmin
MINIO_REGION=us-east-1

# Access keys for the MinIO client used by the app
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin

# Names of buckets
MINIO_DOCS_BUCKET=docs
MINIO_ARTIFACTS_BUCKET=artifacts
```

The app uses `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_REGION`, `MINIO_DOCS_BUCKET`, and `MINIO_ARTIFACTS_BUCKET` according to the `minio.*_env` values in `app_config.yaml`.

---

## 7. Starting the Stack

From the repo root:

```bash
cd docker
cp .env.example .env   # if you haven't already
# Edit .env to your liking (optional: change user/password or bucket names)
docker compose up -d --build
cd ..
```

This will:

- Build the `app` image using `docker/Dockerfile`.
- Start two containers:
  - `minio` (object storage)
  - `app` (Python code for ingestion and RAG)

By default, you can access:

- MinIO REST/S3 endpoint: `http://localhost:9000`
- MinIO Console UI: `http://localhost:9001`

Log into the console with `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` from `docker/.env`.

---

## 8. Uploading Documents to MinIO

Using the MinIO web console:

1. Visit `http://localhost:9001` in your browser.
2. Log in using `MINIO_ROOT_USER` and `MINIO_ROOT_PASSWORD` from `docker/.env`.
3. Create a bucket named `docs` (or whatever you have set as `MINIO_DOCS_BUCKET`).
4. Upload some documents to that bucket, for example:

   - `Physics/Mechanics/lecture_01.pdf`
   - `Physics/Electromagnetism/notes.txt`
   - `Chemistry/Organic/lecture_03.pdf`
   - `LinearAlgebra/matrix_theory.md`

You do **not** copy these into the Git repo. They live in MinIO’s data volume, managed by Docker.

If you want to limit the ingestion to a specific subject (e.g., only physics notes), you can use prefixes:

- Set `minio.docs_prefix: "Physics/"` in `config/app_config.yaml`; or
- Pass `--prefix "Physics/"` to the ingestion script (see next section).

---

## 9. Ingesting Documents (Building the Vector Index)

The ingestion pipeline is exposed through a shell script:

```bash
./scripts/run_ingest.sh [--reset] [--prefix "SomeFolder/"]
```

### 9.1 Full rebuild

To build or rebuild the entire index from MinIO:

```bash
./scripts/run_ingest.sh --reset
```

This will:

1. Connect to MinIO using credentials from `docker/.env`.
2. List all objects under `MINIO_DOCS_BUCKET` (optionally constrained by `minio.docs_prefix` in `app_config.yaml`).
3. Extract text from each supported file (PDF/text/markdown).
4. Chunk the text into segments (size `rag.chunk_size`, overlap `rag.chunk_overlap`).
5. Embed each chunk with the embedding model in `rag.embedding_model_name`.
6. Store chunks + embeddings in ChromaDB at `rag.persist_dir` (default: `data/vector_store/default`).

The `--reset` flag tells Chroma to drop the existing collection before inserting new entries.

### 9.2 Ingesting only a subset (e.g. Physics only)

If you want to limit ingestion to a specific prefix (e.g. `Physics/`) **without** changing `app_config.yaml`, you can do:

```bash
./scripts/run_ingest.sh --prefix "Physics/" --reset
```

This will only consider objects whose keys begin with `Physics/` in the `docs` bucket.

---

## 10. Querying the Index (RAG CLI)

The RAG query engine is exposed via:

```bash
./scripts/run_rag_cli.sh [--question "Your question"] [--generate] [--small-model]
```

### 10.1 Retrieval-only (no LLM generation)

To retrieve context only:

```bash
./scripts/run_rag_cli.sh   --question "Explain Gauss's law based on these documents."
```

You should see output similar to:

```text
[RAG] query_engine main() starting...
[RAG] Question: Explain Gauss's law based on these documents.
[RAG] Retrieving top_k=5 chunks...
[RAG] Using vector store at: data/vector_store/default
[RAG] Embedding model: sentence-transformers/all-MiniLM-L6-v2
=== Retrieved Context Chunks ===

[Context 0] source=s3://docs/Physics/Electromagnetism/lecture_01.pdf, page=3, chunk=0
--------------------------------------------------------------------------------
<chunk text...>

[Context 1] source=s3://docs/Physics/Electromagnetism/lecture_02.pdf, page=1, chunk=1
--------------------------------------------------------------------------------
<chunk text...>

...

[RAG] Generation disabled (--generate not set). Context retrieval is working.
```

If you omit `--question`, the script will ask interactively:

```bash
./scripts/run_rag_cli.sh
Enter your question:
```

### 10.2 Retrieval + generation (TinyLlama)

If you want the system to also generate an answer using the retrieved chunks:

```bash
./scripts/run_rag_cli.sh   --question "Explain Gauss's law based on these documents."   --generate   --small-model
```

What happens:

1. The script uses the same retrieval process as above.
2. It builds a prompt that includes the retrieved context and your question.
3. It loads the small model (TinyLlama) from Hugging Face inside the container.
4. It generates an answer, which is printed after the context.

On first run, the TinyLlama model (≈2.2 GB) will be downloaded. Subsequent runs reuse the cached weights inside the container.

You can control:

- How many chunks are retrieved (`rag.top_k`).
- How long the answer is (`models.max_new_tokens`).
- How deterministic or random the answer is (`models.temperature`).

---

## 11. Code Overview (What Each Part Does)

This section explains the main Python modules so you can understand or extend the project.

### 11.1 `src/core/config.py`

- Provides a small wrapper around `config/app_config.yaml`.
- Exposes a `CONFIG` object with a `.get(section, key, default=...)` method.
- All major parts of the code read their settings from this config (e.g. which embedding model to use, where to persist Chroma, which MinIO env variables to look up).

### 11.2 `src/core/minio_utils.py`

- Creates a MinIO client using environment variables defined in `docker/.env`.
- Contains helper functions to:
  - List objects in a bucket under a given prefix.
  - Stream object contents as bytes.
- The ingestion pipeline uses this to read your documents from MinIO, so it does not depend on local files.

### 11.3 `src/ingestion/chunking.py`

- Implements the logic for breaking long document text into smaller overlapping chunks.
- This is important because:
  - Embedding models and LLMs have context length limits.
  - Smaller chunks give better resolution for retrieval.
- Parameters are controlled via `rag.chunk_size` and `rag.chunk_overlap` in `app_config.yaml`.

### 11.4 `src/ingestion/ingest_docs.py`

- Orchestrates the entire ingestion process:
  - Reads configuration and decides which source to use (`minio` for now).
  - Uses `minio_utils` to list and fetch documents.
  - Detects file type (PDF / text / markdown) and extracts text appropriately.
  - Invokes `chunking.py` to split text into chunks.
  - Uses `rag.embeddings.embed_texts` to convert each chunk into a vector.
  - Connects to ChromaDB and inserts chunks + vectors, in batches, into a collection named `"docs"`.

- Exposes a CLI entry point (used by `scripts/run_ingest.sh`) so you can run it from the host without worrying about container commands.

### 11.5 `src/rag/embeddings.py`

- Wraps the Sentence-Transformers model.
- Provides a function like `embed_texts(texts, model_name, batch_size)` that returns a list of embeddings.
- Used both in ingestion (for chunks) and in query (for questions).

### 11.6 `src/rag/query_engine.py`

- Implements the main RAG query logic:
  1. Loads ChromaDB from `rag.persist_dir`.
  2. Embeds the question using the same embedding model configured in `app_config.yaml`.
  3. Runs a nearest-neighbor search in the `"docs"` collection.
  4. Collects the top-k chunks and prints their metadata and text to stdout.
  5. If `--generate` is passed:
     - Loads the LLM specified by `models.small_model_name` or `models.base_model_name`.
     - Builds a prompt combining context and question.
     - Calls the LLM to generate an answer.
     - Prints the answer below the retrieved context.

- It is designed to be easy to modify, for example:
  - You can swap out the model name.
  - You can change the prompt template.
  - You can add logic to call different backends or log queries/results.

---

## 12. Git & Safety Notes

- **Do not commit secrets:**
  - `docker/.env` must stay out of Git.
  - Use `docker/.env.example` as the public template for others.

- **Do not commit large document libraries:**
  - Your actual PDFs and notes live in MinIO’s data volume (outside the repo).
  - The repo is meant for code and small configs only.

- **Vector store contents are optional to version:**
  - Typically, `data/vector_store/` should be in `.gitignore` so each environment can build its own index from MinIO.
  - If you decide to version a small demo index for teaching, keep it small and clearly documented.

---

## 13. Extending the Project

This repository is intentionally minimal and focused on:

- Storing and organizing documents in MinIO.
- Building an embedding-based index with Chroma.
- Querying that index and optionally generating answers with a local Hugging Face LLM.

You can extend it in many directions, for example:

- Add a `src/web/` module with a FastAPI or Streamlit-based UI.
- Add a `src/training/` module to experiment with fine-tuning or LoRA adapters.
- Add evaluation scripts under `src/evaluation/` and store results in `data/eval/`.
- Integrate different embedding models or LLMs by changing the configuration.

The current structure is meant to make such extensions straightforward, without forcing any particular path.

