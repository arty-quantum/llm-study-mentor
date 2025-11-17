#!/usr/bin/env bash
set -euo pipefail

# Query the RAG index from inside the Docker app container.
#
# Examples:
#   ./scripts/run_rag_cli.sh --question "Summarize concept X from my library"
#   ./scripts/run_rag_cli.sh --question "Explain topic Y" --generate
#   ./scripts/run_rag_cli.sh --question "Explain Y" --generate --small-model

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if ! docker compose -f docker/docker-compose.yml ps app >/dev/null 2>&1; then
  echo "ERROR: Docker compose app service not found or not running."
  echo "Start it with: cd docker && docker compose up -d"
  exit 1
fi

docker compose -f docker/docker-compose.yml exec app \
  python -m src.rag.query_engine "$@"
