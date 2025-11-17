#!/usr/bin/env bash
set -euo pipefail

# Run ingestion inside the Docker app container.
#
# Default: use MinIO as the source.
#
# Examples:
#   # Ingest everything under config.minio.docs_prefix (if set):
#   ./scripts/run_ingest.sh --reset
#
#   # Ingest only docs under a specific MinIO prefix (e.g. a subset of your library):
#   ./scripts/run_ingest.sh --prefix "Quran/" --reset
#
#   # For tiny local test-only dir (not TB scale):
#   ./scripts/run_ingest.sh --source local --reset

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if ! docker compose -f docker/docker-compose.yml ps app >/dev/null 2>&1; then
  echo "ERROR: Docker compose app service not found or not running."
  echo "Start it with: cd docker && docker compose up -d"
  exit 1
fi

docker compose -f docker/docker-compose.yml exec app \
  python -m src.ingestion.ingest_docs "$@"
