#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
exec python -m streamlit run demo_app.py \
  --server.address=0.0.0.0 \
  --server.port="${PORT:-8501}" \
  --server.headless=true \
  --server.maxMessageSize=1 \
  --server.fileWatcherType=none \
  --browser.gatherUsageStats=false \
  --theme.base=light \
  --theme.primaryColor='#5242A4' \
  --theme.backgroundColor='#FBFAFD' \
  --theme.secondaryBackgroundColor='#F1EEF8' \
  --theme.textColor='#252139'
