#!/usr/bin/env bash
# Run the FluWatch ASEAN dashboard on your own computer.
# Usage:  bash run_local.sh
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
streamlit run app.py
