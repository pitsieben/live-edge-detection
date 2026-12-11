#!/bin/bash
# Double-click to start Slab Scanner (Mac). First run installs everything (10-15 min).
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Python not found. Install Python 3.11 from python.org."; read -p "Press Enter to close"; exit 1; }
if [ ! -d .venv ]; then
  echo "First start: setting things up, this takes a while..."
  python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip \
    && .venv/bin/python -m pip install -r requirements.txt \
    || { echo "Install failed, see messages above."; rm -rf .venv; read -p "Press Enter to close"; exit 1; }
fi
echo "Starting Slab Scanner... your browser will open. Keep this window open while you work."
.venv/bin/python -m streamlit run app.py
