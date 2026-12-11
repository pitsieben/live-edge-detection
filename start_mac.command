#!/bin/bash
# Double-click to start Slab Scanner (Mac). First run installs everything (10-15 min).
# Packages are re-checked automatically whenever requirements.txt changes (e.g. after git pull).
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Python not found. Install Python 3.11 from python.org."; read -p "Press Enter to close"; exit 1; }
if [ ! -d .venv ]; then
  echo "First start: setting things up, this takes a while..."
  python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip || { rm -rf .venv; read -p "Press Enter to close"; exit 1; }
fi
if ! cmp -s requirements.txt .venv/requirements.installed; then
  echo "Installing / updating packages..."
  .venv/bin/python -m pip install -r requirements.txt \
    || { echo "Install failed, see messages above."; read -p "Press Enter to close"; exit 1; }
  cp requirements.txt .venv/requirements.installed
fi
echo "Starting Slab Scanner... your browser will open. Keep this window open while you work."
.venv/bin/python -m streamlit run app.py
