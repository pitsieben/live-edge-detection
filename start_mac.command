#!/bin/bash
# Double-click to start Slab Scanner (Mac).
# Uses conda (env "slabscan") if conda is installed, otherwise a local .venv folder.
# The first run installs everything (10-15 min); later runs start in seconds.
cd "$(dirname "$0")"
ENV=slabscan

# Double-clicked scripts don't load your shell profile, so look for conda in the usual places.
CONDA=$(command -v conda)
for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" \
         /opt/miniconda3 /opt/anaconda3 /opt/homebrew/Caskroom/miniconda/base /opt/homebrew/Caskroom/miniforge/base; do
  [ -z "$CONDA" ] && [ -x "$c/bin/conda" ] && CONDA="$c/bin/conda"
done

if [ -n "$CONDA" ]; then
  echo "Using conda environment '$ENV'"
  if ! "$CONDA" env list | grep -qE "^$ENV[[:space:]]"; then
    echo "First start: creating the environment, this takes a while..."
    "$CONDA" env create -f environment.yml || { echo "Setup failed, see messages above."; read -p "Press Enter to close"; exit 1; }
  fi
  PY="$("$CONDA" run -n $ENV python -c 'import sys; print(sys.executable)')"
else
  command -v python3 >/dev/null || { echo "Python not found. Install Python 3.11 from python.org."; read -p "Press Enter to close"; exit 1; }
  if [ ! -d .venv ]; then
    echo "First start: setting things up, this takes a while..."
    python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip \
      && .venv/bin/python -m pip install -r requirements.txt \
      || { echo "Setup failed, see messages above."; rm -rf .venv; read -p "Press Enter to close"; exit 1; }
  fi
  PY=.venv/bin/python
fi

echo "Starting Slab Scanner... your browser will open. Keep this window open while you work."
"$PY" -m streamlit run app.py
