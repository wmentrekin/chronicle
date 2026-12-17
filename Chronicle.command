#!/bin/bash
# Double-click this file in Finder to open Chronicle in your browser.
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "Chronicle needs uv. Install it with:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "Then double-click Chronicle.command again."
  read -r -p "Press Return to close this window."
  exit 1
fi
uv run chronicle ui
status=$?
if [ $status -ne 0 ]; then
  read -r -p "Chronicle stopped with an error. Press Return to close this window."
fi
