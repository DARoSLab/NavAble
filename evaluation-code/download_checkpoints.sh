#!/usr/bin/env bash
# Compatibility entry point; PATTERN matches Hugging Face filenames.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python "$repo_dir/tools/download_checkpoints.py" --out-dir "${1:-checkpoints}" --pattern "${2:-*}"
