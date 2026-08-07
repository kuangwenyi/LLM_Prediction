#!/usr/bin/env bash
# Reproduce every table, figure, and number in the paper.
set -euo pipefail
cd "$(dirname "$0")/../code"
python 00_run_all.py
