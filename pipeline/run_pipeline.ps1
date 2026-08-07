# Reproduce every table, figure, and number in the paper.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\code")
python 00_run_all.py
