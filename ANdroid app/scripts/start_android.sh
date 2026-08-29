#!/data/data/com.termux/files/usr/bin/bash
set -e

cd "$(dirname "$0")/.."

: "${KOA_HOST:=127.0.0.1}"
: "${KOA_PORT:=8000}"

printf 'Starting KOA inference API at http://%s:%s\n' "$KOA_HOST" "$KOA_PORT"
cd backend/python_inference
python run_local.py
