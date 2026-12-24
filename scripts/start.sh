#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python3 scripts/init_env.py
if docker compose version >/dev/null 2>&1; then
    exec docker compose up --build -d --wait
fi
# Homebrew can have a working Colima VM but no Compose plugin on macOS.
if command -v colima >/dev/null && { [ "$(docker context show)" = colima ] || ! docker info >/dev/null 2>&1; }; then
    colima status >/dev/null 2>&1 || colima start --memory 2 --save-config=false
    exec colima ssh -- docker compose up --build -d --wait
fi
exec docker-compose up --build -d --wait
