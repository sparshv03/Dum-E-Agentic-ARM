#!/usr/bin/env bash
# Starts the dashboard with the project's venv and opens it in the browser.
# API keys: put lines like  OPENCODE_API_KEY=...  in the repo's .env (see .env.example) - apps started
# from the desktop menu don't see the exports in your ~/.bashrc.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
if [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi
exec ./viam_venv/bin/python ui/server.py "$@"
