#!/usr/bin/env bash
set +x
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: start_lichess_bot.sh BOT_DIRECTORY CONFIG_FILE STATE_DIRECTORY" >&2
    exit 2
fi

bot_dir=$1
config_file=$2
state_dir=$3
if [[ $bot_dir != /* || $config_file != /* || $state_dir != /* ]]; then
    echo "Bot, configuration and state paths must be absolute." >&2
    exit 2
fi
if [[ ! -x "$bot_dir/.venv/bin/python" || ! -f "$bot_dir/lichess-bot.py" || ! -f "$config_file" || ! -d "$state_dir" ]]; then
    echo "Bot interpreter, entry point, configuration, or state directory is missing." >&2
    exit 1
fi

unset LICHESS_BOT_TOKEN
if ! token=$(CLOUDSDK_CORE_LOG_HTTP=false CLOUDSDK_CORE_VERBOSITY=error gcloud secrets versions access latest \
    --project=v7p3r-lichess-bot --secret=lichess-bot-token --quiet); then
    echo "Secret retrieval failed; check the VM identity, IAM and network." >&2
    exit 1
fi
if [[ ! $token =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Secret is empty or has an invalid token format." >&2
    exit 1
fi

export LICHESS_BOT_TOKEN=$token
unset token
cd "$state_dir"
exec "$bot_dir/.venv/bin/python" "$bot_dir/lichess-bot.py" --config "$config_file"
