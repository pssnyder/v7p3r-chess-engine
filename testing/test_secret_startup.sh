#!/usr/bin/env bash
set -euo pipefail

root=$(mktemp -d)
trap 'rm -f "$root/bin/gcloud" "$root/bot/.venv/bin/python" "$root/bot/lichess-bot.py" "$root/config.yml" "$root/output"; rmdir "$root/bin" "$root/bot/.venv/bin" "$root/bot/.venv" "$root/bot" "$root"' EXIT
mkdir -p "$root/bin" "$root/bot/.venv/bin"
touch "$root/bot/lichess-bot.py" "$root/config.yml"
cat > "$root/bin/gcloud" <<'EOF'
#!/usr/bin/env bash
[[ -z ${LICHESS_BOT_TOKEN+x} ]] || exit 3
[[ "$*" == 'secrets versions access latest --project=v7p3r-lichess-bot --secret=lichess-bot-token --quiet' ]] || exit 4
case "${TEST_SECRET_CASE:-}" in
    valid) printf '%s' 'fake_token_123' ;;
    empty) exit 0 ;;
    invalid) printf '%s' 'not a token' ;;
    fail) exit 1 ;;
    *) exit 2 ;;
esac
EOF
cat > "$root/bot/.venv/bin/python" <<'EOF'
#!/usr/bin/env bash
[[ ${LICHESS_BOT_TOKEN:-} == 'fake_token_123' ]] || exit 1
[[ $# -eq 3 && $2 == --config ]] || exit 1
echo 'bot invoked'
EOF
chmod +x "$root/bin/gcloud" "$root/bot/.venv/bin/python"
export PATH="$root/bin:$PATH"
wrapper="$(cd "$(dirname "$0")/.." && pwd)/scripts/start_lichess_bot.sh"

TEST_SECRET_CASE=valid bash "$wrapper" "$root/bot" "$root/config.yml" "$root" > "$root/output" 2>&1
grep -qx 'bot invoked' "$root/output"
if grep -q 'fake_token_123' "$root/output"; then
    echo 'Success output leaked a token' >&2
    exit 1
fi
for case_name in invalid empty fail; do
    if TEST_SECRET_CASE=$case_name bash "$wrapper" "$root/bot" "$root/config.yml" "$root" > "$root/output" 2>&1; then
        echo "Expected $case_name secret retrieval to fail" >&2
        exit 1
    fi
    if grep -q 'fake_token_123\|not a token\|bot invoked' "$root/output"; then
        echo 'Failure output leaked a token or launched the bot' >&2
        exit 1
    fi
done
echo 'PASS: fake Secret Manager success, invalid or empty token, and retrieval failure'
