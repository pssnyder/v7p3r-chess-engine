#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $EUID -ne 0 || $# -ne 1 ]]; then
    echo "Usage: sudo bash install_lichess_bot.sh STAGING_DIRECTORY" >&2
    exit 2
fi

stage=$(realpath "$1")
destination=/opt/v7p3r
bot_commit=a31b965a8eda79f3a8ec76b49ef9349fbf6c63bd
for file in engine/C0BR4_v4.0 scripts/start_lichess_bot.sh lichess/config.csharp.example.yml lichess/v7p3r-bot.service; do
    if [[ ! -f "$stage/$file" ]]; then
        echo "Missing staging file: $file" >&2
        exit 1
    fi
done
for command in git python3 gcloud systemd-analyze; do
    if ! command -v "$command" >/dev/null; then
        echo "Missing prerequisite: $command" >&2
        exit 1
    fi
done
if [[ -e "$destination" || -e /etc/v7p3r || -e /etc/systemd/system/v7p3r-bot.service ]]; then
    echo "An installation already exists; refusing to overwrite it. Review it before upgrading." >&2
    exit 1
fi

python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'
if ! id v7p3r >/dev/null 2>&1; then
    useradd --system --user-group --home-dir /var/lib/v7p3r --shell /usr/sbin/nologin v7p3r
fi
install -d -m 0755 "$destination" "$destination/engine"
install -d -m 0700 -o v7p3r -g v7p3r /var/lib/v7p3r /var/lib/v7p3r/game_records
install -d -m 0750 -o root -g v7p3r /etc/v7p3r
install -m 0755 "$stage/engine/C0BR4_v4.0" "$destination/engine/C0BR4_v4.0"
install -m 0755 "$stage/scripts/start_lichess_bot.sh" "$destination/start_lichess_bot.sh"
install -m 0640 -o root -g v7p3r "$stage/lichess/config.csharp.example.yml" /etc/v7p3r/config.yml

umask 022
git clone https://github.com/lichess-bot-devs/lichess-bot.git "$destination/lichess-bot"
git -C "$destination/lichess-bot" checkout --detach "$bot_commit"
[[ $(git -C "$destination/lichess-bot" rev-parse HEAD) == "$bot_commit" ]]
python3 -m venv "$destination/lichess-bot/.venv"
"$destination/lichess-bot/.venv/bin/python" -m pip install \
    -r "$destination/lichess-bot/requirements.txt" --disable-pip-version-check
"$destination/lichess-bot/.venv/bin/python" -m pip freeze > "$destination/installed-requirements.txt"
chmod -R go-w "$destination"
umask 077
cd /var/lib/v7p3r

runuser -u v7p3r -- "$destination/lichess-bot/.venv/bin/python" -c \
    'import sys; sys.path.insert(0, "/opt/v7p3r/lichess-bot"); from lib.config import load_config; load_config("/etc/v7p3r/config.yml")'
output=$(printf 'uci\nisready\nposition startpos\nperft 3\nquit\n' |
    runuser -u v7p3r -- "$destination/engine/C0BR4_v4.0")
for expected in uciok readyok 'Perft(3): 8902 nodes'; do
    if [[ $output != *"$expected"* ]]; then
        echo "Engine smoke check failed: missing $expected" >&2
        exit 1
    fi
done
install -m 0644 "$stage/lichess/v7p3r-bot.service" /etc/systemd/system/v7p3r-bot.service
systemd-analyze verify /etc/systemd/system/v7p3r-bot.service
systemctl daemon-reload
echo "Staging installation complete. Service was not enabled or started; no secret was accessed."
echo "Complete release validation before production activation."
