#!/usr/bin/env bash
# Sync the repository contents to the remote host via rsync over SSH using the
# shared handson key (see README.md "鍵の準備"). Public key authentication must
# already be set up (ssh-copy-id done once).

set -euo pipefail

usage() {
  echo "Usage: $0 <user>@<host>" >&2
  exit 1
}

[ $# -eq 1 ] || usage
TARGET="$1"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_DIR="~/vega-hands-on-cuda/"

echo "Syncing $REPO_ROOT -> $TARGET:$REMOTE_DIR"
rsync -az \
  --exclude build --exclude .git --exclude .agents --exclude .opencode \
  --exclude apm_modules --exclude node_modules --exclude .env \
  -e "ssh -i ~/.ssh/vega_handson_key" \
  "$REPO_ROOT/" "$TARGET:$REMOTE_DIR"

echo "Done."
