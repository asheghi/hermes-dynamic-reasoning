#!/usr/bin/env bash
# Install hermes-dynamic-reasoning into the local Hermes plugins directory.
set -euo pipefail

HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
PLUGIN_DIR="$HERMES_HOME/plugins/dynamic-reasoning"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)/dynamic-reasoning"

if [ ! -f "$SRC_DIR/plugin.yaml" ]; then
  echo "error: plugin source not found at $SRC_DIR" >&2
  exit 1
fi

mkdir -p "$HERMES_HOME/plugins"
rm -rf "$PLUGIN_DIR"
cp -r "$SRC_DIR" "$PLUGIN_DIR"

echo "Installed to $PLUGIN_DIR"
echo
echo "Next steps:"
echo "  hermes config set plugins.enabled '[\"dynamic-reasoning\"]'"
echo "  # then restart Hermes"
