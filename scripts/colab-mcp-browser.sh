#!/usr/bin/env bash
# BROWSER hook for colab-mcp's open_colab_browser_connection.
# colab-mcp calls $BROWSER with ".../notebooks/empty.ipynb#mcpProxyToken=..&mcpProxyPort=..".
# Instead of opening a scratch notebook (which grabs the one-shot MCP handshake),
# open the notebook in $COLAB_NOTEBOOK_URL with the same fragment. The URL is also
# saved to ~/.cache/inferencelab/colab-mcp-url (local only, never commit: holds the token).
set -u
url="$1"
frag="${url#*#}"
out="$HOME/.cache/inferencelab"
mkdir -p "$out" && chmod 700 "$out"
if [[ -n "${COLAB_NOTEBOOK_URL:-}" && "$frag" == mcpProxyToken=* ]]; then
  url="${COLAB_NOTEBOOK_URL%%#*}#$frag"
fi
printf '%s\n' "$url" > "$out/colab-mcp-url"
xdg-open "$url" >/dev/null 2>&1 &
exit 0
