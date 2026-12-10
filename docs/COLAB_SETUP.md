# Colab MCP setup

Status as of 2026-12-10: server registered and healthy locally; **browser connection not yet verified** (needs an agent session restart, see below).

## Local environment (development host, NOT the inference target)

| Item | Value |
|---|---|
| OS | Void Linux, kernel 6.18.65 x86_64 |
| CPU / RAM | 4 logical CPUs, 7.7 GiB RAM, no NVIDIA GPU |
| Python | 3.14.10 |
| uv / uvx | 0.12.5 (`~/.local/bin`) |
| Claude Code | 2.1.341 (desktop app, Code tab) |
| Default browser | Firefox (`xdg-settings`) |

## How colab-mcp actually works (read from source, commit `b9ab389`, v1.0.1, 2026-04-01)

The README/announcement do not document the browser handshake; this is from `src/colab_mcp/{session,websocket_server}.py`:

1. On start the server opens a WebSocket listener on `localhost:<random port>` with a random token (`secrets.token_urlsafe(16)`). Only origins `https://colab.research.google.com` and `https://colab.google.com` are accepted, and the token must match.
2. Initially it advertises a single tool: **`open_colab_browser_connection`**.
3. Calling that tool runs `webbrowser.open_new("https://colab.research.google.com/notebooks/empty.ipynb#mcpProxyToken=<token>&mcpProxyPort=<port>")` and waits up to 60 s for the Colab frontend to connect back.
4. Once connected, the server proxies the **notebook frontend's own MCP tools** and emits `notifications/tools/list_changed`. Tool names are therefore defined by Colab's frontend, not by this repo — discover them after connecting.
5. Only one browser connection at a time. Server logs: `/tmp/colab-mcp-logs-*/colab-mcp.*.log`.

Consequence: by default the handshake opens a **new scratch notebook** (`empty.ipynb`), which would get its own runtime. To drive the *existing* T4 notebook, the same `#mcpProxyToken=…&mcpProxyPort=…` fragment should work appended to that notebook's URL (unverified — the frontend reads it from the fragment, so it is expected to work on any notebook URL).

## Registration (done)

```bash
cd ~/Projects/InferenceLab
claude mcp add --transport stdio --scope local colab -- \
  uvx --from git+https://github.com/googlecolab/colab-mcp@b9ab389 colab-mcp
claude mcp get colab   # Status: ✔ Connected
```

- Pinned to commit `b9ab389` for reproducibility (README uses unpinned `git+https://github.com/googlecolab/colab-mcp`).
- Scope `local` = stored in `~/.claude.json` under project `/home/qhukz/Projects/InferenceLab` only. `InferenceLab` was given its own git repo so the key is not the parent `~/Projects`.
- Equivalent JSON (README form): `{"mcpServers":{"colab":{"command":"uvx","args":["--from","git+https://github.com/googlecolab/colab-mcp@b9ab389","colab-mcp"],"timeout":30000}}}`
- Remove: `claude mcp remove colab -s local`

## Manual user steps

1. Start a **new** Claude Code session in `~/Projects/InferenceLab` (MCP servers load at session start; the session that registered it cannot see it).
2. The agent calls `open_colab_browser_connection`. Firefox opens a Colab tab. Either
   - use that tab (then switch its runtime to T4: *Runtime → Change runtime type → T4 GPU*), or, preferred,
   - copy the `#mcpProxyToken=…&mcpProxyPort=…` part of its URL and append it to your existing T4 notebook's URL, then reload that tab. Close the scratch tab.
3. Accept any connection prompt Colab shows. Must happen within 60 s of the tool call; if it times out, the agent just calls the tool again.

## Verification checklist (to fill in after connecting)

- [ ] Tools advertised after connect: _TBD_
- [ ] Python cell executes remotely (hostname ≠ `qhukz-void`, `/content` exists, T4 visible)
- [ ] Shell via `!cmd` / `subprocess`
- [ ] Output retrieval for long-running cells
- [ ] File transfer (expected: write files via `%%writefile` cells; read back via cell output)

## Fallback if MCP cannot connect

Run the same scripts manually in a Colab cell and paste the JSON back:

```python
!mkdir -p /content/inferencelab/scripts
# paste scripts/colab_probe.py into a %%writefile /content/inferencelab/scripts/colab_probe.py cell, then:
!python /content/inferencelab/scripts/colab_probe.py
```

## Troubleshooting

- `claude mcp get colab` not Connected → run `uvx --from git+https://github.com/googlecolab/colab-mcp@b9ab389 colab-mcp --help` to see install errors (needs Python ≥ 3.13, uv fetches it).
- Tool returns `false` → the browser tab did not connect in 60 s; check the log in `/tmp/colab-mcp-logs-*`, check the tab URL contains both fragment params, retry.
- "Server is busy" in log → another Colab tab is already connected; close it.
- Only the bootstrap tool visible after connect → client must honour `tools/list_changed`; restart the session if the list did not refresh.
