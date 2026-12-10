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

Consequence: by default the handshake opens a **new scratch notebook** (`empty.ipynb`), which would get its own runtime.

**Observed failure (2026-12-10): the server is single-use per process.** The MCP `initialize` handshake is sent once, to whichever tab connects first (`ColabProxyClient._start_proxy_client`). When the scratch tab connected and was then closed, every later connection from the real notebook logged `connection open` → `connection closed` immediately, and Colab showed "Disconnected from local Colab MCP". Recovery requires restarting the server process (new Claude session). Lesson: the first tab to connect must be the one you keep.

**Fix used here:** `scripts/colab-mcp-browser.sh` is set as `$BROWSER` for the server (Python's `webbrowser` honours it). It rewrites the scratch URL to `$COLAB_NOTEBOOK_URL#mcpProxyToken=…&mcpProxyPort=…` and opens that, so the T4 notebook is the first and only tab to connect. The last URL is saved to `~/.cache/inferencelab/colab-mcp-url` (local only, contains the token).

## Registration (done)

```bash
cd ~/Projects/InferenceLab
# name must come before -e (variadic flag)
claude mcp add --transport stdio --scope local colab \
  -e BROWSER=$PWD/scripts/colab-mcp-browser.sh \
  -e COLAB_NOTEBOOK_URL=https://colab.research.google.com/drive/<your-notebook-id> \
  -- uvx --from git+https://github.com/googlecolab/colab-mcp@b9ab389 colab-mcp
claude mcp get colab   # Status: ✔ Connected
```

- Pinned to commit `b9ab389` for reproducibility (README uses unpinned `git+https://github.com/googlecolab/colab-mcp`).
- Scope `local` = stored in `~/.claude.json` under project `/home/qhukz/Projects/InferenceLab` only. `InferenceLab` was given its own git repo so the key is not the parent `~/Projects`.
- Equivalent JSON (README form): `{"mcpServers":{"colab":{"command":"uvx","args":["--from","git+https://github.com/googlecolab/colab-mcp@b9ab389","colab-mcp"],"timeout":30000}}}`
- Remove: `claude mcp remove colab -s local`

## Manual user steps

1. Start a **new** Claude Code session in `~/Projects/InferenceLab` (MCP servers load at session start; a session started before the config change keeps the old server).
2. The agent calls `open_colab_browser_connection`. Firefox opens **your T4 notebook** with the token fragment (via the `$BROWSER` hook). Close any older tabs of that notebook first so only this tab connects.
3. Accept any connection prompt Colab shows. The tool waits 60 s; if it times out, the agent calls it again — the server stays listening, so a late connection is fine.
4. If Colab shows "Disconnected from local Colab MCP", the server process is spent: start a new session and repeat.

## Verification checklist (to fill in after connecting)

Verified 2026-12-10 (connection worked on the first `open_colab_browser_connection` call in a fresh session):

- [x] Tools advertised after connect: `add_code_cell`, `add_text_cell`, `update_cell`, `run_code_cell`, `get_cells` (with outputs), `move_cell`, `delete_cell`.
- [x] Python cell executes remotely (hostname `0a4d16134391`, `/content` exists, T4 visible)
- [x] Shell via `!cmd` / `subprocess`
- [x] File transfer: `%%writefile` cells (verified by md5 against the repo); read back by printing in a cell and comparing hashes locally.
- [ ] Output retrieval for long-running cells: **`run_code_cell` blocks until the cell finishes**, so never run anything unbounded in a cell. Start long jobs with `nohup … &` and poll with short cells.

Gotchas seen:
- A cell that reads a tty (e.g. `cat /proc/<pid>/fd/1` of a tmux process) hangs indefinitely. Wrap probes in `timeout`.
- In a `!` line, `pgrep -f "X"` / `pkill -f "X"` also matches the shell running that line when its text contains `X` (pkill kills the cell itself). Use `pgrep -x <comm>` or put the check in a script file.
- Processes started from the Colab terminal/tmux can be left suspended (`T`); check `ps -eo stat` before assuming a build is progressing.

## Fallback if MCP cannot connect

Run the same scripts manually in a Colab cell and paste the JSON back:

```python
!mkdir -p /content/inferencelab/scripts
# paste tools/hw_probe.py into a %%writefile /content/inferencelab/tools/hw_probe.py cell, then:
!python /content/inferencelab/tools/hw_probe.py
```

## Troubleshooting

- `claude mcp get colab` not Connected → run `uvx --from git+https://github.com/googlecolab/colab-mcp@b9ab389 colab-mcp --help` to see install errors (needs Python ≥ 3.13, uv fetches it).
- Tool returns `false` → the browser tab did not connect in 60 s; check the log in `/tmp/colab-mcp-logs-*`, check the tab URL contains both fragment params, retry.
- "Server is busy" in log → another Colab tab is already connected; close it.
- Only the bootstrap tool visible after connect → client must honour `tools/list_changed`; restart the session if the list did not refresh.
