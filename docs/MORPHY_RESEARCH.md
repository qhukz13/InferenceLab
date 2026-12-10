# Morphy research (for the orchestrator)

_Researched 2026-12-10 from official docs (Morphy 0.2.5, released 2026-12-08). "Verified locally" = checked on this machine by running a command. Everything else is from the docs, and **the new orchestrator must re-verify it** in the installed version._

## Verified locally (2026-12-10)
- Morphy is running as an AppImage (`~/.local/opt/morphy/squashfs-root/morphy`). Data folder `~/.config/Morphy`, vault `~/Documents/Morphy Vault` (already has an `InferenceLab` entry).
- Bridge script `~/.config/Morphy/assistant/scripts/morph-ctl.mjs` exists. Under Node v26.8.2, the read-only `status` and `models` commands work. At the time, `status` listed only closed Claude chats and `models` listed Claude models.
- CLIs installed: `codex` (codex-cli 0.171.0), `agy` (Antigravity 1.5.28), `claude`, `node`, `uv`/`uvx`, `gh`. No Codex MCP servers are configured (`codex mcp list`).

## Providers (https://www.appmorphy.com/docs/connect-your-ai)
- Morphy has no AI subscription of its own; it uses your logged-in CLIs. Claude Code needs Pro/Max. Codex: ChatGPT account. Antigravity: Google account (free tier exists).
- **MCP per provider** (https://www.appmorphy.com/docs/morphy, /docs/claude-code-mcp):
  - Claude chats load your Claude Code setup the way `claude` does in that folder. This includes local-scope servers for that exact folder, project `.mcp.json`, user-scope and plugin servers.
  - Codex / OpenRouter / Ollama / custom chats use servers from `~/.codex/config.toml`.
  - **"Antigravity can't use MCP servers yet."** It also **can't ask for permission**: in Ask first / Workspace write it skips steps needing approval, and in Read only it can't run commands.
- Bridge provider ids: `claude`, `codex`, `antigravity`, `copilot`, `grok`, `opencode`, `hermes`, `junie`, `openrouter-agent`, `ollama`, `custom`, `acp`.

## Bridge ("Drive Morphy from your tools", Beta) (https://www.appmorphy.com/docs/drive-morphy)
- This is a Node script over file IPC in `~/.config/Morphy/.morph/`. It is not an MCP server and there's no network port. Morphy must be running. Any process of your user can use it, so a plain Claude Code chat can drive it with shell commands. No enable switch is documented.
- Commands:

  ```
  status [--tag] [--json]
  spawn --provider <ai> [--cwd] [--prompt] [--title] [--model] [--effort] [--tags]
  send <chatId> "text"
  results [--id|--tag] [--full] [--json]
  history <chatId>
  models
  interrupt <chatId>
  close <chatId>
  set-cwd <chatId> <folder>
  vault ls
  place <path> [--canvas] [--x --y]
  group
  focus/unfocus
  identity <chatId> name= icon= instructions=@file.md
  call <action> '<json>'
  ```

- Live state: `.morph/chats-live.json` (running/asleep/waiting, provider, cwd, tags, lastResult ≤600 chars).
- Rules:
  - A busy chat answers `busy`; send again later.
  - Terminal-view chats take no bridge messages.
  - `results` returns ≤20k chars per chat.
  - No bridge command can change permission modes, keys, accounts or updates.
- `main` = Morphy's own assistant chat. The assistant uses the same bridge. It can also build cards and flows on request.

## Chats and worktrees (https://www.appmorphy.com/docs/chats)
- Chat = `Name.chat` file in the vault. Provider, model, effort and permissions are per chat. Permission modes: No guardrails / Auto (Claude) / Auto-accept edits (Claude) or Workspace write (others) / Ask first / Plan only or Read only.
- **"Work in its own copy"** creates a git worktree on branch `morphy/<chat name>` from the last commit, stored in Morphy's data folder.
  - "Review its changes…" shows the diff.
  - "Bring into <folder>" copies changes in as uncommitted edits, optionally with conflict markers.
  - "Commit to its branch" commits; **there is no merge command** ("merge your own way").
  - Removing the copy deletes the worktree, and deletes the branch only if it has no commits.
  - Ignored files are not copied; `.env` is copied.
- Conversations: "/resume" or "Conversations…" lists earlier Claude Code / Codex conversations **in the chat's folder**. Switching provider carries ≤24 recent messages. **A Claude conversation can't become a Codex conversation**, so cross-provider handoff must go through files.
- Claude chats can message each other (Claude Code messaging). Other providers can't.

## Cards, canvas and dashboards (https://www.appmorphy.com/docs/cards, /docs/build-cards, /docs/canvas)
- An HTML card is a self-contained `.html` file in the vault. Usually Morphy's assistant writes it. The file is watched and the card reloads on save.
- **Sandboxed: a card can't read files, chats or keys**, and can't run shell commands.
- Data paths:
  - The card's own store `.morphy/card-data/<id>.json`, accessed via `postMessage`: `morph.data.get` / `morph.data.set`. An external writer of that file triggers a reload.
  - A **refresh script** registered in `.morph/card-generators.json`. It runs with Node for ≤2 min, gets `MORPHY_CARD_FILE` and `MORPHY_CARD_DATA` env vars, and is triggered by the card's ⟳ button or `morph.refresh`.
  - https fetch, or `http://localhost`.
- Machine-readable facts block: `<script type="application/json" id="morphy-facts">`.
- Cards sleep 30 s after you leave their canvas.
- Canvas = JSON Canvas file. Frames = groups (Ctrl+G); a frame can be linked to a folder.

## Plans (https://www.appmorphy.com/docs/plans, /pricing)
- **Freemium ($0)**:
  - **3 agents working at a time** (Morphy's own chat doesn't count; a terminal-view chat does).
  - **2 linked working folders**.
  - **3 HTML cards**.
  - No Flows, no Remote, no Stage/Strip/Wall.
- Pro $12/month. **Not needed** for the planned setup: 1 orchestrator + 2 workers = 3 agents, 1 linked folder, 3 dashboard cards. Don't buy it.

## Not documented (verify in the app)
- Exact worktree path; whether worktree chats get the main folder's local-scope MCP servers (by Claude Code's rule they shouldn't: local scope is keyed by folder path); the full list of `call` actions; Linux-specific bridge behaviour beyond what was verified above.

## Codex + Colab MCP: known blocker
colab-mcp starts with only `open_colab_browser_connection` and adds the notebook tools (`add_code_cell`, `run_code_cell`, `get_cells`, …) through `notifications/tools/list_changed`.
- Codex's `mcp_tool_list_changed` feature is **"under development", off by default** (`codex features list`, 0.171.0).
- [openai/codex#23441](https://github.com/openai/codex/issues/23441) "Colab MCP only exposes `open_colab_browser_connection`; notebook tools never appear in Codex Desktop" is **open**. Related open issues: #10105, #37417, #66039.
- colab-mcp's README lists supported clients as Gemini CLI, Claude Code and Windsurf.
- So Codex as Colab worker is **unverified and likely blocked**; Claude Code is proven, since Session A used it.

## Verified in the installed app (ORC-01, 2026-12-10 ~19:20–20:40 UTC, by the Morphy orchestrator)
**Verified**
- The orchestrator is an ordinary Claude Code chat (`chat-mxhxe233`, Opus 5.5, permission `auto`, cwd = repo) on the canvas `Central Canvas.canvas`, not Morphy's built-in assistant. It **counts as one of the 3 Freemium agents**, so with two workers there is no spare slot.
- Plan (from `chats-live.json`): `freemium`, `agentsAtOnce 3`, `projects 2`, `cards 3`. Vault mode: `~/Documents/Morphy Vault`; the vault folder `InferenceLab/` is linked to the repo (`folder-a3o8hwujzt`, 1 of 2 linked folders).
- Bridge `morph-ctl.mjs`: `status`, `models` and `help` work. Commands that exist: spawn/new-chat (`--provider --cwd --title --tags --model --effort --canvas/--focus/--tab --folder`), send, results, history, interrupt, close, set-cwd, identity, place, group, focus, vault ls, `call <action>` (`vault.create/link/links/move/rename/delete`, `frame.setFolder` are documented in `assistant/canvas-app/projects.md`; `call list` is not an action).
- **The bridge has no flag for "Work in its own copy".** That is a UI action. Isolation for bridge-spawned workers = a plain `git worktree` on branch `morphy/<worker>`, with the chat's `--cwd` set to it (D-13).
- colab-mcp's local scope follows the folder: this orchestrator chat (cwd = repo) has the `colab` server loaded. A worker in a worktree path does **not** get it until `claude mcp add --scope local …` is run from that path. Only one process should ever connect.
- Provider quota, read from Morphy's `.morph/plan-usage.json` at ~19:16 UTC: Claude Pro 31 % session / 35 % week; **Codex Plus 79 % of the week** (resets 2026-12-12 19:32 UTC); **Antigravity 100 % of the weekly Gemini quota** (resets 2026-12-14) **and 100 % of Claude/GPT** (resets 2026-12-11).
- Cards in vault mode: an `.html` anywhere in the vault, shown with `place`. The generator is registered in `~/.config/Morphy/.morph/card-generators.json`, keyed by its vault path, and run by the card's ⟳ with `MORPHY_CARD_FILE`.

**Documented only (not exercised yet):** spawn with `--provider codex|antigravity` from the bridge; `identity … instructions=@file`; ⟳ actually running the registered generator (the cards also work without it: re-render with `tools/dashboards/render_cards.mjs`).

**Unsupported / not available:** Flows (Pro), more than 3 cards or 2 linked folders on Freemium, a card reading files itself (sandbox), Antigravity MCP, Codex `tools/list_changed` (colab-mcp, see below).
