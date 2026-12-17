# Local AI Email Agent

**An AI agent that triages your Gmail inbox and drafts replies, running 100 % on your own machine.**
LangGraph · Qwen 2.5 7B on llama.cpp (CUDA) · PostgreSQL + pgvector in Docker · Streamlit dashboard · MCP server

The agent reads new emails and decides, for each one, whether to **ignore** it, **notify** you, or **respond**.
When a reply is needed, it writes a draft in Gmail. **Nothing is ever sent without a human clicking "Approve & Send".**
No cloud AI API is used: the language model runs locally, so email content never leaves the computer.

<p align="center">
  <img src="docs/dashboard_inbox.png" alt="Inbox tab: three emails classified as respond, notify and ignore, with a French draft reply waiting for approval" width="820">
</p>
<p align="center"><em>Inbox tab: each email gets a decision and a short reason. A draft reply waits for human approval. (Sample emails.)</em></p>

<p align="center">
  <img src="docs/dashboard_chat.png" alt="Chat tab: the user asks in Arabic for a summary and a short French reply; the agent answers in Arabic and shows the French draft" width="820">
</p>
<p align="center"><em>Chat tab: ask about your mailbox in Arabic, French or English. Here the request is in Arabic and the draft is in French. (Sample emails.)</em></p>

## Features

- **Triage with structured output**: every email is classified `ignore` / `notify` / `respond` with a one-line reason (Pydantic schema).
- **Sender allowlist**: unknown senders are ignored *before* any model call, which saves time and blocks prompt-injection attempts from strangers.
- **Reply agent (ReAct)**: searches the mailbox for context, then creates a Gmail draft. Its only tools are `search_email` and `create_draft`. **There is no send tool.**
- **Human in the loop**: the only send path is a human action, either the "Approve & Send" button or `python -m src.main approve <draft_id>`.
- **Two-tier memory in PostgreSQL**: LangGraph checkpoints for conversation state, plus a long-term store of distilled user preferences ("prefer short replies", "ignore newsletters"). Preferences are merged additively, and raw email bodies are never stored.
- **Chat with your mailbox**: search (including Archive, Spam and Trash), summarize, read PDF / Word / Excel attachments, draft replies. Replies follow the user's language.
- **MCP server**: the same mailbox tools are exposed over the Model Context Protocol, so Claude Desktop or any MCP client can search the inbox and create drafts (still no send tool).
- **Audit log**: every tool call is written to `logs/audit.jsonl`.
- **Background watcher**: checks the inbox every 15 minutes and shows a Windows desktop notification for emails that need attention.
- **Runs on a consumer GPU**: Qwen 2.5 7B in Q4_K_M with a quantized KV cache. The launcher steps down GPU layers automatically if memory runs out.

## Architecture

```mermaid
flowchart LR
    GM["Gmail API<br/>(read + drafts only)"] --> TRI
    subgraph Agent["LangGraph agent"]
        TRI["Triage<br/>allowlist + structured output"] -->|respond| RESP["Reply agent<br/>ReAct: search_email, create_draft"]
        TRI -->|notify| NOT["Notify user"]
        TRI -->|ignore| END1(("end"))
    end
    RESP --> DR["Gmail draft"]
    DR --> HU{"Human approves?"}
    HU -->|yes| SEND["Sent"]
    Agent <--> LLM["Qwen 2.5 7B<br/>llama.cpp, localhost:8000"]
    Agent <--> PG[("PostgreSQL + pgvector<br/>Docker: checkpoints + preferences")]
    UI["Streamlit dashboard / CLI / watcher"] --> Agent
```

## Tech stack

| Area | Tools |
|---|---|
| Agent | LangGraph, LangChain, Pydantic structured output, ReAct tool calling |
| Model | Qwen2.5-7B-Instruct (GGUF Q4_K_M), llama.cpp server with CUDA, OpenAI-compatible API |
| Memory | PostgreSQL 16 + pgvector (Docker Compose), LangGraph `PostgresSaver` and `PostgresStore` |
| Email | Gmail API with OAuth (`gmail.modify` scope only: read + drafts) |
| Interface | Streamlit dashboard, command-line tool, background watcher with desktop notifications |
| Integrations | MCP server (Python SDK `mcp` 2.x, stdio transport) for Claude Desktop and other MCP clients |
| Attachments | pypdf, python-docx, openpyxl / pandas |
| Quality | pytest (graph tests with fake LLM and fake mailbox, memory tests on a real PostgreSQL) |

## Project structure

```
app.py                     Streamlit dashboard (Inbox + Chat tabs)
watcher.py                 15-minute background checker with desktop notifications
mcp_server.py              MCP server: search_email, get_recent_emails, create_draft, get_triage_preferences
src/
  config.py                settings from .env, make_llm()
  agent/                   state.py, triage.py, response.py, graph.py
  email/                   base.py (interface), gmail.py (OAuth client), tools.py (tools + audit)
  memory/                  checkpointer.py (PostgresSaver), store.py (PostgresStore)
  service.py               shared logic for the dashboard and the watcher
  chat_service.py          chat agent with guardrails (grounding, language, no invented addresses)
  main.py                  CLI: --check | --dry-run | run | inbox | approve | feedback | auth
tests/                     test_agent_flow.py, test_memory.py
docker-compose.yml         PostgreSQL + pgvector
start-llama-server.ps1     llama.cpp launcher with automatic out-of-memory fallback
```

## Quick start (Windows, NVIDIA GPU)

**1. Model server.** Put the llama.cpp CUDA release in `llama-cpp\` and
`Qwen2.5-7B-Instruct-Q4_K_M.gguf` (from `bartowski/Qwen2.5-7B-Instruct-GGUF`) in `models\gguf\`, then:

```powershell
.\start-llama-server.ps1      # serves http://127.0.0.1:8000/v1, picks the largest GPU offload that fits
```

The server always runs with `--host 127.0.0.1 --jinja --flash-attn on -ctk q8_0 -ctv q8_0`.
If memory runs out, it retries with fewer GPU layers: 28 → 24 → 20 → 16 → 12 (with a smaller context on the last step).

**2. Database.**

```powershell
docker compose up -d          # pgvector/pgvector:pg16 on localhost:5432
```

**3. Python environment.**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

**4. Check and run.**

```powershell
python -m src.main --check    # PostgreSQL + model server + configuration
python -m src.main --dry-run  # 3 sample emails through the real graph, no Gmail calls
streamlit run app.py          # dashboard
```

Other commands:

```powershell
python -m src.main inbox --query "in:inbox newer_than:1d" --limit 5
python -m src.main approve <draft_id>          # the only command-line send path
python -m src.main feedback "prefer concise replies; ignore newsletters"
powershell -File start-watcher.ps1             # background watcher
```

## Use it from Claude Desktop (MCP)

`mcp_server.py` exposes four tools over the [Model Context Protocol](https://modelcontextprotocol.io):

| Tool | What it does |
|---|---|
| `search_email` | Gmail search with Gmail syntax (the same tool the LangGraph agent uses) |
| `get_recent_emails` | newest messages in the inbox |
| `create_draft` | creates a Gmail **draft**; nothing is sent |
| `get_triage_preferences` | long-term preferences stored in PostgreSQL |

The server reuses the agent's own tools, so the same guardrails apply: no send tool, no invented addresses, and every call goes to the audit log.

**Test it** with the MCP Inspector:

```powershell
npx @modelcontextprotocol/inspector C:\path\to\local-ai-email-agent\.venv\Scripts\python.exe C:\path\to\local-ai-email-agent\mcp_server.py
```

**Connect it to Claude Desktop** by adding this to `claude_desktop_config.json`, then restart the app:

```json
{
  "mcpServers": {
    "email-agent": {
      "command": "C:\\path\\to\\local-ai-email-agent\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\local-ai-email-agent\\mcp_server.py"]
    }
  }
}
```

Two details that matter with stdio MCP servers:
- **stdout belongs to the protocol.** All `print()` output from the project is redirected to stderr, otherwise it would corrupt the MCP messages.
- **No interactive prompts.** If the Gmail token is missing or expired, the tools return a clear message asking you to run `python -m src.main auth` in a terminal, instead of waiting for input that can never arrive.

## Gmail setup (one time)

1. In Google Cloud Console, create a project and enable the **Gmail API**.
2. On the OAuth consent screen, add the scope `https://www.googleapis.com/auth/gmail.modify` (read + drafts). This project never requests `gmail.send` on its own.
3. Create an **OAuth client ID** of type *Desktop app*, download the JSON and save it as `credentials/client_secret.json`.
4. Run `python -m src.main auth`, open the printed link, and paste the code back. The token is saved to `credentials/token.json`.

`credentials/`, `.env`, `logs/` and the model files are excluded from Git.

## Configuration (`.env`)

```ini
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_MODEL=qwen2.5-7b-instruct
POSTGRES_URI=postgresql://postgres:postgres@127.0.0.1:5432/email_agent
ALLOWED_SENDERS=            # comma-separated; empty = filter disabled (a warning is printed)
AUDIT_LOG_PATH=./logs/audit.jsonl
GMAIL_CLIENT_SECRET_PATH=./credentials/client_secret.json
GMAIL_TOKEN_PATH=./credentials/token.json
```

## Tests

```powershell
docker compose up -d
pytest -q                     # 8 tests
```

- `test_agent_flow.py` runs the real graph with a fake model and a fake mailbox. It checks that non-allowlisted senders never reach the model, that a "respond" decision creates one draft and stops, that nothing is sent, that every tool call is in the audit log, and that the agent has no send tool.
- `test_memory.py` runs against PostgreSQL. It checks checkpoints, preference storage, and that preference updates never delete existing keys.

## Status

Personal project, built to learn agentic AI with a fully local stack. The core works end to end: triage, drafts, approval, memory, dashboard and watcher.
The agent can also be used from Claude Desktop through its MCP server.
Next on the roadmap: an evaluation set to measure triage accuracy, a vector search over past emails (pgvector), and support for other mail providers through the `EmailClient` interface.

## Author

**Aymen Bedoui**, Python & AI developer (chatbots and AI agents in Arabic, French and English).
[LinkedIn](https://www.linkedin.com/in/aymen-bedoui-ab265a13b) · [Upwork](https://www.upwork.com/freelancers/~01bc657b95df9fccfb) · [GitHub](https://github.com/aymounosbedoui82-commits)

Licensed under the MIT License.
