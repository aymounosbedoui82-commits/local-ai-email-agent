# Restoring the Project from a Backup

A backup zip (`backups\email-agent-backup-YYYY-MM-DD.zip`) contains the
**source code and configs only**. Secrets are **never** stored in the zip —
they must be restored separately (steps 4–5 below).

## 1. Unzip

Extract the backup into the folder where the project should live, e.g.
`C:\path\to\local-ai-email-agent`:

```powershell
Expand-Archive -Path backups\email-agent-backup-YYYY-MM-DD.zip -DestinationPath C:\path\to\local-ai-email-agent -Force
cd C:\path\to\local-ai-email-agent
```

## 2. Create a fresh virtual environment

```powershell
python -m venv .venv
```

## 3. Activate it and install the project

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e .
```

(`pip install -e .` installs everything declared in `pyproject.toml`,
including `pypdf`, `pandas` and `openpyxl`.)

## 4. Restore `credentials/` manually — secrets are never in the zip

The Gmail OAuth token lives in `credentials/`. It is **excluded from every
backup on purpose**. Restore it in one of two ways:

- **Copy** your existing `credentials/` folder (from your own secure copy or
  the previous machine) into the project root, **or**
- **Re-authorize from scratch** — this recreates the token file:

  ```powershell
  python -m src.main auth
  ```

  It prints a Google consent URL; open it, approve (scope is
  `gmail.modify` only — no send permission), and paste the code back.

## 5. Restore `.env` manually from `.env.example`

`.env` holds local secrets/config and is excluded from the zip. Recreate it
from the template and fill in your values:

```powershell
Copy-Item .env.example .env
notepad .env
```

Minimum required: `LLM_BASE_URL=http://127.0.0.1:8000/v1` and the
`POSTGRES_URI` matching the Docker container (see `docker-compose.yml`).

## 6. Start PostgreSQL (Docker)

```powershell
docker compose up -d
```

The `email-agent-postgres` container should report `healthy`.

## 7. Verify the restore

```powershell
.\.venv\Scripts\python.exe -m pytest -q     # expect: 8 passed
.\start-llama-server.ps1                    # start the local LLM (port 8000)
.\.venv\Scripts\streamlit.exe run app.py    # dashboard on http://localhost:8501
```

## What is / isn't in the zip

| Included | Excluded (restore separately) |
|---|---|
| `src/`, `tests/`, `app.py` | `.venv/` (rebuilt in step 2–3) |
| `pyproject.toml`, `README.md` | `credentials/` (Gmail OAuth — step 4) |
| `docker-compose.yml` | `.env` (secrets — step 5) |
| `start-/stop-llama-server.ps1` | `models/`, `llama-cpp/` (huge — re-copy if moving machines) |
| `.env.example`, `llama-server.active.json` | `__pycache__/`, `logs/`, `backups/` |

> **Moving to another machine:** `models/` and `llama-cpp/` are not in the
> zip because of their size — copy them separately (or re-download the model
> and re-clone/re-extract llama.cpp) before running `start-llama-server.ps1`.
