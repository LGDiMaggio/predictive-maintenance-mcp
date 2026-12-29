# Installation Guide

## Which Version to Install

No published version has every tool the plugin's workflows need yet, so install the server from the `main` branch: follow the [Quick Start in the README](README.md#quick-start), or [From Source](#from-source) below. The changes on `main` are listed under Unreleased in the [CHANGELOG](CHANGELOG.md).

An installation from the `main` branch reports the development version 0.14.0.dev0. On any version, treat a bearing fault type from a single record as a lead, not as a finding.

### Version 0.13.0 from PyPI

> **Notice for users of version 0.13.0.** In version 0.13.0, a bearing check on a single record can report a fault type from one envelope spectrum, and the maintenance recommendations can turn that type into a bearing replacement action. One envelope spectrum cannot establish a bearing fault or its type. Treat a bearing fault type from a single record as a lead to check against earlier comparable measurements or independent evidence, not as a finding, and do not plan bearing work from it alone. This notice does not announce a release or a release date.

Version 0.13.0 has these further limits:

- The package does not include the bearing catalog, so a catalog search by bearing model finds nothing.
- The tools listed under Unreleased in the [CHANGELOG](CHANGELOG.md), among them the asset health ledger and the signal import, are not in it.
- The bearing workflows of the Claude Code plugin relay no bearing fault type and no bearing assessment from it.
- Run version 0.13.0 over stdio, the default, or bind it to 127.0.0.1 and do not make it reachable from other machines.

```bash
pip install predictive-maintenance-mcp
```

This installs the server and all dependencies. You can then run it directly:

```bash
predictive-maintenance-mcp
```

> **Note**: The PyPI package and the source archives (ZIP or tarball) generated from this revision do not include sample data. Clone the repository (see below) if you need the bundled vibration signals.

---

## From Source

### Prerequisites
- Python 3.11 or 3.12
- pip (Python package manager)
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/LGDiMaggio/predictive-maintenance-mcp.git
cd predictive-maintenance-mcp
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/macOS
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Package
```bash
# Install production dependencies only
pip install -e .

# OR install with development tools (for contributors)
pip install -e .[dev]
```

### Alternative: Install with uv

```bash
uv sync            # production deps
uv sync --all-extras  # include dev deps
```

### 4. Verify Installation
```bash
python -c "import mcp; print('MCP installed successfully')"
python validate_server.py
```

### 5. Run the Server
```bash
# Default: stdio transport (Claude Desktop, VS Code)
predictive-maintenance-mcp
python -m predictive_maintenance_mcp

# SSE transport for remote or networked clients
predictive-maintenance-mcp --transport sse --host 0.0.0.0 --port 8080

# Docker (SSE mode by default)
docker compose up -d
```

See [DEPLOYMENT.md](docs/DEPLOYMENT.md) for HTTPS setup with Docker + Caddy auto-TLS.

Network clients cannot read signal files until the operator opts in: see [DEPLOYMENT.md](docs/DEPLOYMENT.md#signal-files-over-a-network-connection).

---

## For Claude Desktop Users

### Automatic Setup (Windows) — Recommended
```powershell
powershell -ExecutionPolicy Bypass -File setup_claude.ps1
```

The script does everything automatically:
- Finds `uv` on your system
- Creates a virtual environment (outside cloud-sync folders if needed — see note below)
- Installs all dependencies and pre-compiles bytecode for fast startup
- Writes the correct entry into `%APPDATA%\Claude\claude_desktop_config.json`
- Smoke-tests the server import

**Repo on OneDrive / Dropbox?** The script detects this and stores the venv in
`%LOCALAPPDATA%\venvs\predictive-maintenance-mcp` instead. This avoids a >60 s
cold-start timeout caused by cloud-sync file scanning. The data directory stays
inside the repo as usual.

After the script finishes: fully quit Claude Desktop (File → Quit) and restart it.

---

### Manual Setup (Windows / macOS / Linux)

#### Prerequisites
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or `pip`

#### 1. Create venv *outside* any cloud-synced folder

```powershell
# Windows — store venv in LOCALAPPDATA to avoid OneDrive/Dropbox scanning
uv venv $env:LOCALAPPDATA\venvs\predictive-maintenance-mcp --python 3.11
uv pip install --python $env:LOCALAPPDATA\venvs\predictive-maintenance-mcp\Scripts\python.exe C:\path\to\repo
```

```bash
# macOS / Linux — standard location is fine (no cloud sync by default)
uv venv /path/to/repo/.venv --python 3.11
uv pip install --python /path/to/repo/.venv/bin/python /path/to/repo
```

#### 2. Configure Claude Desktop

Edit `%APPDATA%\Claude\claude_desktop_config.json` (Windows) or
`~/Library/Application Support/Claude/claude_desktop_config.json` (macOS):

```json
{
  "mcpServers": {
    "predictive-maintenance": {
      "command": "C:/Users/<you>/AppData/Local/venvs/predictive-maintenance-mcp/Scripts/python.exe",
      "args": ["-m", "predictive_maintenance_mcp"],
      "env": {
        "PDM_PROJECT_DIR": "C:/path/to/repo"
      }
    }
  }
}
```

> **Important notes:**
> - Use **absolute paths** — Claude Desktop launches servers with a minimal PATH
> - `PDM_PROJECT_DIR` tells the server where to find `data/` and `models/`;
>   required for a non-editable install like the one above, whatever the venv
>   location (an editable install, `pip install -e .`, finds the repo on its own)
> - `PDM_PROJECT_DIR` also keeps the file locations recorded in the asset
>   ledger valid across restarts; see [Environment Variables](#environment-variables)
> - On macOS/Linux use `.venv/bin/python` and forward slashes

#### 3. Restart Claude Desktop

Fully quit (File → Quit) and restart. The `predictive-maintenance` server
should appear in the tools list.

---

## Environment Variables

All optional.

| Variable | Default | Purpose |
|----------|---------|---------|
| `PDM_PROJECT_DIR` | auto-detected: the current directory when it holds `data/signals/`, else the directory above the installed package when that does (an editable install), else the current directory | Project root: where `data/`, `models/`, `reports/` and `resources/` live. Set it for a non-editable install, whatever the venv location; without it the server looks for the data in the directory it was launched from. It also keeps the relative file locations recorded in the asset ledger valid across restarts, whatever directory the server is launched from. If it is set to a folder that does not exist, the server does not start and says why. An earlier version did not stop in this case: it used the folder it was started in, or the clone for an editable install, so the signals, reports and asset history it wrote then are in that folder. |
| `PMM_LEDGER_DIR` | `data/ledger` under the project root | Directory of the asset health ledger: append-only JSON Lines, one file per asset. Use a local, non-synced path. The server creates it at startup and warns when it is not writable or lies under OneDrive, Dropbox or iCloud Drive, where a sync client can lock the files or replace them with stale copies. Read at each call. |
| `PMM_MAX_SIGNAL_SIZE` | `500000000` (500 MB) | Size cap in bytes for raw binary loads, checked before a byte is read. Read at each call. |
| `PMM_SIGNAL_CACHE_GB` | `10` | Memory cap of the in-memory signal repository, in GB. |
| `MCP_LOG_LEVEL` | `INFO` | Level of the server's log narration on stderr (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). |
| `MCP_TRANSPORT`, `MCP_HOST`, `MCP_PORT` | `stdio`, `127.0.0.1`, `8000` | Transport settings; the CLI options take precedence. See [DEPLOYMENT.md](docs/DEPLOYMENT.md). |

A backup of the ledger is a copy of its directory. Deleting the history of one asset means deleting its `<asset_id>.jsonl` file while the server is stopped; events inside a file are never removed individually.

---

## For Claude Code Users

The [plugin](plugin/README.md) adds skills, commands and agents. It does not install or register the server, so do that once.

1. Clone the repository and install the server. You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).

   ```bash
   git clone https://github.com/LGDiMaggio/predictive-maintenance-mcp.git
   cd predictive-maintenance-mcp
   uv sync --locked
   ```

2. In the same folder, register the server under the name `predictive-maintenance`. The plugin's agent finds the tools only under that name.

   Windows (PowerShell):

   ```powershell
   claude mcp add --scope user predictive-maintenance "$PWD\.venv\Scripts\predictive-maintenance-mcp.exe" -e "PDM_PROJECT_DIR=$PWD"
   ```

   macOS and Linux (not yet tested there):

   ```bash
   claude mcp add --scope user predictive-maintenance "$PWD/.venv/bin/predictive-maintenance-mcp" -e "PDM_PROJECT_DIR=$PWD"
   ```

3. Start `claude` in the same folder, confirm that you trust the folder, and type `/mcp`. It should show `predictive-maintenance` as connected.

4. Install the plugin. In the same session, type these two lines, one at a time:

   ```text
   /plugin marketplace add ./
   /plugin install predictive-maintenance@predictive-maintenance-marketplace
   ```

   If Claude Code asks for a scope, choose the user scope, so that the plugin works in every folder, like the server. If it asks you to run `/reload-plugins`, do that. The plugin's commands, such as `/predictive-maintenance:pm-screen`, exist only after this step.

**Failed to connect?** The first start after installing or restarting the computer can take longer than the 30 seconds Claude Code waits. Choose the server in `/mcp`, then Reconnect. To give it more time, set `MCP_TIMEOUT` in the terminal before you start Claude Code: `$env:MCP_TIMEOUT = "120000"` in PowerShell, `export MCP_TIMEOUT=120000` in Bash.

**"Connection closed"?** The server stopped at start, for example because `PDM_PROJECT_DIR` names a folder that does not exist. Claude Code keeps the reason in its log for the server. On Windows, open `%LOCALAPPDATA%\claude-cli-nodejs\Cache`, then the folder named after the one you started `claude` in, then `mcp-logs-predictive-maintenance`.

**Slow first answer?** The server loads its libraries before the first analysis after a start, which can take half a minute or more. Later analyses do not wait for this.

No version on PyPI can run every workflow of the plugin yet: see [Server versions](plugin/README.md#server-versions).

---

## For Developers

### Install Development Dependencies
```bash
pip install -e .[dev]
```

This includes:
- `pytest` - Testing framework
- `pytest-cov` - Coverage reporting
- `black` - Code formatter
- `flake8` - Linter
- `mypy` - Type checker

### Run Tests
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_real_data.py -v
```

### Code Quality Checks
```bash
# Format code
black src tests benchmarks tools

# Check formatting
black --check src tests benchmarks tools

# Lint code
flake8 src tests benchmarks --select=E9,F63,F7,F82

# Type check
python tools/check_mypy_baseline.py
```

---

## Troubleshooting

### ImportError: No module named 'mcp'
```bash
pip install --upgrade mcp[cli]
```

### ModuleNotFoundError: No module named 'numpy'
```bash
pip install -e .
```

### Claude Desktop doesn't see the server

1. **Use absolute paths**: Both `command` and `args` must use full absolute paths
   ```json
   {
     "mcpServers": {
       "predictive-maintenance": {
         "command": "C:/full/path/to/.venv/Scripts/python.exe",
         "args": ["-m", "predictive_maintenance_mcp"]
       }
     }
   }
   ```

2. **Don't use `cwd`**: Claude Desktop may ignore it, use absolute paths instead

3. **Avoid `python` command**: Use the full path to your virtual environment's Python:
   - ❌ `"command": "python"` (won't work if not in PATH)
   - ✅ `"command": "C:/path/.venv/Scripts/python.exe"` (Windows)
   - ✅ `"command": "/path/.venv/bin/python"` (macOS/Linux)

4. **Module import**: The package must be installed (`pip install -e .`) so that
   `"args": ["-m", "predictive_maintenance_mcp"]` resolves

5. **Restart Claude Desktop completely** after config changes

6. **Check logs**: 
   - Windows: `%LOCALAPPDATA%\AnthropicClaude\logs`
   - Look for errors like "spawn python ENOENT" or "No module named"

### Tests failing
```bash
# Ensure dev dependencies installed
pip install -e .[dev]

# Check Python version
python --version  # Should be 3.11 or 3.12

# Run validation
python validate_server.py
```

---

## System Requirements

### Minimum
- Python: 3.11+
- RAM: 4 GB
- Disk: 500 MB (including sample data)

### Recommended
- Python: 3.12
- RAM: 8 GB (for ML model training)
- Disk: 2 GB (for reports and models)

---

## Dependencies

### Core Dependencies
- `mcp[cli]>=2.0.0` - Model Context Protocol framework
- `numpy>=2.3.3` - Numerical computing
- `pandas>=2.3.3` - Data manipulation
- `scipy>=1.16.2` - Scientific computing (FFT, filters)
- `scikit-learn>=1.7.2` - Machine learning
- `plotly>=5.24.0` - Interactive visualizations
- `pydantic>=2.12.0` - Data validation
- `pypdf>=7.3.1` - PDF text extraction

### Optional Extras

Install any combination using pip extras:

```bash
# Semantic vector search (FAISS + sentence-transformers)
pip install predictive-maintenance-mcp[vector-search]

# OCR for scanned PDF manuals (Tesseract)
pip install predictive-maintenance-mcp[ocr]

# DOCX diagnostic report generation
pip install predictive-maintenance-mcp[docx]

# SSE transport for remote/enterprise deployment (networked clients)
pip install predictive-maintenance-mcp[sse]

# Everything (all optional features)
pip install predictive-maintenance-mcp[full]
```

| Extra | Packages | Purpose |
|-------|----------|---------|
| `vector-search` | `faiss-cpu`, `sentence-transformers` | Semantic document search (FAISS). Falls back to TF-IDF when not installed. |
| `ocr` | `pytesseract`, `Pillow`, `pdf2image` | OCR for scanned/image-based PDF manuals. Requires [Poppler](https://github.com/ossamamehmood/Poppler-windows/releases) on system PATH. |
| `docx` | `python-docx` | Generate structured Word (.docx) diagnostic reports. |
| `sse` | `uvicorn` | SSE/HTTP transport for remote MCP clients. Required for `--transport sse`. |
| `full` | All of the above | Install all optional features at once. |

> **Note**: `vector-search` pulls in PyTorch (~2 GB). For lightweight installs, skip it — TF-IDF keyword search works well for technical documentation.
>
> **Downloads**: the first semantic search downloads the search model, `all-MiniLM-L6-v2`, from the Hugging Face Hub. From version 5.25, transformers can also download compiled code for a model and run it. The server keeps that off by setting `USE_HUB_KERNELS=NO`; to allow it, set `USE_HUB_KERNELS=YES` in the server's environment. The setting does not stop the download of the search model.
>
> This is a precaution. With transformers 5.25.1 and 5.27.1, on a simulated graphics card and with all connections blocked, document search asked for no compiled code, with or without the setting. It was not checked on a real graphics card.

### Development Dependencies
- `pytest>=8.0.0` - Testing
- `pytest-cov>=4.1.0` - Coverage
- `black>=24.0.0` - Formatting
- `flake8>=7.0.0` - Linting
- `mypy>=1.8.0` - Type checking

---

## License

MIT License - see [LICENSE](LICENSE) file for details.

Sample vibration data: CC BY-NC-SA 4.0
