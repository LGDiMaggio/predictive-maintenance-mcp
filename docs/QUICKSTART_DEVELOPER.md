# Quickstart for AI & Software Developers

> **Goal**: Understand how MCP works, run the server and inspect its tools, find your way around the code, and create your first custom diagnostic tool.
>
> **Do you want to use the server from your own agent or application?** Start with [Use It in Your Own Agent](USE_IN_YOUR_AGENT.md). This guide is about extending the server.

---

## What MCP Does Here

Industrial machines generate sensor data: vibration, temperature, pressure, acoustics. Specialists interpret this data to judge the condition of a machine.

An LLM can plan an analysis and explain the result, but it does not do the signal processing. Libraries such as NumPy, SciPy and scikit-learn do the computation, but they cannot plan or explain. The **Model Context Protocol** (MCP) connects the two. It is an open standard (by Anthropic) that defines how an LLM can discover and invoke external tools:

```
┌─────────────┐     MCP Protocol      ┌──────────────────┐
│             │ ◄──────────────────── │                  │
│    LLM      │   "What tools exist?" │   MCP Server     │
│  (Claude)   │ ────────────────────► │  (This project)  │
│             │   "Call analyze_fft"  │                  │
│             │ ◄──────────────────── │  • analyze_fft   │
│             │   {peaks: [...]}     │  • envelope      │
│             │                      │  • iso_20816     │
│             │                      │  • ml_anomaly    │
└─────────────┘                      └──────────────────┘
```

The LLM does not compute the FFT. It reads the description of the tool:
- *"There's a tool called `analyze_fft`"*
- *"It takes the id of a signal loaded with `load_signal`"*
- *"It returns peaks and frequencies"*

---

## Step 1: Set Up the Development Environment

```bash
# Clone and install with dev dependencies
git clone https://github.com/LGDiMaggio/predictive-maintenance-mcp.git
cd predictive-maintenance-mcp
python -m venv .venv

# Activate
.venv\Scripts\activate      # Windows
source .venv/bin/activate    # macOS/Linux

# Install (includes pytest, black, mypy, flake8)
pip install -e ".[dev]"

# Verify everything works
python validate_server.py
pytest -v
```

> **Using a git worktree?** A virtualenv installed with `pip install -e .` stays
> bound to the checkout that installed it, so a second worktree sharing it
> imports the *first* checkout's source without a warning. `pytest` is protected
> (`tests/conftest.py` pins the package to its own tree), but running the server
> or `validate_server.py` from a worktree needs its own environment:
> `python scripts/setup-worktree.py`. See
> [CONTRIBUTING.md](../CONTRIBUTING.md#4-working-in-a-git-worktree).

---

## Step 2: Explore the Architecture

### Project Structure

```
predictive-maintenance-mcp/
├── src/
│   ├── server.py                        ← THE SERVER (MCPServer orchestrator)
│   ├── mcp_tools/                       ← All MCP tools (one module per ISO 13374 block)
│   ├── document_reader.py               ← PDF/manual processing module (pypdf)
│   ├── report_generator.py              ← HTML report generation (Plotly)
│   └── html_templates.py                ← Report HTML templates
├── data/
│   └── signals/                         ← Vibration data (CSV/MAT/WAV/NPY/Parquet + metadata)
│       ├── real_train/                  ← 14 signals for training
│       └── real_test/                   ← 6 signals for validation
├── resources/
│   ├── machine_manuals/                 ← Equipment manuals (PDF/TXT)
│   ├── bearing_catalogs/                ← Bearing geometry database
│   └── cache/                           ← Auto-cached manual extractions
├── plugin/                              ← Claude Code plugin (skills, agents, commands)
│   └── skills/                          ← One SKILL.md per guided diagnostic workflow
│       ├── bearing-diagnosis/           ← Bearing fault detection
│       ├── quick-screening/             ← Fast health screening
│       └── report-generation/           ← Professional report orchestration
├── models/                              ← Trained ML models (joblib)
├── reports/                             ← Generated HTML reports
└── tests/                               ← Comprehensive test suite
```

### The Core: `server.py` + `mcp_tools/`

`src/server.py` creates the MCPServer instance and delegates registration to
`src/mcp_tools/` (one module per ISO 13374 block). Each tool is a plain
module-level function, registered by reference behind `refusal_boundary`:

```python
# src/mcp_tools/analysis_tools.py
from ._utils import refusal_boundary

async def analyze_fft(ctx, signal_id: str, max_frequency: float | None = None, ...):
    """FFT spectrum analysis of a stored signal with automatic peak detection."""
    # ... performs actual signal processing
    # ... returns structured results

def register(mcp):
    mcp.tool()(refusal_boundary(analyze_fft))
```

A tool therefore needs a module-level Python function and one
`mcp.tool()(refusal_boundary(fn))` line in `register()`. Tests can import the
function directly. The boundary re-raises the
`ValueError`/`FileNotFoundError` refusals a tool raises as `ToolError`, the
only type mcp 2.1+ forwards to the model, so the message reaches the model
instead of stopping in the server log; `tests/test_error_contract.py` fails
any registration that skips it.

### Tools and Prompts

| Concept | Purpose | Example | When to Use |
|---------|---------|---------|-------------|
| **Tool** | Computation & side effects | `analyze_fft()` | LLM needs to compute something |
| **Prompt** | Guided multi-step workflow | `diagnose_bearing` | LLM needs a scripted sequence of tool calls |

MCP also defines Resources (read-only data endpoints). This server registers none: signals enter through the `load_signal` tool, are listed with `list_signals`, and every analysis tool addresses them by the returned `signal_id`.

---

## Step 3: Inspect the Server Interactively

### Using MCP Inspector

Start the inspector with the published package:

```bash
npx @modelcontextprotocol/inspector uvx predictive-maintenance-mcp
```

Or from source, with the virtual environment of Step 1 activated:

```bash
npx @modelcontextprotocol/inspector python -m predictive_maintenance_mcp
```

This opens a web UI where you can:
- Browse all registered Tools and Prompts
- See each tool's parameters, types, and documentation
- Call tools with test data and see the results
- See the names and descriptions that the LLM receives

### Using Claude Desktop

Configure the server in Claude Desktop ([see INSTALL.md](../INSTALL.md)) and try:

```
What tools do you have available for vibration analysis?
```

Claude can describe the tools and their parameters, because MCP gives it this metadata.

---

## Step 4: Create Your First Tool

Let's add a new tool: **thermographic analysis** (simplified example). This demonstrates the pattern for any new diagnostic capability.

### 4.1 Write the Tool Function

Add to the relevant `src/mcp_tools/*.py` module (e.g. `analysis_tools.py`)
and register it in that module's `register()` as
`mcp.tool()(refusal_boundary(analyze_temperature_trend))`:

```python
def analyze_temperature_trend(
    temperatures: list[float],
    timestamps: list[str],
    warning_threshold: float = 80.0,
    critical_threshold: float = 100.0
) -> dict:
    """
    Analyze temperature trend data for thermal anomalies.
    
    Detects overheating patterns, calculates rate of change,
    and classifies severity based on configurable thresholds.
    
    Args:
        temperatures: List of temperature readings in °C
        timestamps: List of ISO timestamps for each reading
        warning_threshold: Warning temperature in °C (default: 80.0)
        critical_threshold: Critical temperature in °C (default: 100.0)
    
    Returns:
        Dictionary with trend analysis, anomaly detection, and severity
    """
    import numpy as np
    
    temps = np.array(temperatures)
    
    # Calculate statistics
    current = temps[-1]
    rate_of_change = np.gradient(temps).mean()  # °C per sample
    
    # Classify severity
    if current >= critical_threshold:
        severity = "CRITICAL"
        reason = "Above the critical limit you set"
    elif current >= warning_threshold:
        severity = "WARNING"
        reason = "Above the warning limit you set"
    else:
        severity = "NORMAL"
        reason = "Below the limits you set"
    
    return {
        "current_temperature": float(current),
        "max_temperature": float(temps.max()),
        "min_temperature": float(temps.min()),
        "mean_temperature": float(temps.mean()),
        "rate_of_change": float(rate_of_change),
        "severity": severity,
        "reason": reason,
        "samples_analyzed": len(temps)
    }
```

### 4.2 Write Tests

Create `tests/test_temperature.py`:

```python
import pytest

def test_analyze_temperature_normal():
    """Test normal temperature classification."""
    from predictive_maintenance_mcp.mcp_tools.analysis_tools import (
        analyze_temperature_trend,
    )
    
    result = analyze_temperature_trend(
        temperatures=[45.0, 46.0, 45.5, 46.2, 45.8],
        timestamps=["2025-01-01T00:00", "2025-01-01T01:00", 
                     "2025-01-01T02:00", "2025-01-01T03:00", 
                     "2025-01-01T04:00"]
    )
    
    assert result["severity"] == "NORMAL"
    assert result["current_temperature"] == pytest.approx(45.8)

def test_analyze_temperature_critical():
    """Test critical temperature detection."""
    from predictive_maintenance_mcp.mcp_tools.analysis_tools import (
        analyze_temperature_trend,
    )
    
    result = analyze_temperature_trend(
        temperatures=[60.0, 75.0, 90.0, 105.0, 110.0],
        timestamps=["2025-01-01T00:00", "2025-01-01T01:00",
                     "2025-01-01T02:00", "2025-01-01T03:00",
                     "2025-01-01T04:00"]
    )
    
    assert result["severity"] == "CRITICAL"
    assert "critical limit" in result["reason"]
```

### 4.3 Run Tests

```bash
pytest tests/test_temperature.py -v
```

### 4.4 Test with Claude

Restart Claude Desktop and try:

```
I have these temperature readings from a pump motor: 
45, 52, 61, 73, 85, 92, 98, 103 °C 
taken hourly. Analyze the trend.
```

Claude will automatically discover and call your new tool.

---

## Step 5: Understand the Codebase

### Key Patterns to Study

| Pattern | Where | What You'll Learn |
|---------|-------|-------------------|
| **Tool on a stored signal** | `analyze_fft()` | How a tool resolves a `signal_id` and the sampling rate declared at load time |
| **Report generation** | `generate_fft_report()` | How to create interactive Plotly HTML reports |
| **ML pipeline** | `train_anomaly_model()` | How to build scikit-learn pipelines as MCP tools |
| **Caching** | `extract_manual_specs()` | How to cache expensive operations (PDF parsing) |
| **Load, then analyze** | `load_signal()` + `analyze_fft()` | How the signal repository hands a `signal_id` to every analysis tool |

### Design Principles

1. **One module per block**: `server.py` only creates the MCPServer instance. Every tool is an importable module-level function in `src/mcp_tools/`.

2. **Tools return structured data**: each tool takes parameters, computes, and returns structured data. Some tools also write local files: reports, trained models, generated test signals, import records and the append-only asset ledger. `load_signal` attempts to record every measurement whose companion declares a `measurement` object there, and reports the outcome in `measurement.ledger_status`.

3. **Declared, never guessed**: the sampling rate and the signal unit come from the companion `_metadata.json` or from the `load_signal` call. A missing unit yields a structured refusal with a remedy, not a default.

4. **Readable errors**: tools return error messages, not stack traces. The LLM can relay these to the user in natural language.

---

## Step 6: Where to Contribute

### Good First Issues (Start Here)

Someone new to the project can complete these tasks:

| Task | Skills Needed | Impact |
|------|---------------|--------|
| ~~Add Parquet file reading support~~ | ~~Python, pandas~~ | Done in v0.5.0 (CSV, MAT, WAV, NPY, Parquet all supported) |
| Add unit conversion tool (mil ↔ mm/s ↔ g) | Python, vibration basics | Helps users with data in different unit systems |
| Improve error messages for missing metadata | Python | Better UX for new users |
| Add more bearings to the catalog | JSON editing | Expands bearing frequency lookup without writing code |

Browse all open issues: [GitHub Issues](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues). Filter by the `good first issue` label.

### Architecture Contributions (Intermediate)

- **Streaming signal support**: real-time vibration monitoring through Server-Sent Events

### Research Contributions (Advanced)

- **Deep learning models**: replace OneClassSVM with autoencoders or transformers
- **Multi-modal fusion**: combine vibration, temperature and current data
- **Transfer learning**: pre-trained models that work across different machine types

---

## Key Resources

| Resource | URL |
|----------|-----|
| **MCP Specification** | [modelcontextprotocol.io](https://modelcontextprotocol.io/) |
| **MCP Python SDK** | [github.com/modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) |
| **MCP Inspector** | [github.com/modelcontextprotocol/inspector](https://github.com/modelcontextprotocol/inspector) |
| **Project Issues** | [GitHub Issues](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues) |
| **Contributing Guide** | [CONTRIBUTING.md](../CONTRIBUTING.md) |

---

## What's Next?

1. **Read the full examples**: [EXAMPLES.md](../EXAMPLES.md), complete workflows showing every tool
2. **Browse the server code**: `src/mcp_tools/` is well-documented
3. **Pick an issue**: [Issues · good first issue](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
4. **Read the contributing guide**: [CONTRIBUTING.md](../CONTRIBUTING.md)
