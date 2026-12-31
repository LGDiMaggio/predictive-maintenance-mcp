# Security Policy

## Supported Versions

Security fixes go into the newest release on PyPI, and users get them by upgrading. Older releases are not patched.

When a fix cannot wait for the next planned release, it is published on its own, on top of the newest release.

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it responsibly:

1. **Do NOT** open a public GitHub issue for security vulnerabilities
2. **Report privately**: use "Report a vulnerability" on the repository's Security tab, or email luigi.dimaggio@polito.it with subject "SECURITY: predictive-maintenance-mcp"
3. **Include**: Description of the vulnerability, steps to reproduce, potential impact, and suggested fix if available

### What to expect

This project has one maintainer, so these are aims, not guarantees:

- **Reply**: Within one week
- **Fix**: The most serious issues come first. The reply says what is planned and names a workaround if there is one
- **Credit**: Security reporters will be credited in the CHANGELOG (unless they prefer anonymity)

## Security Considerations

### Local-First Architecture

This MCP server is designed to run **locally** on your machine:

- All signal processing (FFT, envelope, statistics, ML) runs locally — no third-party analytics APIs
- Raw signal files (CSV), equipment manuals (PDF), and trained ML models never leave your filesystem
- HTML reports are generated and stored locally
- The MCP server itself makes **no network requests** during operation, with one exception: with the optional `vector-search` extra, document search downloads its text model from Hugging Face on first use and may contact the site again later
- Some HTML reports load their chart library from `cdn.plot.ly` when you open them in a browser

> **Important**: While the server processes data locally, the **analysis results** (peak frequencies, RMS values, statistical summaries, diagnostic text, manual excerpts) are returned to the LLM client and transmitted to the LLM provider's API (e.g., Anthropic, OpenAI). This is inherent to any LLM-based workflow — the LLM needs tool outputs to generate responses. Raw signal arrays are never sent in full; only computed summaries and metrics flow through the LLM.
>
> **To maximize privacy**: Use a local LLM (e.g., Ollama, LM Studio) as your MCP client — this keeps the entire pipeline on your machine with zero data leaving your network.

### File System Access

The server accesses the local filesystem for:
- Reading vibration signal data from `data/signals/`
- Reading machine manuals from `resources/machine_manuals/`
- Writing HTML reports to `reports/`
- Saving trained ML models to `models/`
- Caching extracted manual specs in `resources/cache/`

**Mitigations**:
- Manuals, reports and trained models are opened by name, only inside their own folders
- Signal files are different: a client on the same machine can load one from any path the server's account can read
- The server does not authenticate its clients: over SSE or streamable HTTP, anyone who can reach the port can call its tools. See [Authentication](docs/DEPLOYMENT.md#authentication)
- Report generation uses sanitized filenames

### Dependencies

- All dependencies are pinned with minimum versions in `pyproject.toml`
- Regular dependency audits are recommended: `pip audit`
- No dependencies with known critical vulnerabilities at time of release

### Data Privacy

- **No telemetry**: The server does not collect or transmit usage data
- **No external APIs**: All analysis runs locally; the one exception for network requests is named under Local-First Architecture
- **Sample data**: Included dataset is from public research sources (MathWorks)
- **Raw data stays local**: Your proprietary vibration signals, manuals, and models remain on your filesystem
- **Analysis results flow to LLM**: Computed metrics (frequencies, RMS, kurtosis, diagnoses) are returned to the LLM provider as tool outputs, which is inherent to MCP-based workflows. With a local LLM client, these results also stay on your machine. Offline operation has not been verified end to end
