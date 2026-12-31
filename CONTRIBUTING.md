# Contributing to Predictive Maintenance MCP Server

Thank you for your interest in contributing! This project thrives on **diverse contributions** — not just code. Whether you're a maintenance engineer, a Python developer, a technical writer, or a student exploring open source for the first time, there's a meaningful way for you to help.

---

## Table of Contents

- [Choose Your Contribution Path](#choose-your-contribution-path)
- [Code of Conduct](#code-of-conduct)
- [Getting Started (All Contributors)](#getting-started-all-contributors)
- [Path 1: Domain Expert (No Coding Required)](#path-1-domain-expert-no-coding-required)
- [Path 2: Software Developer](#path-2-software-developer)
- [Path 3: Technical Writer / Translator](#path-3-technical-writer--translator)
- [Path 4: Tester / QA](#path-4-tester--qa)
- [Coding Standards](#coding-standards)
- [Licensing of Contributions](#licensing-of-contributions)
- [Pull Request Process](#pull-request-process)
- [Adding New Analysis Tools](#adding-new-analysis-tools)
- [Recognition](#recognition)
- [Questions?](#questions)

---

## Choose Your Contribution Path

Not everyone contributes in the same way, and **all contributions are equally valued**. Find your path:

<table>
<tr>
<td width="50%" valign="top">

### 🔧 Path 1: Domain Expert
*Maintenance engineer, reliability analyst, vibration specialist*

**You don't need to write code.** Your industrial knowledge is the most valuable asset this project needs.

- Validate diagnostic accuracy against real-world experience
- Provide real vibration datasets (anonymized)
- Review whether fault detection results make engineering sense
- Suggest new diagnostic workflows from your daily practice

➡️ [Jump to Path 1 details](#path-1-domain-expert-no-coding-required)

</td>
<td width="50%" valign="top">

### 💻 Path 2: Software Developer
*Python developer, AI/ML engineer, full-stack dev*

**The architecture is clean and extensible.** Adding a new MCP tool is as simple as writing a Python function with a decorator.

- Add new diagnostic tools
- Write an adapter for a vendor or DAQ data format
- Improve ML models
- Build Docker support
- Enhance the report system

➡️ [Jump to Path 2 details](#path-2-software-developer)

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📖 Path 3: Technical Writer
*Documentation specialist, translator, educator*

**Clear documentation saves hours** for every future user. Help us explain complex concepts simply.

- Improve tutorials and examples
- Translate documentation
- Write case studies
- Create video walkthroughs

➡️ [Jump to Path 3 details](#path-3-technical-writer--translator)

</td>
<td width="50%" valign="top">

### 🧪 Path 4: Tester / QA
*Quality assurance, edge case hunter, validation specialist*

**Break things on purpose.** Find the inputs that make the system fail — that's how we make it robust.

- Test with unusual data formats
- Validate results against ground truth
- Report edge cases and unexpected behaviors
- Cross-platform testing (Windows/macOS/Linux)

➡️ [Jump to Path 4 details](#path-4-tester--qa)

</td>
</tr>
</table>

---

## Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment for all contributors, regardless of background or identity.

### Our Standards

**Positive behaviors:**
- Using welcoming and inclusive language
- Respecting differing viewpoints
- Accepting constructive criticism gracefully
- Focusing on what's best for the community

**Unacceptable behaviors:**
- Harassment, discrimination, or offensive comments
- Trolling, insulting, or derogatory remarks
- Publishing others' private information
- Other conduct inappropriate in a professional setting

---

## Getting Started (All Contributors)

### 1. Find Something to Work On

Browse [**Issues**](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues) and look for these labels:

| Label | Meaning |
|-------|---------|
| `good first issue` | Small, well-defined tasks perfect for newcomers |
| `help wanted` | Tasks where we specifically need community help |
| `documentation` | Writing, editing, or translating docs |
| `bug` | Something isn't working correctly |
| `enhancement` | New feature or improvement |
| `domain-knowledge` | Requires industrial/engineering expertise, not necessarily code |
| `adapter` | Vendor data adapters for the ingestion boundary — run outside the server, any language |
| `benchmark` | Measured benchmark coverage and extensions |
| `research` | Literature-grounded investigation before implementation |

**Can't find a matching issue?** [Open a discussion](https://github.com/LGDiMaggio/predictive-maintenance-mcp/discussions) to propose your idea first.

**Before you start:** search the existing
[issues](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues) and
[discussions](https://github.com/LGDiMaggio/predictive-maintenance-mcp/discussions) —
the problem you're about to solve may already be mapped, in progress, or
explained. The guides in `docs/` (quickstarts, tool catalog, adapter guide,
deployment, benchmark methodology) are the fastest way to pick up the
project's conventions in the area you're touching.

### 2. Claim the Issue

Comment on the issue: *"I'd like to work on this!"* — this prevents duplicate effort.

### 3. Set Up Your Environment

```bash
# Fork the repository on GitHub, then:
git clone https://github.com/YOUR_USERNAME/predictive-maintenance-mcp.git
cd predictive-maintenance-mcp

# Add upstream remote
git remote add upstream https://github.com/LGDiMaggio/predictive-maintenance-mcp.git

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate    # macOS/Linux

# Install development dependencies
pip install -e ".[dev]"

# Verify everything works
pytest -v
```

### 4. Working in a git worktree

If you use `git worktree` (Claude Code creates one per agent session under
`.claude/worktrees/`), read this before you trust a test run.

`pip install -e .` writes an import finder that hardcodes **one absolute
path**: the checkout that ran the install. Reuse that virtualenv from a second
worktree and `import predictive_maintenance_mcp` still resolves to the *first*
checkout. Your tests then pass or fail for reasons that have nothing to do with
the code in front of you — silently. This has cost four separate sessions real
time; the usual tell is a `__version__` or tool count matching no file you can
see.

**Running the test suite: nothing to do.** `tests/conftest.py` binds the
package to the tree it lives in and raises at collection if that ever fails, so
`pytest` is correct in every worktree.

Two exceptions, both narrow. `pytest --noconftest` disables the binding along
with everything else in that file. And a test that shells out to a child
interpreter gets no conftest either — those pass `conftest.SUBPROCESS_PIN` into
the child explicitly; a new one that shells out must do the same.

**Running anything else** — the server, a REPL, `validate_server.py` — needs a
real environment for this checkout:

```bash
python scripts/setup-worktree.py
```

It prefers `uv sync --frozen` when `uv` is on PATH and falls back to
`python -m venv` + `pip install -e ".[dev]"`, then verifies that the package
imports from this checkout. Budget ~500 MB and ~18k files per worktree; on a
OneDrive- or Dropbox-synced tree that sync cost is why it is a deliberate
command rather than something automatic.

Two things to know before running it. It refuses in the **primary** checkout
unless you pass `--primary`: there `.venv` is the environment every worktree
shares, and `uv sync` prunes to base+dev, which would silently uninstall the
optional extras the suite's `skipif` gates depend on — turning PDF coverage
off everywhere without failing anything. And the `uv` path installs from
`uv.lock`, which is not what CI resolves (`pip install -e ".[dev]"`); use
`--no-uv` when you are reproducing a CI result.

To check by hand at any time:

```bash
python -c "import predictive_maintenance_mcp as p; print(p.__file__)"
```

The printed path must sit under the worktree you are standing in — **once you
have run `setup-worktree.py` there**. Before that it will print the primary
checkout's path, which is expected: the script is opt-in, and `pytest` does not
need it.

---

## Path 1: Domain Expert (No Coding Required)

Your industrial experience is **irreplaceable**. Here's how to contribute without writing a single line of code:

### Validate Diagnostic Results

Run the server with the included test data and verify:
- Do the bearing fault frequencies make engineering sense?
- Are the ISO 20816-3 zone classifications correct for the given vibration levels?
- Would the envelope analysis results lead to the right maintenance decision?

**How to provide feedback**: Open an issue titled *"Validation: [what you tested]"* and describe what you found. Include screenshots of the HTML reports if helpful.

### Provide Real-World Datasets

We need anonymized vibration data from real machinery:
- Healthy baseline signals for different machine types
- Known fault conditions (bearing, gear, imbalance, misalignment)
- Metadata: sampling rate, shaft speed, bearing type, fault description

**Format**: CSV with one column of acceleration values + a JSON metadata file. See `data/signals/real_train/` for examples.

**Privacy**: Anonymize all data. Remove any proprietary machine identifiers, company names, or location information.

### Suggest New Diagnostic Workflows

You know what matters in the field. Open a discussion or issue describing:
- What diagnostic procedure do you follow daily?
- What information do you need that the current tools don't provide?
- What standards or guidelines should we support (VDI 3832, ISO 20816, etc.)?

### Review the Bearing Catalog

The file `resources/bearing_catalogs/common_bearings_catalog.json` contains a small set of bearings whose geometry is traceable to a public source — every entry carries a mandatory `source` citation, and `tests/test_bearing_catalog_validation.py` enforces physical validity. You can:
- Verify the geometry data against the cited sources
- Suggest additional bearing models **with a verifiable public source** (manufacturer datasheet, dataset documentation, or peer-reviewed paper)
- Provide corrections for contact angles, ball counts, or pitch diameters (with source)

This is a JSON file — you can edit it directly or provide the data in any format and we'll add it.

---

## Path 2: Software Developer

### Development Setup

```bash
# Create feature branch
git checkout -b feature/your-feature-name

# Make changes, then test
pytest -v
black --check src tests benchmarks tools
flake8 src tests benchmarks --select=E9,F63,F7,F82
python tools/check_mypy_baseline.py

# Commit with clear messages
git commit -m "feat(acquisition): add parquet file reading support

- Add load_parquet() function in signal loading
- Support both single and multi-column parquet files
- Add unit tests with synthetic data
- Update EXAMPLES.md with parquet usage

Closes #42"
```

### Good First Issues for Developers

| Task | What You'll Learn | Issue |
|------|-------------------|-------|
| **Embed measurement-time provenance in the benchmark outcomes artifact** | Benchmark artifact design, reproducibility | [#50](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues/50) |
| **CI guard that `results.json` stays derived from `outcomes.json`** | Drift-guard test design | [#51](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues/51) |
| **Enforce `file_id` uniqueness in the benchmark ops table** | Pydantic validation patterns | [#52](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues/52) |
| **Tutorial notebook: loading raw binary vibration data** | The raw-ingestion declaration contract | [#54](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues/54) |
| **End-to-end diagnostic session walkthrough in EXAMPLES.md** | The full diagnostic workflow | [#55](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues/55) |
| **Adapter example: headerless float32 captures** | The adapter / companion-file contract | [#57](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues/57) |

The full set of open contribution opportunities — benchmark extensions, external adapters, documentation, and domain-expert review — is on the [issue tracker](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues).

### How to Create a New MCP Tool

See the complete template in the [Developer Quickstart](docs/QUICKSTART_DEVELOPER.md#step-4-create-your-first-tool).

Summary:
1. Add a module-level tool function in the relevant `src/mcp_tools/*.py` module and register it in that module's `register()`
2. Write comprehensive docstring (the LLM reads this!)
3. Add tests in `tests/`
4. Update `EXAMPLES.md` if the tool adds a new workflow
5. Submit PR

### Write an Adapter

The server loads headerless raw binary files (`.bin`/`.raw`/`.dat`) through an **explicit decode declaration** — it ships no vendor parsers and infers nothing from file content or names. An adapter is any script that translates a vendor's or DAQ's metadata into that declaration, typically by emitting companion `<stem>_metadata.json` files next to the signal files. There is no plugin API and nothing to register: adapters run outside the server, in any language.

The full contract — declaration parameters, companion file schema, merge precedence, and a worked example — is in the [Adapter Guide](docs/ADAPTER_GUIDE.md).

Reference adapters live under `examples/adapters/`, one directory per adapter (`examples/adapters/stwinbox/` is the first). The convention: a standalone script that runs from the command line, a `README.md` that states what the script reads, what it declares and its limitations, an `__init__.py` so the test suite can import the decoder in-process, and no imports from the server package. The decoder uses the standard library plus NumPy at most. An adapter that needs a protocol client (an MQTT or Modbus library, for example) lists it in a `requirements.txt` in its own folder, imports it only where the connection is opened so that its tests run without it, and never adds it to the server's dependencies. Tests for an adapter live in `tests/` next to the others and build their fixtures synthetically; a check against real hardware stays a documented manual step in the adapter's README.

### Architecture Contributions

For bigger features, **open a discussion first** to align on approach:

- **Docker containerization** — Package everything into `docker run predictive-maintenance-mcp`
- **Vector search** — ChromaDB/FAISS for semantic search over large equipment manuals
- **Streaming support** — Real-time vibration signal monitoring via Server-Sent Events
- **Plugin system** — Allow external Python packages to register tools

---

## Path 3: Technical Writer / Translator

### Documentation Improvements

| Task | Impact |
|------|--------|
| Add a **video walkthrough** of the engineer quickstart | Reduces barrier for non-technical users |
| Write a **case study** using real (anonymized) data | Shows the tool's value to decision-makers |
| Improve **inline code comments** in `src/mcp_tools/` | Helps new developers understand the codebase |
| **Translate** the engineer quickstart to other languages | Expands reach globally |
| Create a **glossary** of vibration analysis terms used in the project | Bridges the gap between domains |

### Documentation Standards

- Use clear, simple language. Assume the reader may not be a native English speaker.
- Include the **"why"** alongside the **"how"** — people remember reasons better than steps.
- Every code example should be copy-pasteable and testable.
- Use screenshots or diagrams for visual concepts (reports, architecture).

---

## Path 4: Tester / QA

### What to Test

| Test Category | What to Try | Why It Matters |
|---------------|-------------|----------------|
| **Edge cases** | Very short signals (10 samples), very long signals (10M+), zero values, NaN values | Robustness |
| **Format variations** | CSV with headers, without headers, different delimiters, numeric formats | Real-world data is messy |
| **Cross-platform** | Run all tests on Windows, macOS, and Linux | Consistent experience |
| **Integration** | Full workflow: load → analyze → report → ML train → predict | End-to-end validation |
| **Ground truth** | Compare results against known reference values from textbooks or certified tools | Accuracy guarantee |

### How to Report Issues

Use this template when filing bugs:

```markdown
**Bug Description:**
Brief description of what went wrong

**Steps to Reproduce:**
1. Load signal file X
2. Run tool Y with parameters Z
3. Observe error

**Expected Behavior:**
What should happen

**Actual Behavior:**
What actually happens (include full error message)

**Environment:**
- OS: Windows 11 / macOS 14 / Ubuntu 22.04
- Python: 3.11.x / 3.12.x
- Server version: x.y.z
```

---

## Coding Standards

### Python Style

- **Formatter**: `black` (run before every commit)
- **Linter**: `flake8` (max line length: 120)
- **Type checker**: `mypy` (use type hints for all function signatures)
- **Docstrings**: Google style
- **Imports**: Standard library → Third-party → Local

```bash
# Quick check before committing
black src tests benchmarks tools
flake8 src tests benchmarks --select=E9,F63,F7,F82
flake8 src tests benchmarks --exit-zero --max-complexity=20 --max-line-length=120  # style warnings, not blocking
python tools/check_mypy_baseline.py
pytest -v
```

### Testing Requirements

- **>80% coverage** for new code
- **100% coverage** for critical analysis functions (FFT, envelope, ISO)
- All tests must pass before PR submission

```bash
pytest --cov=src --cov-report=term-missing
```

Pull requests also build the wheel and smoke-test the installed package, and a weekly audit reruns the suite at the dependency floors and at the newest releases.
[docs/QUALITY_AUDITS.md](docs/QUALITY_AUDITS.md) explains what runs where, how to run each check locally, and how to triage what the audit reports.

Tests that read the sample recordings under `data/` carry the `research_data` marker. They are skipped unless `PMM_RESEARCH_DATA=1` is set and the files are in the checkout, and each skip states which of the two applies. CI checks out the repository without those folders.

---

## Licensing of Contributions

Predictive Maintenance MCP is released under the [MIT License](LICENSE). By contributing, you agree that your contribution is licensed under the same MIT License. You keep the copyright of your work; no copyright assignment or separate agreement is needed.

### Sign off your commits

Every commit in a pull request must end with a sign-off line:

    Signed-off-by: Your Name <your.email@example.com>

With it you certify the [Developer Certificate of Origin 1.1](DCO), whose full text is in the `DCO` file. `git commit -s` adds the line from your Git `user.name` and `user.email`. Use a name you are known by; your GitHub no-reply address is fine. To sign off commits already on your branch, run `git rebase --signoff main` and force-push the branch. The sign-off is public and stays in the project's history.

A sign-off does not transfer your copyright. Your contribution is licensed under the MIT License as described above, and you keep the copyright.

### AI assistance and material from elsewhere

- You may use AI tools. You are responsible for everything you submit: review it, test it, and be able to explain it. Please say in the pull request description that AI assistance was used.
- Do not submit code, text or images copied from elsewhere unless their license allows distribution under the MIT License. Keep the original copyright and license notice, and name the source in the pull request.
- Data files, such as vibration recordings, need their source and license stated in the pull request. Maintainers decide whether and where they can be hosted.

---

## Pull Request Process

### Before Submitting

1. Update your fork: `git fetch upstream && git merge upstream/main`
2. Run all checks: `pytest -v && black --check src tests benchmarks tools && flake8 src tests benchmarks --select=E9,F63,F7,F82`
3. Write clear commit messages (see format below)
4. Sign off every commit (`git commit -s`); see [Licensing of Contributions](#licensing-of-contributions).

### Commit Message Format

```
<type>(<scope>): <subject>

<body>

<footer>
```

**Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

**Scope**: the area the change touches (e.g. `analysis`, `reports`, `acquisition`, `benchmark`, `docs`)

**Example:**
```
feat(analysis): add bearing frequency calculator tool

- Implements calculate_bearing_frequencies() function
- Adds validation for bearing parameters
- Includes comprehensive unit tests
- Updates README with usage examples

Closes #42
```

### PR Description Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Tests added/updated
- [ ] All tests pass
- [ ] Coverage maintained/improved

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-reviewed
- [ ] Documentation updated
- [ ] No breaking changes (or documented)

## Related Issues
Fixes #123
```

### Review Timeline

PRs are typically reviewed on a **weekly basis**. Critical bug fixes may receive faster attention.

---

## Adding New Analysis Tools

### Template

```python
# Registered in the module's register(): mcp.tool()(refusal_boundary(new_analysis_tool))
def new_analysis_tool(
    file_path: str,
    sampling_rate: float,
    parameter1: float,
    parameter2: str | None = None
) -> dict:
    """
    Brief description of what the tool does.
    
    Args:
        file_path: Path to signal file (required)
        sampling_rate: Sampling frequency in Hz (required)
        parameter1: Description (required)
        parameter2: Description (optional, default: None)
    
    Returns:
        Dictionary with analysis results
    """
    # 1. Load and validate signal
    # 2. Validate parameters
    # 3. Perform analysis
    # 4. Return structured results
```

### Checklist for New Tools

- [ ] Function implements core algorithm correctly
- [ ] Input validation for all parameters
- [ ] Clear error messages (the LLM relays these to users!)
- [ ] Comprehensive docstring (the LLM reads this to decide when to call the tool!)
- [ ] Unit tests with >80% coverage
- [ ] Integration test with sample data
- [ ] EXAMPLES.md updated (if new workflow)

---

## Recognition

Contributors will be:
- **Acknowledged** in release notes for the version including their contribution
- **Mentioned** in relevant documentation sections they contributed to
- **Credited** in commit history with proper attribution

**Major Contributors** (significant features or sustained contributions) may receive:
- Highlighted mention in README.md
- Co-authorship on research publications using this work (if applicable)
- Invitation to join as project collaborator

---

## Questions?

- **General questions**: [Open a Discussion](https://github.com/LGDiMaggio/predictive-maintenance-mcp/discussions)
- **Bug reports**: [Open an Issue](https://github.com/LGDiMaggio/predictive-maintenance-mcp/issues)
- **Security issues**: Email directly to the repository owner (contact in GitHub profile)
- **Contribution ideas**: [Start a Discussion](https://github.com/LGDiMaggio/predictive-maintenance-mcp/discussions) — we'll help you find the right approach

---

**Every contribution matters. The smallest fix improves the experience for every future user.** 🚀
