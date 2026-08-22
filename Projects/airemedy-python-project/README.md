# AIRemedy Python

**AI Code Modernization & Security Remediation Agent**

AIRemedy Python scans repositories, normalizes security and quality findings, asks an LLM for a structured remediation plan, executes safe local tools, validates proposed patches in an isolated copy, and requires explicit human approval before changing the working tree.

This repository contains only the Python implementation of AIRemedy.

It is intentionally designed as an interview-grade portfolio project for an **AI Developer Enablement Engineer / Developer Platform / AI Engineering** role.

## Why this project is relevant

| Role requirement | AIRemedy evidence |
|---|---|
| Go/Golang | Go CLI, packages, interfaces, tests, subprocess orchestration |
| AI/LLM tooling | OpenAI Responses API adapter + provider interface |
| Code analysis agents | Issue context + structured plan + local tool loop |
| Automated remediation | Unified diff generation and validation |
| Migration | Go dependency update report and major-version risk |
| Security remediation | Built-in rules + optional Semgrep + SARIF import |
| CI/CD | GitHub Actions build/test/vet/security workflows |
| Developer workflow | `scan`, `fix`, `migrate`, `serve`, `git` commands |
| Troubleshooting | Doctor command, structured output, validation logs |
| Platform engineering | Stable report schema, extension points, local dashboard |
| Measurement | JSON reports and JSONL remediation events |

## Architecture

```text
Repository / CI
      |
      v
  Go CLI
      |
      +--> Scanner --------> Built-in rules / Go AST / optional Semgrep / SARIF
      |
      +--> Issue Report
      |
      +--> Agent ----------> LLM Provider
      |                         |
      |                         +--> structured remediation plan
      |
      +--> Local Tools <--------+
      |    read/search/build/test/git
      |
      +--> Patch Validation
      |       |
      |       +--> isolated temp copy
      |       +--> git apply --check
      |       +--> go test
      |
      +--> Human approval
      |
      +--> CI/CD + Dashboard
```

## Safety model

The LLM is **not trusted to directly modify the developer's repository**. AIRemedy treats model output as a proposal. A patch must be syntactically applicable and pass validation in a temporary copy. Applying it to the working tree is an explicit opt-in action.

## Requirements

- Go 1.23+ for the included source; Go 1.26.5 is a current stable release and is recommended when available.
- Git for patch validation and repository operations.
- Optional: Ruff, Semgrep, `govulncheck`. Ruff runs automatically for Python files when installed.
- Optional: an OpenAI, Anthropic, or Gemini API key for real AI-generated plans/patches.

The default LLM provider is **mock**, so the project runs locally without any API key.

To use Gemini for remediation, set these environment variables in PowerShell. AIRemedy uses Gemini only for `fix`; scanning remains local and deterministic.

```powershell
$env:AIREMEDY_LLM_PROVIDER="gemini"
$env:GEMINI_API_KEY="your-key"
$env:GEMINI_MODEL="gemini-2.5-flash"
$env:GEMINI_BASE_URL="https://generativelanguage.googleapis.com/v1beta"
```

Then verify the configuration:

```powershell
airemedy.exe doctor
```

For Python lint findings such as unused imports, unused loop variables, naming issues, and unnecessary semicolons, install Ruff:

```powershell
python -m pip install ruff
```

## Quick start

### Python implementation

Install the Python package and test dependencies:

```powershell
python -m pip install ".[test]"
python -m pytest -q tests
python -m airemedy scan .\temp.py
python -m airemedy doctor
```

Python commands are available as `python -m airemedy ...` or, after installation, `airemedy-py ...`:

```text
airemedy-py version
airemedy-py scan <repo>
airemedy-py fix <repo> --issue ISSUE-001
airemedy-py migrate <repo>
airemedy-py serve <repo>
airemedy-py git <repo>
```

The Python `migrate` command reads pinned dependencies from `pyproject.toml` and requirements files. The original Go `migrate` command remains available for Go modules.

### Windows PowerShell

```powershell
git clone <your-repo-url>
cd airemedy
go test ./...
go build -o airemedy.exe ./cmd/airemedy
airemedy.exe doctor
airemedy.exe scan .\examples\vulnerable-app
airemedy.exe scan .\temp.py
```

### macOS/Linux

```bash
git clone <your-repo-url>
cd airemedy
go test ./...
go build -o airemedy ./cmd/airemedy
./airemedy doctor
./airemedy scan ./examples/vulnerable-app
```

## Run the dashboard

```bash
./airemedy serve ./examples/vulnerable-app
```

Then open:

`http://127.0.0.1:8787`

The dashboard reads `.airemedy/report.json` and displays severity and category counts plus findings.

## Use real LLM remediation

AIRemedy uses the OpenAI Responses API through a small provider abstraction. Create an API key and keep it in an environment variable; do not commit it to Git.

macOS/Linux:

```bash
export AIREMEDY_LLM_PROVIDER=openai
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-5-mini"
```

PowerShell:

```powershell
$env:AIREMEDY_LLM_PROVIDER="openai"
$env:OPENAI_API_KEY="your-key"
$env:OPENAI_MODEL="gpt-5-mini"
```

Then:

```bash
./airemedy scan ./your-repository
./airemedy fix ./your-repository --issue ISSUE-001
```

The AI output is expected to be JSON containing:

- summary
- risk
- tool actions
- unified diff
- confidence
- notes

The agent executes only its allowlisted local tools.

## Applying a fix

```bash
./airemedy fix ./your-repository --issue ISSUE-001 --apply
```

Even with `--apply`, AIRemedy asks for an explicit `YES` confirmation. Never run AI-generated patches against production repositories without your organization's review controls.

## Security integrations

### Semgrep

If `semgrep` is installed:

```bash
./airemedy scan . --semgrep
```

### Ruff

Ruff runs automatically when scanning Python files if it is installed. The `--ruff` flag is retained for compatibility but is no longer required:

```powershell
airemedy.exe scan .\temp.py
```

### govulncheck

If `govulncheck` is installed:

```bash
./airemedy scan . --govulncheck
```

### CodeQL / SARIF

AIRemedy can import findings from tools that emit SARIF:

```bash
./airemedy scan . --sarif results.sarif
```

This makes the internal issue model compatible with a broader security-tooling ecosystem without requiring those tools for the local MVP.

## Dependency modernization

```bash
./airemedy migrate .
```

This calls `go list -m -u -json all`, records available updates and flags major-version changes for human review.

## CI/CD

The repository contains:

- `.github/workflows/ci.yml` — build, test, vet and demo scan.
- `.github/workflows/security.yml` — Go vulnerability scan.

GitHub Actions workflows live under `.github/workflows` and can be triggered by pushes or pull requests.

## Useful commands

```text
airemedy version
airemedy doctor
airemedy scan <repo>
airemedy scan <repo> --semgrep --govulncheck
airemedy scan <repo> --sarif results.sarif
airemedy fix <repo> --issue ISSUE-001
airemedy fix <repo> --issue ISSUE-001 --apply
airemedy migrate <repo>
airemedy serve <repo>
airemedy git <repo>
```

## Project structure

```text
cmd/airemedy/          CLI entry point
internal/scanner/      deterministic rules, Go AST, Semgrep/SARIF adapters
internal/agent/        remediation orchestration and tool loop
internal/llm/          provider interface, mock, OpenAI adapter
internal/validator/    build/test/patch validation in temp copies
internal/patcher/      guarded git patch application
internal/analyzer/     dependency modernization
internal/gitops/       read-only Git helpers
internal/metrics/      JSONL outcome events
internal/server/       local dashboard
internal/report/       report serialization/display
examples/              deliberately vulnerable demo repo
docs/                   architecture + interview demo
```

## Engineering decisions to explain in an interview

### Why Go?

A developer-enablement tool benefits from a compiled, portable CLI, straightforward concurrency, low runtime overhead and strong support for process execution and filesystem operations.

### Why a provider interface?

The remediation engine should not be coupled to one model vendor. `llm.Provider` is the seam for adding other hosted or local models.

### Why deterministic scanners plus an LLM?

Security and code-quality detection should be reproducible whenever possible. The LLM is most useful for contextual reasoning, migration planning and generating a human-reviewable patch.

### Why validate in a temporary copy?

A failed patch should not corrupt the developer's working tree. AIRemedy copies the repository, checks the diff and runs tests there before any optional application to the real tree.

### How would you take this to production?

Add AST/data-flow analysis for each supported language, CodeQL/Semgrep policy packs, SBOM and dependency intelligence, a queue-backed worker service, repository/PR integration, OIDC-based CI authentication, secret redaction, structured tracing, model evaluation, prompt/version management, approval policies, persistent metrics and a multi-tenant developer portal.

## Limitations

This is an interview/portfolio platform, not a production security scanner. Built-in pattern rules can produce false positives and false negatives. External scanners should be used for authoritative security analysis, and AI-generated changes must receive normal engineering review.

## Interview demo

See `docs/DEMO.md` for a 10-minute walkthrough and `docs/ARCHITECTURE.md` for the system design.
