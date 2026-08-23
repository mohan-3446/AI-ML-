# 10-minute interview demo

## 1. Build

```bash
go test ./...
go build -o airemedy ./cmd/airemedy
```

## 2. Diagnose the machine

```bash
./airemedy doctor
```

## 3. Scan the deliberately vulnerable repository

```bash
./airemedy scan ./examples/vulnerable-app
```

Explain that the scanner combines deterministic pattern checks, Go AST inspection and optional external tools.

## 4. Show the JSON report

Open:

```text
examples/vulnerable-app/.airemedy/report.json
```

Explain the stable schema: issue ID, severity, category, source, location, confidence and fix hint.

## 5. Start the dashboard

```bash
./airemedy serve ./examples/vulnerable-app
```

Open `http://127.0.0.1:8787`.

## 6. Explain AI remediation

```bash
AIREMEDY_LLM_PROVIDER=openai OPENAI_API_KEY=... ./airemedy fix ./repo --issue ISSUE-001
```

The real provider asks the model for a structured remediation plan and unified diff. The agent then runs tools and validates the patch in an isolated copy.

## 7. Show safety

Explain that `--apply` is opt-in and requires typing `YES`. A generated patch must first pass `git apply --check` and the repository's tests.

## 8. Show migration workflow

```bash
./airemedy migrate ./repo
```

Explain major-version upgrades and why migrations need tests and human review.

## 9. Show CI/CD

Open `.github/workflows/ci.yml` and explain that pushes and pull requests trigger build, test, vet and demo scanning.
