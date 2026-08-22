# AIRemedy Architecture

```text
Developer / CI
      |
      v
 +--------------------+       +--------------------+
 | Go CLI              |       | Python CLI          |
 | scan/fix/migrate    |       | scan/fix/migrate    |
 +---------+----------+       +---------+----------+
          |
          v
+--------------------+       +-------------------+
| Discovery/Scanner   |-----> | SARIF/Optional    |
| patterns + Go AST   |       | Semgrep/CodeQL    |
+---------+----------+       +-------------------+
          |
          v
+--------------------+
| Issue Normalizer    |
+---------+----------+
          |
          v
+--------------------+
| Agent Orchestrator  |
| context -> plan ->  |
| tools -> validate   |
+----+-----------+----+
     |           |
     v           v
  LLM API     Local Tools
              read/search/build/test/git
     |           |
     +-----+-----+
           v
     Patch + Validation
           |
     +-----+------+
     |            |
  Human        CI/CD
 approval       gate
```

## Trust model

1. Scanning is deterministic where possible.
2. The LLM is treated as an untrusted suggestion engine.
3. Generated patches are never applied before validation.
4. Validation runs in a temporary copy.
5. Production-impacting changes require explicit human approval.
6. API keys are read from environment variables and never written to reports.

## Extension points

- `internal/scanner`: add language-specific rules and SARIF adapters.
- `internal/llm`: add provider implementations behind `Provider`.
- `internal/agent`: add safe tools and retry policies.
- `internal/validator`: add unit, integration, static-analysis and policy gates.
- `internal/server`: replace the embedded dashboard with an enterprise UI later.

## Python implementation

The repository also contains an additive Python implementation in `src/airemedy`. It mirrors the report, scanner, remediation, patch validation, Git, metrics, and dashboard concepts of the Go implementation. Run it with `python -m airemedy` or the installed `airemedy-py` command. The Python migration analyzer reads `pyproject.toml` and requirements files; the original Go module analyzer remains available in the Go CLI.
