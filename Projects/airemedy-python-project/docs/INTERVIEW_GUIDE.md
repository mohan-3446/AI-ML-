# AIRemedy Interview Guide

## 30-second pitch

> I built AIRemedy, a Go-based AI developer-enablement platform for code modernization and security remediation. It scans repositories using deterministic rules and optional security tools, normalizes findings, sends contextual issues to an LLM through a provider abstraction, executes an allowlisted tool loop, validates generated patches in an isolated copy, and requires human approval before changing the working tree. I also integrated CI/CD, dependency migration reporting, SARIF ingestion, a local dashboard and outcome metrics.

## Draw this architecture

```text
Developer
  |
  v
Go CLI -> Scanner -> Issue Store -> Agent -> LLM
                       |             |
                       |             +-> read/search/test/build/git tools
                       |             |
                       +-------------+-> Patch -> isolated validation
                                             |
                                             +-> human approval -> repo
                                             |
                                             +-> CI/CD + metrics
```

## Questions you should be ready for

### What problem are you solving?

Large engineering organizations spend significant time on repetitive dependency upgrades, security remediation and legacy-code changes. AIRemedy aims to shorten that cycle while keeping validation and human control in the loop.

### Why not just use GitHub Copilot?

Copilot is primarily an interactive developer assistant. AIRemedy is a workflow/orchestration layer: detect a fleet-wide issue, gather evidence, generate a remediation plan, validate the change, measure outcomes and integrate with CI/CD.

### What makes it an agent?

The model can propose a sequence of allowlisted actions. The runtime executes those actions, observes their results, and can feed validation failures back into another attempt. The model does not get arbitrary shell access.

### How do you control hallucinations?

Ground the prompt in repository context, restrict outputs to a schema, limit available tools, validate patches mechanically, run tests/static checks, and require approval before application.

### How would you evaluate the AI?

Create a benchmark set of known vulnerabilities and migrations. Measure patch applicability, test-pass rate, security regression rate, false-positive rate, developer acceptance, retries per issue and time-to-remediation.

### What happens when a patch fails?

The patch is rejected in the temporary copy. The validation output can become context for another agent attempt, subject to a retry budget. The working tree remains untouched.

### How would you scale it?

Move repository jobs to a queue-backed worker service. Cache repository metadata, parallelize independent scans, rate-limit LLM calls, use model routing by task complexity, persist artifacts, and isolate jobs by tenant/repository.

### How would you secure it?

Never expose arbitrary shell execution to the model. Use an allowlist of tools, least-privilege CI credentials, secret redaction, network egress controls, repository permission checks, signed artifacts, audit logs and human approval policies.

## Strong technical talking points

- Go interfaces provide provider and tool abstraction.
- `context.Context` controls timeouts and cancellation.
- Subprocesses are explicit and bounded.
- Reports use a stable JSON schema.
- SARIF provides interoperability with security tooling.
- Unified diffs are human-reviewable and Git-compatible.
- Validation occurs outside the developer's working tree.
- CI workflows run on pull requests and pushes.
- Metrics focus on outcomes rather than token counts.

## Honest limitations

Do not claim the built-in scanner replaces CodeQL, Semgrep or a commercial SAST product. Do not claim an LLM-generated patch is automatically secure. The engineering value is the orchestration, validation, controls and measurable workflow improvement.
