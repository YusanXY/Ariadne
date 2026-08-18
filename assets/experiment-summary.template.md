# Experiment summary: CHANGE_ME_VERSION_ID

## Identity and contract

| Field | Value |
|---|---|
| Project | `CHANGE_ME_PROJECT_ID` |
| Version | `CHANGE_ME_VERSION_ID` |
| Candidate records | `candidates/CHANGE_ME_CANDIDATE_ID/candidate-report.md` |
| Stage or search lens | `CHANGE_ME` (the two reference lenses are optional labels) |
| Parent version | `CHANGE_ME` |
| Source repository / commit | `CHANGE_ME` / `CHANGE_ME_IMMUTABLE_COMMIT` |
| Optional patch location + SHA-256 | `CHANGE_ME_OR_NOT_APPLICABLE` |
| Baseline configuration | `baseline/baseline-config.yaml` |
| Workload fingerprint | `CHANGE_ME_SHA256` |

The implementation remains in its source repository or worktree. Candidate directories
contain only lightweight reports, commands, logs, and related profiler artifacts.

## Hypothesis and change

- Hypothesis: CHANGE_ME_CAUSAL_AND_FALSIFIABLE_STATEMENT
- Boundary expanded or fused: CHANGE_ME
- Host/control work localized to GPU: CHANGE_ME
- Communication protocol change: CHANGE_ME
- Changed files and build identity: CHANGE_ME

## User-defined validation contract

| Field | User definition |
|---|---|
| Correctness oracle and compared outputs | CHANGE_ME |
| Correctness repetitions and thresholds | CHANGE_ME |
| Performance metric and direction | CHANGE_ME |
| Timing numerator and start/end boundary | CHANGE_ME |
| Warmup and measured repetition policy | CHANGE_ME |
| Pairing/order and statistics | CHANGE_ME |
| Invalid-run policy | CHANGE_ME |
| Profiling trigger and scope | CHANGE_ME |
| Promotion rule | CHANGE_ME |

## Correctness result

- Result under the user-defined oracle: CHANGE_ME
- Metrics and thresholds actually applied: CHANGE_ME
- Baseline self-comparison, if requested: CHANGE_ME_OR_NOT_APPLICABLE
- Candidate comparison: CHANGE_ME
- Invalid runs and handling: CHANGE_ME
- Raw evidence: CHANGE_ME

Optional comparison dimensions include token equality, logits or hidden-state errors,
logprob errors, and stateful side effects. They are examples only, never defaults.

## End-to-end performance result

- Primary metric and units: CHANGE_ME
- Timing numerator and boundary: CHANGE_ME
- Warmup, repetitions, order and statistics used: CHANGE_ME
- Baseline and candidate raw samples: CHANGE_ME
- Computed comparison: CHANGE_ME
- Invalid runs and handling: CHANGE_ME
- Decision under the user-defined promotion rule: CHANGE_ME

## Optional profile evidence

Only complete this section when the user-defined profiling trigger fires.

| Candidate ID | Tool | Exact candidate-local path | Compared with | Interpretation |
|---|---|---|---|---|
| CHANGE_ME | NSys / NCU / other | `candidates/CHANGE_ME/profiles/CHANGE_ME_TOOL/CHANGE_ME_CAPTURE_ID/` | CHANGE_ME | CHANGE_ME |

## Decision and reusable search experience

- Decision: CHANGE_ME
- Measured reason, including any negative result: CHANGE_ME
- Causal explanation and available evidence: CHANGE_ME
- Why the candidate did or did not translate to end-to-end gain: CHANGE_ME
- Follow-up ideas, if any: CHANGE_ME_OR_NONE
- Version experience: `experience/CHANGE_ME_VERSION_ID/experience.md`
- Candidate reports and exact profile paths referenced by that experience: CHANGE_ME
