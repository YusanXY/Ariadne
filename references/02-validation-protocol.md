# User-defined validation contract template

This Skill does not choose validation policy for the user. Before measuring a
baseline or candidate, ask the user to define the fields below and store the
answers in `baseline/baseline-config.yaml`. Do not infer missing values, treat
examples as defaults, or tighten or relax a rule after seeing a result.

## Contract to fill

```text
Correctness oracle/reference:
Inputs or dataset identity:
Outputs or state to compare:
Correctness metrics:
Correctness thresholds:
Correctness repetition policy:

Primary performance metric and direction:
Timing numerator:
Timing start boundary:
Timing end boundary:
Warmup policy:
Measured repetition policy:
Comparison order or pairing:
Statistics to report:

Invalid-run conditions:
Invalid-run handling:
Machine-health observations, if any:

Profiling trigger:
Profiler/tool choice, if triggered:
Capture scope, if triggered:
Evidence-retention requirements:

Promotion or rejection rule:
```

Any field may be marked `not_applicable` when the user decides it is irrelevant.
The agent should record the user's exact rule, execute it, and report raw results
without silently adding another gate.

## Optional considerations, never defaults

The following checklist exists only to help a user design a contract. None of
these items, tools, thresholds, run counts, or statistical methods is required by
this Skill:

- Correctness may consider token IDs, logits, hidden states, log probabilities,
  routing choices, cache/KV state, or other model-specific effects.
- A baseline self-comparison may help characterize nondeterminism before a
  candidate comparison.
- Performance may use throughput, latency, TTFT, TPOT/ITL, or a user-defined
  service metric. The numerator and timing boundary should identify exactly what
  was counted.
- Ordering may be sequential, paired, interleaved, randomized, or another method
  selected by the user. Likewise, the user chooses repetitions and statistics.
- Endpoint measurements and profiler measurements answer different questions.
  Profiling tools such as NSys or NCU are optional and run only under the user's
  trigger and scope.
- Invalid-run rules may cover incomplete work, fallback, workload mismatch,
  interference, or any other condition the user selects.

Logit cosine, token equality, and logprob error are not interchangeable. If the
user selects more than one, report each independently. For a selected token
`token_t`, a possible logprob definition is:

```text
log_p(token_t) = logits_t[token_t] - logsumexp(logits_t)
```

This equation is descriptive only; it does not require logprob validation.

## Per-version record

For each tested version, snapshot the configured contract and record:

```text
contract snapshot path
raw outputs and samples
computed user-selected metrics
invalid runs and their treatment
optional profiler artifacts, if triggered
decision under the user-selected rule
artifact locations or hashes requested by the user
```

Use `assets/version-manifest.template.yaml` for implementation identity and
`assets/experiment.template.yaml` for the contract snapshot, observations, raw
artifacts, and statistics. If the evidence produces a project decision, record
it separately with `assets/decision.template.yaml`. These forms do not impose a
validation protocol.
