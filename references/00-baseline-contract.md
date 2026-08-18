# Baseline configuration template

Use this reference to collect the deployment facts supplied or approved by the user. It is a record template, not a universal acceptance gate. The user decides what makes a baseline valid, how many runs are needed, and which correctness or performance thresholds apply.

## Information to record

Fill the project copy of `baseline/baseline-config.yaml`; do not edit the Skill template for one experiment.

- Framework repository/worktree, revision, editable location, and dirty-tree handling.
- Model family, resolved weight path, served name, tokenizer/custom-code path, dtype, and quantization.
- Host and GPU inventory, TP/DP/EP/PP/CP topology, communication backend, and remote working directory.
- Environment bootstrap, complete server command, backend selectors, graph/eager configuration, and feature flags.
- Workload semantics: request/concurrency shape, input/output lengths, cache state, sampling, seed, and timing boundary.
- User-defined validation protocol: oracle, metrics, thresholds, repetitions, invalid-run policy, profiling triggers, and decision rule.
- Artifact root plus any branch, upload, retention, or publication policy.

`CHANGE_ME` is deliberately used for values the Skill cannot choose. Read-only discovery may suggest a value, but the user owns choices that materially change deployment or validation semantics.

## Useful fingerprints

Record as much identity as the project needs for meaningful comparison. Common choices include:

- resolved checkpoint/tokenizer paths and configuration or shard manifests;
- architecture, layer/expert/attention layout, quantization, and KV-cache dtype;
- framework HEAD/status/diff and custom CUDA/Triton/communication overlay hashes;
- Python, PyTorch, CUDA, driver, compiler, NCCL/NVSHMEM/DeepEP versions;
- GPU topology, rank mapping, effective server arguments, and graph buckets;
- runtime evidence for fallback, queueing, retraction, retry, OOM, NaN, or watchdog events.

Hashing every large weight shard, freezing clocks, or collecting every item above can be useful, but none is silently imposed by this Skill. Capture the identity needed by the user's protocol and note omissions explicitly. Never copy secrets or an unrestricted environment dump into artifacts.

## User-defined baseline completion

The baseline configuration contains placeholders for the user to describe:

- readiness criteria;
- correctness oracle and tolerances;
- timing method and repetition policy;
- stability/noise treatment;
- profiler requirements, if any;
- conditions that invalidate a run;
- the rule for comparing or promoting a candidate.

The lightweight search validator checks record syntax and references; it does not invent or enforce those scientific choices. A project may mark a baseline `configured`, `measured`, or `verified` according to its own protocol and describe the decision in the experiment summary.

When deployment modes differ, label them separately—for example full serving, standalone one-batch, PD-prefill, or PD-decode. Evidence from one mode does not automatically describe another.
