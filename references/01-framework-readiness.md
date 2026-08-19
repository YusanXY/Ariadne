# Framework readiness and structured adaptation

Before optimizing kernels, inspect whether the upper framework exposes a stable path to the intended implementation. This is a lightweight design checklist, not a fixed test gate; select and record the checks appropriate to the user's deployment and validation protocol.

## 1. Map the path actually under test

Trace the relevant entry point from request to device code:

```text
CLI or benchmark
  -> argument parsing / factory
  -> worker and scheduler
  -> model runner / batch metadata
  -> model or decoder-layer dispatch
  -> attention, MoE, linear, and communication backends
  -> CUDA/Triton/library entry points
  -> cache, output, and sampling side effects
```

Check current source rather than relying on memory. A benchmark can instantiate a runner directly and bypass the server Worker. Useful things to note are selectors, tensors and metadata crossing each boundary, cache/workspace ownership, streams, host reads, D2H copies, synchronizations, collectives, graph restrictions, and fallback behavior.

Save a small call graph or table with file/line references in the project workspace if it helps later iterations.

## 2. Establish a structured optimization path

Common adaptations include:

- explicit baseline and optimized selectors;
- a shared factory for server and benchmark paths, or a documented equivalence between them;
- a coarse boundary such as a decoder layer, attention block, or MoE block;
- one-time binding of weights, caches, workspaces, streams, and communication handles;
- one reusable device-side batch descriptor instead of per-layer Host reconstruction;
- a visible specialization/support matrix for model, topology, dtype, shape, and Graph bucket;
- independently selectable baseline code kept as an oracle.

The useful boundary is the widest region that makes subsequent fusion or GPU-side control practical. A whole-layer executor may still contain multiple GEMMs, attention kernels, collectives, and synchronization points. Wrapping the old Python sequence without changing dataflow is structural scaffolding, not evidence of GPU localization by itself.

## 3. Make dispatch observable

For specialized paths, explicit failure outside the supported contract is usually easier to debug than silent fallback. Possible checks—chosen by the user/project—include:

- selector/type inspection;
- an unsupported-configuration error check;
- poisoning the baseline path while exercising the optimized path;
- propagating an injected optimized-kernel failure;
- runtime counters or log sentinels for the selected implementation;
- trace inspection for expected kernels or communication signatures;
- checking whether measured shapes replay the intended Graph bucket.

These are examples, not mandatory tests. If a project intentionally permits fallback, record that behavior and define in the user validation protocol whether fallback runs are comparable.

## 4. Suggested records

Store only what is useful for the project. A typical lightweight layout is:

```text
baseline/baseline-config.yaml
baseline/logs/
versions/<version-id>/version-manifest.yaml
experiments/<experiment-id>/experiment.yaml
candidates/<candidate-id>/candidate.yaml
candidates/<candidate-id>/logs/framework/call-graph.md
candidates/<candidate-id>/logs/framework/support-matrix.yaml
candidates/<candidate-id>/logs/framework/dispatch-checks.*
```

NSys/NCU directories are available when the user protocol or diagnosis calls for them; they are not required merely to create a candidate record.

In the experiment observation, distinguish what was observed, contradicted,
missing, or assumed. Keep implementation identity in the version manifest and
the optimization hypothesis in the candidate record. The user decides whether
the available evidence is enough to begin optimization.
