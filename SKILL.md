---
name: ariadne
description: Ariadne guides lightweight, evidence-driven end-to-end GPU inference optimization for SGLang or similar serving stacks. Use when Codex needs to document a serving baseline, keep project records with clear fact ownership, adapt framework backends, expand fused or communication boundaries, localize control logic on GPU, tune fused operators by MFU/SOL, validate correctness and performance under a user-defined protocol, or retain useful NSys/NCU evidence.
---

# Ariadne

Optimize the user-defined serving workload. Keep the workflow lightweight: provide structure and reusable heuristics without turning them into a fixed search policy.

## Core workflow

1. Ask the user to supply or confirm the model, weights, deployment, workload, hardware, correctness criteria, timing method, run counts, comparison statistic, and artifact location. Start from `assets/baseline-config.template.yaml`; treat every value as a project choice rather than a Skill default.
2. Inspect the framework path from server or benchmark entry through worker, model runner, model layer, backend, custom operators, communication, cache, and CUDA Graph. Add only the structural adaptation needed to expose a useful optimization boundary and preserve a callable baseline.
3. Freeze enough baseline information to make later comparisons interpretable: source/build identity, effective command, environment, topology, workload, output oracle, and raw measurements selected by the user.
4. Use `search/search-graph.yaml` for candidate topology and workflow state. Keep candidate intent, implementation identity, observations, and decisions in their respective canonical records. Record one candidate or many; choose and implement them in whatever order or grouping the evidence and project context justify. Do not require ranking, scoring, priority, a fixed candidate count, or one active candidate.
5. Iterate quickly. Make a focused change, run the cheapest user-approved check that can answer the current question, record the result, and move on when further work is unlikely to teach enough. Do not impose a fixed attempt budget.
6. Preserve useful positive, neutral, and negative evidence. Store raw profiler reports when collected and summarize why a result was accepted, rejected, retained for later, or left inconclusive. Evidence preservation is guidance, not a gate that blocks the next experiment.

Do not treat measurements from different deployment or workload contracts as paired results. Do not silently fall back from an experimental backend when doing so would invalidate the comparison.

## Load references as needed

- Read [baseline contract](references/00-baseline-contract.md) when defining deployment and model identity.
- Read [framework readiness](references/01-framework-readiness.md) when changing the serving integration.
- Use [validation protocol](references/02-validation-protocol.md) only as a template for questions and fields; the user supplies or approves thresholds, run counts, profiling scope, and promotion criteria.
- Read [search strategy](references/03-search-strategy.md) for optimization heuristics, not mandatory phase ordering.
- Read [profile evidence guide](references/04-profile-evidence-guide.md) when collecting or interpreting NSys/NCU.
- Consult [optimization patterns](references/05-optimization-patterns.md), [negative results](references/06-negative-results.md), and `references/evidence-catalog.yaml` for hypotheses grounded in past work.
- Read [search graph schema](references/07-search-graph-schema.md) for the optional record format and [workspace layout](references/08-workspace-layout.md) for artifact organization.
- Read [record ownership](references/09-record-ownership.md) before creating or changing candidate, version, experiment, decision, or experience records.

## Start or resume a project

Inspect the current worktree, running services, GPU state, and existing artifacts first. Preserve unrelated changes.

For a new project, inspect and run the initializer with an available Python 3.10+ interpreter:

```text
<python> scripts/init_optimization_workspace.py --help
<python> scripts/init_optimization_workspace.py <optimization-root> --project-id <project-id> --created-at <UTC>
```

Fill `baseline/baseline-config.yaml` with the user. Remove or mark inapplicable template fields rather than inventing values. Create later records from the candidate, version, experiment, decision, and experience assets only when the corresponding entity exists. The initializer and validator organize records; they do not choose the experiment design.

Use `scripts/validate_workspace.py <optimization-root>` after structural record changes. It checks ownership and cross-record references, not experiment quality or promotion policy.

When resuming, read the current baseline, search graph, relevant candidate and version records, experiment and decision records, and the most relevant candidate profiles before editing code. The graph need not have an active candidate.

## Keep the framework adaptable

Map the real call chain before optimizing. Depending on the target, useful adaptations may include:

- one explicit backend/worker selection shared by server and benchmark paths;
- a whole-layer, attention, MoE, or communication-chain executor boundary;
- initialization-time binding of weights, caches, workspaces, streams, and static handles;
- GPU-resident batch descriptors or metadata reused across layers;
- explicit capability errors for unsupported modes;
- independently callable native and experimental implementations.

Choose only adaptations that open the intended search space. Framework readiness is an engineering objective, not a universal checklist gate.

## Record the search without controlling it

Update `search/search-graph.yaml` often enough that another agent can reconstruct:

- which candidate records exist;
- how candidates relate to parent candidates;
- their implementation order when that order matters;
- their current project-defined workflow state.

Candidates may be added before or after investigation, explored sequentially or in parallel worktrees, combined when interactions are the hypothesis, or left unimplemented. Keep causal separation where practical, but do not encode it as a universal rule. Use snapshots or version control when history matters.

Follow the ownership rules in `references/09-record-ownership.md`: candidate YAML owns the hypothesis and proposed change; version manifests own source/build identity; experiment YAML owns measurements and profiler evidence references; decision YAML owns accept, reject, retain, or inconclusive reasoning; experience Markdown owns reusable interpretation. Do not copy machine-readable facts into the search graph.

Keep `candidates/<candidate-id>/` lightweight: start from `assets/candidate.template.yaml` and place only the canonical candidate record, commands, small logs or summaries, and candidate-local profiler captures there. Keep the implementation in its real source worktree; identify it in `versions/<version-id>/version-manifest.yaml` rather than copying the implementation into the candidate directory. When collecting profiler evidence, store it under `candidates/<candidate-id>/profiles/{nsys,ncu}/` and reference the exact capture from an experiment record.

## Use two reusable search lenses

Tag work with either or both lenses. Revisit them in any order.

### Boundary and GPU-localization lens

Look for opportunities to widen producer-to-consumer boundaries, eliminate materialized intermediates, keep masks/routing/page maps/shapes/scheduling state on GPU, reduce Host synchronization and allocation, or redesign communication handoffs and message layouts. A first fused version may regress while exposing a larger optimization surface; profile it before deciding whether that surface is useful.

### Fused-operator MFU/SOL lens

For important production shapes, estimate FLOPs and bytes and inspect the relevant compute, memory, instruction, occupancy, launch, and communication limits. Explore tiling, work assignment, staging, pipelining, layouts, quantization prologues/epilogues, reductions, specialization, and overlap. Interpret kernel changes through the end-to-end result because faster isolated kernels can perturb downstream work or expose hidden gaps.

Move freely between the two lenses. Internal tuning may reveal a better boundary; boundary work may expose a new kernel bottleneck.

## Validate under the user's protocol

Before measurement, have the user fill or approve the validation section of `baseline/baseline-config.yaml`. `references/02-validation-protocol.md` is a template, not a prescribed ladder.

The protocol may define, as appropriate:

- correctness oracle and numerical/output tolerances;
- warmup, repetitions, pairing, statistic, and noise treatment;
- timing boundary and workload numerator;
- server health and fallback checks;
- when to collect NSys, NCU, CUDA Graph traces, or longer stability runs;
- acceptance, rejection, and inconclusive-result criteria.

Run only the checks needed for the current claim and the approved protocol. Do not claim an end-to-end win from a microbenchmark or profiler counter alone.

## Preserve useful evidence

Use the conventional directories in `references/08-workspace-layout.md`, creating only what the project uses. Prefer a new version, experiment, decision, or capture ID over overwriting an old record. Start reusable experience from `assets/version-experience.template.md`, save it as `experience/<version-id>/experience.md`, and cite the candidate, version, experiment, and decision IDs that support each lesson. For a meaningful experiment, retain enough of the following to reproduce its conclusion:

- source/patch/build identity;
- exact command and workload;
- raw correctness and performance output;
- NSys/NCU reports when they informed the decision;
- concise causal interpretation and next idea;
- hashes or immutable locations for important artifacts.

Keep project state outside the Skill's static `references/` library. Promote a project lesson into that library only after its context and evidence are clear.
