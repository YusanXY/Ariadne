---
name: glm52-agentic
description: Optimize GLM-5.2 end-to-end inference on 8x B300 with SGLang 0.5.12 using Ariadne's evidence, C3 IR, Recipe/Primitive, backend lowering, and tuning protocols. Use for the migrated Req128/local-M16 GLM-5.2 project profile; use the general Ariadne Skill for other models or platforms.
---

# GLM-5.2 Agentic Optimization

Optimize the user-defined GLM-5.2 serving workload. Keep the workflow lightweight: provide structure and reusable heuristics without turning them into a fixed search policy.

## Migrated project profile

Use `examples/glm52/` as the configuration seed for the historical GLM-5.2
FP8 standalone decode workload on 8x B300. Read its README and baseline before
starting work. The remote paths, source revision, build, topology, and machine
state are historical facts that must be revalidated on the target system.

Do not edit the seed as live project state. Copy it to the optimization
workspace selected by the user, preserve the baseline as a callable reference,
and create new ownership-separated Candidate, Version, Experiment, Decision,
IR, Recipe/Primitive, backend, and Experience records there. Historical
measurements in `references/source-reports/` are retrieval evidence, not new
measurements and not permission to reuse an old acceptance decision.

The migrated workload assumes Req128, explicit DP route `[16]x8`, exact local
M16 CUDA Graph replay, and fail-closed handling of queueing, retraction, eager
execution, padding, or backend fallback. Treat each assumption as part of the
user-approved contract; revise the copied baseline when the actual workload
differs instead of silently adapting the measurement.

## Core workflow

1. Ask the user to supply or confirm the model, weights, deployment, workload, hardware, correctness criteria, timing method, run counts, comparison statistic, and artifact location. Start from `assets/baseline-config.template.yaml`; treat every value as a project choice rather than a Skill default.
2. Inspect the framework path from server or benchmark entry through worker, model runner, model layer, backend, custom operators, communication, cache, and CUDA Graph. Add only the structural adaptation needed to expose a useful optimization boundary and preserve a callable baseline.
3. Freeze enough baseline information to make later comparisons interpretable: source/build identity, effective command, environment, topology, workload, output oracle, and raw measurements selected by the user.
4. Translate the relevant observed execution into C3 Runtime Execution Graph IR before proposing an IR-driven optimization. Correlate source, NSys, or NCU evidence to stable IR operation IDs through observation records; preserve unknown semantics instead of inventing detail.
5. Retrieve an Agentic Recipe from the observations and current IR. A Recipe owns its complete rationale, applicability, ordered Primitive Pass pipeline, missing Pass declarations, and backend obligations. When no Recipe fits, create a specialized Recipe first; generalize it later only when useful.
6. Execute available Primitive Passes to produce target IR. If a step is missing, define and independently review the strict action contract, implement and test it, then update the Recipe step. Target IR may exceed current backend capability; use it to guide backend changes and track realization separately from IR transformation.
7. For delegated backend work, freeze a Lowering Task containing the target IR digest and slice, observable boundary, exact Recipe obligations, Target Profile, Framework Contract, allowed implementation freedom, forbidden semantic changes, and required validation. The Main Agent owns this authorization; a Lowering Agent may not silently edit target semantics.
8. Have the Lowering Agent create a lightweight Plan that assigns every Task operation to a fail-closed Pattern, Kernel Capsule, external runtime/library, adapter, or explicit missing capability. Return a Result with realized IR and source mapping, a blocker, a target-IR change request, or a contract ambiguity. Keep this backend protocol independent of frontend schema details beyond stable references.
9. Tune only within a Session that freezes target semantics and declares implementation-level search dimensions. Create a new Attempt for each bounded hypothesis, cite canonical Experiments instead of copying measurements, and route semantic changes back to the Main Agent. Separate lowering certification from performance selection.
10. Use `search/search-graph.yaml` for candidate topology and workflow state. Keep candidate intent, IR, observations, Recipe/Primitive definitions, backend handoff/realization records, implementation identity, measurements, decisions, and conclusions in their respective canonical records. Do not require ranking, scoring, priority, a fixed candidate count, or one active candidate.
11. Iterate quickly. Make a focused change, run the cheapest user-approved check that can answer the current question, record the result, and move on when further work is unlikely to teach enough. Do not impose a fixed attempt budget.
12. Preserve useful positive, neutral, and negative evidence. Store raw profiler reports when collected and write one reusable conclusion per experience entry, citing canonical IDs rather than copying evidence. Evidence preservation is guidance, not a gate that blocks the next experiment.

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
- Read [C3 Runtime Execution Graph IR](references/10-runtime-execution-graph-ir.md) before writing or transforming IR.
- Read [agentic compiler components](references/11-agentic-compiler-components.md) before creating or changing Primitive Passes, Recipes, IR observations, or conclusion entries.
- Read [self-evolution protocol](references/12-self-evolution-protocol.md) when model optimization requires a missing Primitive, an IR extension, or backend work driven by target IR.
- Read [backend lowering protocol](references/13-backend-lowering-protocol.md) before delegating target-IR realization, defining a framework adapter, adding a Lowering Pattern, or creating a Kernel Capsule.
- Read [backend tuning loop](references/14-backend-tuning-loop.md) before iterating on lowering choices or device implementation parameters.

## Start or resume a project

Inspect the current worktree, running services, GPU state, and existing artifacts first. Preserve unrelated changes.

For a new project, inspect and run the initializer with an available Python 3.10+ interpreter:

```text
<python> scripts/init_optimization_workspace.py --help
<python> scripts/init_optimization_workspace.py <optimization-root> --project-id <project-id> --created-at <UTC>
```

Fill `baseline/baseline-config.yaml` with the user. Remove or mark inapplicable template fields rather than inventing values. Create later records from the candidate, version, experiment, decision, and experience assets only when the corresponding entity exists. The initializer and validator organize records; they do not choose the experiment design.

Use `scripts/validate_workspace.py <optimization-root>` after incremental record changes. Default mode permits `CHANGE_ME` drafts while checking structure, ownership, canonical paths, Recipe-to-Primitive resolution, lifecycle consistency, and cross-record references. Run `scripts/validate_workspace.py <optimization-root> --strict` before treating observations, compiler records, or conclusions as complete; strict mode also rejects unresolved placeholders and missing completion evidence. Neither mode proves CUDA semantics, backend correctness, experiment quality, or performance.

When the project has backend records, also run `scripts/validate_backend_workspace.py <optimization-root>`. Its independent schema keeps framework and target details out of the frontend validator. Use `--strict` before accepting a Lowering Result or closing a Tuning Session.

Create new IR/compiler records without overwriting existing records:

```text
<python> scripts/scaffold_compiler_record.py <optimization-root> ir <ir-id>
<python> scripts/scaffold_compiler_record.py <optimization-root> observation <observation-id>
<python> scripts/scaffold_compiler_record.py <optimization-root> primitive <primitive-id> --version <semver>
<python> scripts/scaffold_compiler_record.py <optimization-root> recipe <recipe-id> --version <semver>
<python> scripts/scaffold_compiler_record.py <optimization-root> experience <experience-id>
```

Create backend records independently from frontend/compiler records:

```text
<python> scripts/scaffold_backend_record.py <optimization-root> target <target-profile-id>
<python> scripts/scaffold_backend_record.py <optimization-root> framework <framework-contract-id>
<python> scripts/scaffold_backend_record.py <optimization-root> pattern <pattern-id> --version <semver>
<python> scripts/scaffold_backend_record.py <optimization-root> capsule <capsule-id> --version <semver>
<python> scripts/scaffold_backend_record.py <optimization-root> task <task-id>
<python> scripts/scaffold_backend_record.py <optimization-root> plan <plan-id>
<python> scripts/scaffold_backend_record.py <optimization-root> result <result-id>
<python> scripts/scaffold_backend_record.py <optimization-root> tuning-session <session-id>
<python> scripts/scaffold_backend_record.py <optimization-root> tuning-attempt <attempt-id> --session-id <session-id>
```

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

For IR-driven work, keep the same separation: the Runtime IR owns execution structure; IR observations own evidence-to-operation correlation; Primitive records own deterministic rewrites; Recipe records own applicability and the ordered invocation plan; each experience entry owns one reusable conclusion. A valid target IR may require new backend work. Do not report it as realized until the modified backend is re-extracted, source-mapped to realized IR, and validated.

For delegated realization, the Task owns semantic authorization, the Plan owns implementation partitioning, Patterns own deterministic lowering rules, Capsules own bounded device artifacts and ABI, Results own realization status and references, Sessions own frozen tuning scope, and Attempts own one evidence-linked tuning disposition. Measurements remain in Experiments and whole-backend source identity remains in Versions.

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

Use the conventional directories in `references/08-workspace-layout.md`, creating only what the project uses. Prefer a new IR, observation, Primitive/Recipe version, implementation version, experiment, decision, experience, or capture ID over overwriting a record. Start each reusable conclusion from `assets/experience-entry.template.yaml` and `assets/experience-conclusion.template.md`; cite canonical IDs instead of copying their facts. For a meaningful experiment, retain enough of the following to reproduce its conclusion:

- source/patch/build identity;
- exact command and workload;
- raw correctness and performance output;
- NSys/NCU reports when they informed the decision;
- concise causal interpretation and next idea;
- hashes or immutable locations for important artifacts.

Keep project state outside the Skill's static `references/` library. Promote a project lesson into that library only after its context and evidence are clear.
