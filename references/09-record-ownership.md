# Project record ownership

Use this reference when creating or updating project records. It assigns one
canonical owner to each kind of fact so agents do not have to synchronize the
same commit, measurement, artifact path, or decision across several files.

## One owner per fact

| Record | Owns | Must not own |
|---|---|---|
| `baseline/baseline-config.yaml` | deployment, workload, correctness, performance, and profiling contracts | candidate hypotheses or measured results |
| `candidates/<candidate-id>/candidate.yaml` | hypothesis, expected observables, proposed change, scope, and risks | source commits, measurements, profiler artifacts, or promotion decisions |
| `versions/<version-id>/version-manifest.yaml` | source, patch, commit, build, launch, backend, workload identity, target/realized IR links, and realized obligation IDs | candidate rationale, measurements, source maps, or decisions |
| `experiments/<experiment-id>/experiment.yaml` | commands, compared versions, raw observations, statistics, correctness, and profiler evidence references | promotion decisions or reusable cross-project lessons |
| `decisions/<decision-id>/decision.yaml` | outcome, rationale, next actions, and the experiment IDs considered | copied metrics or profiler paths |
| `search/search-graph.yaml` | candidate topology, implementation order when useful, and workflow state | hypotheses, measurements, evidence, or decision rationale |
| `ir/<ir-id>/graph.c3.mlir` | observed, target, or realized execution operations and dependencies | measurements, decisions, or source identity |
| `ir/<ir-id>/manifest.yaml` | IR identity, provenance, state, graph path, checked source maps, and unresolved obligations | graph contents or experiment evidence |
| `observations/<observation-id>/observation.yaml` | profiler/source correlation to IR anchors and diagnostic signatures | raw captures, measured values, or decisions |
| `primitives/<primitive-id>/<version>/primitive.yaml` | deterministic match/rewrite contract, invariants, proof obligations, and implementation status | search policy, backend revision, or speedup |
| `recipes/<recipe-id>/<version>/recipe.yaml` | applicability, complete rationale, ordered Primitive calls, missing steps, and backend obligations | measurements, implementation identity, or outcome |
| `backend/targets/<target-profile-id>/target-profile.yaml` | detected hardware, driver/toolkit/compiler target, and target constraints | workload measurements or lowering choices |
| `backend/frameworks/<framework-contract-id>/framework-contract.yaml` | pinned framework revision, adapter ABI/boundaries, lifecycle, mode matrix, and ownership split | backend implementation or performance |
| `backend/patterns/<pattern-id>/<version>/pattern.yaml` | deterministic lowering match/reject rules, emitted ABI/effects, proof obligations, and tests | workload speedup or search policy |
| `backend/capsules/<capsule-id>/<version>/capsule.yaml` | bounded device implementation ABI, support envelope, launch rules, and source/compiled artifact identity | whole-backend identity or endpoint decision |
| `backend/tasks/<task-id>/task.yaml` | Main-Agent target-IR authorization, semantic boundary, delegation limits, and required validation | implementation choices or measurements |
| `backend/plans/<plan-id>/plan.yaml` | per-operation backend partition/provider choices, resource lifecycle, and physical runtime plan | target semantics or measurements |
| `backend/results/<result-id>/result.yaml` | lowering status and references to Version, realized IR, Capsules, Experiments, and review | copied evidence or endpoint promotion |
| `backend/tuning/<session-id>/session.yaml` | frozen semantic/target/framework contract, implementation search dimensions, validation and stop policy | attempt measurements or outcomes |
| `backend/tuning/<session-id>/attempts/<attempt-id>/attempt.yaml` | one implementation hypothesis/configuration, evidence references, bounded disposition, and next route | raw samples or profiler captures |
| `experience/<experience-id>/experience.yaml` | retrieval index for one reusable conclusion and canonical record references | copied metrics, artifacts, or implementation identity |
| `experience/<experience-id>/conclusion.md` | full explanation of that one conclusion | canonical measurements, paths, or decisions |

A repeated number in prose is a quotation for readability. The experiment
record remains authoritative. When the number changes, update the experiment
and regenerate or revise the prose; do not create a second machine-readable
owner.

## Candidate records

Create `candidate.yaml` from `assets/candidate.template.yaml`. It describes an
idea before or after implementation, but it does not identify the exact source
tree used for a measurement and does not store results.

Use its open `change`, `search`, and `extensions` fields for project-specific
runtime work without adding implementation or measurement facts.

## Version manifests

Create a version manifest only when an implementation needs a stable identity.
The manifest records the source, patch, build, launch, backend, and workload
identity that locate the tested implementation. Keep the implementation itself
in its normal source worktree.

## Experiment records

Create a new experiment record for an endpoint comparison, microbenchmark,
correctness run, build result, NSys capture, NCU capture, or other useful
observation. It references the relevant candidate and versions and owns the
commands, raw samples, statistics, observations, and evidence artifacts.

Several experiments may observe one candidate or version. Do not merge
incompatible workloads into one experiment merely to shorten the record.

## Decision records

Create a decision record only when the project makes a decision. It cites the
experiment IDs considered and owns the outcome, reason, and next actions. A
later decision should receive a new ID instead of rewriting which evidence an
earlier decision used.

## Search graph

The search graph indexes candidate records and owns candidate-to-candidate
topology. Keep candidate entries small: ID, record path, parent candidate IDs,
optional implementation order, and project-defined workflow state. Discover
versions, experiments, and decisions from their own records rather than
embedding their contents in the graph.

## Runtime IR and compiler records

Translate source and runtime behavior into observed IR before IR-driven Recipe
selection. Target IR may intentionally describe behavior unavailable in the
current backend. Primitive records own only deterministic IR actions; Recipe
records own the plan and backend obligations. Version manifests map a tested
implementation to target and realized IR IDs.
The realized IR manifest owns the checked source-map artifacts; the Version
manifest owns only the implementation identity, target/realized IR links, and
the set of Recipe obligations that implementation realizes.

Observation records cite experiment IDs and map canonical evidence to stable
IR anchors. They must not copy profiler capture paths or metrics from the
experiment.

## Experience

Each new experience entry owns one conclusion. Its YAML file is a retrieval
index; its Markdown file provides the complete explanation and cites IR,
observation, Recipe, Primitive, candidate, version, experiment, and decision
IDs as applicable. It may quote metrics for readability, but agents must follow
the experiment IDs to obtain canonical values.

## Agent read and write rules

Before updating a fact, resolve its owner:

1. Change the contract only in the baseline record.
2. Change an optimization hypothesis only in the candidate record.
3. Create a new version record for a materially different implementation.
4. Create a new experiment record for a new run or evidence capture.
5. Create a new decision record when evidence changes the project decision.
6. Update the search graph only when topology or workflow state changes.
7. Write experience after resolving the canonical records it cites.
8. Change execution structure only in a new IR record; do not copy it into a candidate or Recipe.
9. Change a Primitive or Recipe semantic contract by creating a new version.
10. Change evidence-to-IR diagnosis only in an observation record.

Do not repair disagreement by copying one file into all other files. Identify
the owner, correct it, and treat other occurrences as derived views.

## Backend lowering and tuning records

Backend records reference frontend/compiler records by stable ID without
copying their contents. A Lowering Task pins a target IR digest and slice; a
Plan may choose how to implement it but cannot redefine it. A Result links the
implementation Version and realized IR or returns a blocker/change request.

The baseline remains the user-approved measurement and deployment contract.
Target Profiles and Framework Contracts own detected compiler-target and pinned
adapter compatibility facts. Any shared identity fact is a cross-check, not a
second authority: reconcile disagreement before opening a Tuning Session and
include that check in its validation contract.

Target Profiles are detected records; do not infer an architecture code from a
marketing product name. Framework Contracts pin one exact integration surface
and fail-closed policy. Patterns contain reusable deterministic translation;
Capsules contain bounded generated or hand-written device implementations.

Tuning Sessions freeze semantics and enumerate permitted implementation-level
dimensions. Attempts cite Experiments for measurements and profiler evidence.
An Attempt disposition is the local control decision for that tuning session;
the project-level accept/reject decision remains in `decisions/`.

## Derived views

Human-facing candidate reports, experiment summaries, dashboards, and handoff
documents are derived from the canonical records. They may be generated or
rewritten for a particular audience, but they must cite the source IDs and must
not become inputs to later machine decisions when the structured records exist.

This rule lets agents produce concise Markdown without relying on probabilistic
multi-file synchronization.
