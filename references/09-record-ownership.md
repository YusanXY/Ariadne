# Project record ownership

Use this reference when creating or updating project records. It assigns one
canonical owner to each kind of fact so agents do not have to synchronize the
same commit, measurement, artifact path, or decision across several files.

## One owner per fact

| Record | Owns | Must not own |
|---|---|---|
| `baseline/baseline-config.yaml` | deployment, workload, correctness, performance, and profiling contracts | candidate hypotheses or measured results |
| `candidates/<candidate-id>/candidate.yaml` | hypothesis, expected observables, proposed change, scope, and risks | source commits, measurements, profiler artifacts, or promotion decisions |
| `versions/<version-id>/version-manifest.yaml` | source, patch, commit, build, launch, backend, and workload identity | candidate rationale, measurements, or decisions |
| `experiments/<experiment-id>/experiment.yaml` | commands, compared versions, raw observations, statistics, correctness, and profiler evidence references | promotion decisions or reusable cross-project lessons |
| `decisions/<decision-id>/decision.yaml` | outcome, rationale, next actions, and the experiment IDs considered | copied metrics or profiler paths |
| `search/search-graph.yaml` | candidate topology, implementation order when useful, and workflow state | hypotheses, measurements, evidence, or decision rationale |
| `experience/<version-id>/experience.md` | reusable interpretation, applicability, and cautions | canonical implementation identity or measurement data |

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

## Experience

Experience remains narrative. It cites candidate, version, experiment, and
decision IDs and extracts a reusable lesson. It may quote metrics for
readability, but agents must follow the IDs to obtain canonical values.

## Agent read and write rules

Before updating a fact, resolve its owner:

1. Change the contract only in the baseline record.
2. Change an optimization hypothesis only in the candidate record.
3. Create a new version record for a materially different implementation.
4. Create a new experiment record for a new run or evidence capture.
5. Create a new decision record when evidence changes the project decision.
6. Update the search graph only when topology or workflow state changes.
7. Write experience after resolving the canonical records it cites.

Do not repair disagreement by copying one file into all other files. Identify
the owner, correct it, and treat other occurrences as derived views.

## Derived views

Human-facing candidate reports, experiment summaries, dashboards, and handoff
documents are derived from the canonical records. They may be generated or
rewritten for a particular audience, but they must cite the source IDs and must
not become inputs to later machine decisions when the structured records exist.

This rule lets agents produce concise Markdown without relying on probabilistic
multi-file synchronization.
