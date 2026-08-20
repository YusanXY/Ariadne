# Lightweight optimization workspace

Keep mutable project records outside the Skill. Create only the records and
artifact directories that the project uses.

```text
<optimization-root>/
├── baseline/
│   ├── baseline-config.yaml
│   └── logs/
├── search/
│   ├── search-graph.yaml
│   └── snapshots/
├── candidates/<candidate-id>/
│   ├── candidate.yaml
│   ├── commands/
│   ├── logs/
│   └── profiles/
│       ├── nsys/<capture-id>/
│       └── ncu/<capture-id>/
├── versions/<version-id>/version-manifest.yaml
├── experiments/<experiment-id>/experiment.yaml
├── decisions/<decision-id>/decision.yaml
├── ir/<ir-id>/
│   ├── graph.c3.mlir
│   └── manifest.yaml
├── observations/<observation-id>/observation.yaml
├── primitives/<primitive-id>/<version>/primitive.yaml
├── recipes/<recipe-id>/<version>/recipe.yaml
├── backend/
│   ├── targets/<target-profile-id>/target-profile.yaml
│   ├── frameworks/<framework-contract-id>/framework-contract.yaml
│   ├── patterns/<pattern-id>/<version>/pattern.yaml
│   ├── capsules/<capsule-id>/<version>/capsule.yaml
│   ├── tasks/<task-id>/task.yaml
│   ├── plans/<plan-id>/plan.yaml
│   ├── results/<result-id>/result.yaml
│   └── tuning/<session-id>/
│       ├── session.yaml
│       └── attempts/<attempt-id>/attempt.yaml
├── results/                         # optional derived views
└── experience/<experience-id>/
    ├── experience.yaml
    └── conclusion.md
```

Run `scripts/init_optimization_workspace.py` when this skeleton is useful. The
destination must not already exist. Do not store live project paths or
credentials in the Skill's static `assets/` or `references/`.

## Record ownership

Use `09-record-ownership.md` as the authoritative ownership guide. In short:

- baseline config owns deployment and validation contracts;
- candidate YAML owns hypothesis and proposed change;
- version manifest owns implementation identity;
- experiment YAML owns observations and evidence references;
- decision YAML owns outcome and rationale;
- search graph owns candidate topology and workflow state;
- Runtime IR owns execution structure and its manifest owns IR provenance;
- IR observations own evidence-to-IR diagnostic correlation;
- Primitive records own deterministic IR rewrite contracts;
- Recipe records own applicability and their ordered Primitive pipeline;
- backend Target/Framework contracts own detected target and integration facts;
- Lowering Tasks, Plans, and Results own authorization, implementation choices,
  and realization status respectively;
- Patterns and Capsules own deterministic lowering and bounded device artifacts;
- Tuning Sessions and Attempts own frozen search scope and one iteration each;
- each experience YAML/Markdown pair owns one reusable conclusion.

Keep implementation code in its normal source worktree. Candidate directories
hold intent and local evidence, not copied source trees. Use fresh version,
experiment, decision, and capture IDs instead of overwriting records that may
still matter.

Backend records are optional. Validate them independently with
`scripts/validate_backend_workspace.py`; this prevents a framework-specific
schema from becoming part of the C3 frontend contract.

## Artifact placement

Raw endpoint output may be stored beneath the corresponding experiment or in a
project artifact store and referenced from `experiment.yaml`. NSys and NCU
captures stay candidate-local so an optimization idea and its diagnostic
evidence remain adjacent:

```text
candidates/<candidate-id>/profiles/nsys/<capture-id>/
candidates/<candidate-id>/profiles/ncu/<capture-id>/
```

The experiment record owns the exact artifact references and hashes used for a
claim. Decision and experience records cite experiment IDs rather than copying
capture paths.

## Evidence proportional to the claim

| Claim | Canonical owner and useful fields |
|---|---|
| Idea only | candidate hypothesis and expected observables |
| Build/integration result | experiment plus version build identity and log reference |
| Correctness result | experiment command, input identity, metrics, and raw output references |
| End-to-end performance result | experiment workload fingerprint, raw samples, statistics, and timing method |
| Launch/overlap/communication cause | experiment with matched NSys capture references |
| Kernel MFU/SOL cause | experiment with matched NCU references and FLOP/byte assumptions |
| Project promotion or rejection | decision citing the experiments considered |
| Reusable lesson | one experience entry citing IR, Recipe/Primitive, version, experiment, and decision IDs as applicable |

Human-facing reports under `results/` are derived views. They may quote canonical
facts for readability but should name the source IDs and must not become the
input to later machine decisions when the structured records exist.

## Concurrent agents

Use separate source worktrees for conflicting code changes and separate record
IDs for independent experiments. Coordinate access to shared measurement GPUs.
An agent updating a derived report must not overwrite a canonical record owned
by another active experiment.
