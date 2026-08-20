# Ariadne

Ariadne is a lightweight, evidence-driven Codex Skill for end-to-end GPU inference optimization. It is designed for SGLang and similar serving stacks, from framework integration and GPU-side control localization to fused-kernel MFU/SOL tuning.

## What Ariadne provides

- A user-configured baseline contract covering the model, weight path, deployment command, topology, workload, and artifact locations.
- Templates for user-defined correctness and performance validation. Ariadne does not impose run counts, thresholds, profiler scope, or promotion rules.
- Lightweight project records with separate owners for contracts, candidate intent, implementation identity, observations, decisions, search topology, and reusable experience.
- A C3 Runtime Execution Graph IR specification for multi-rank Host/GPU execution, typed readiness, ownership, hierarchy, and backend-independent target graphs.
- Self-evolving compiler records: strict Primitive Passes, Agentic Recipes with embedded Pass pipelines, IR observations, backend realization obligations, and one-conclusion experience entries.
- A loosely coupled backend protocol: detected Target Profiles, versioned Framework Contracts, Main-Agent Lowering Tasks, child-Agent Plans/Results, deterministic Patterns, bounded Kernel Capsules, and evidence-linked tuning Sessions/Attempts.
- Two reusable search lenses:
  - operator-boundary expansion, GPU-side control localization, and communication restructuring;
  - MFU/SOL analysis and internal tuning of the resulting fused operators.
- A static experience library assembled from prior DeepSeek V4 and GLM-5.2 optimization work, including accepted and rejected directions with NSys/NCU-oriented evidence.

Ariadne deliberately does not require a fixed number of candidates, candidate priorities, a fixed stage order, or a universal validation protocol. Those choices belong to the project and the user.

## Install

Place this repository in the Codex skills directory as a folder named `ariadne`. For example:

```bash
git clone https://github.com/YusanXY/Ariadne.git "${CODEX_HOME:-$HOME/.codex}/skills/ariadne"
```

Invoke the Skill as `$ariadne`.

## Start a project record

Use Python 3.10 or newer:

```bash
python scripts/init_optimization_workspace.py <optimization-root> \
  --project-id <project-id> \
  --created-at <UTC-timestamp>
```

Then:

1. Complete `baseline/baseline-config.yaml` with the user. Remove or mark inapplicable placeholders instead of inventing values.
2. Define the project's correctness oracle, timing boundary, repetitions, statistics, and acceptance rules.
3. Use `search/search-graph.yaml` only for candidate topology and workflow state.
4. Create candidate, version, experiment, and decision records from the corresponding assets; each fact has one canonical owner.
5. Keep implementation code in its real source worktree and identify it in a version manifest.
6. Store profiler captures beneath the candidate that produced them and reference them from experiment records.
7. Write one reusable conclusion per experience entry by citing record IDs rather than copying canonical facts.

For IR-driven compiler development, translate the relevant path into C3-REIR,
create evidence-backed IR observations, retrieve or create a Recipe, and resolve
its Primitive pipeline. A missing Primitive is an explicit development task.
Target IR can guide new backend implementation, but remains distinct from
realized and validated IR.

For delegated backend work, the Main Agent freezes a Lowering Task and a child
Lowering Agent creates a Plan, implementation, and Result. Tune only through a
Session that freezes target semantics. Backend records reference frontend IR,
Recipe, Version, and Experiment IDs without adding framework details to those
schemas.

Validate the lightweight search record with:

```bash
python scripts/validate_search_graph.py \
  <optimization-root>/search/search-graph.yaml \
  --workspace-root <optimization-root> \
  --check-paths-exist
```

Validate record ownership and cross-record references with:

```bash
python scripts/validate_workspace.py <optimization-root>
```

The default check accepts draft placeholders so records can evolve
incrementally. Before claiming that an observation, target/realized IR,
Primitive, Recipe, or experience entry is complete, run:

```bash
python scripts/validate_workspace.py <optimization-root> --strict
```

Strict validation proves record completeness and linkage, not backend runtime
correctness or performance.

Validate backend lowering and tuning records independently:

```bash
python scripts/validate_backend_workspace.py <optimization-root>
python scripts/validate_backend_workspace.py <optimization-root> --strict
```

Create one IR/compiler record without overwriting existing work:

```bash
python scripts/scaffold_compiler_record.py <optimization-root> ir <ir-id>
python scripts/scaffold_compiler_record.py <optimization-root> observation <observation-id>
python scripts/scaffold_compiler_record.py <optimization-root> primitive <primitive-id> --version 0.1.0
python scripts/scaffold_compiler_record.py <optimization-root> recipe <recipe-id> --version 0.1.0
python scripts/scaffold_compiler_record.py <optimization-root> experience <experience-id>
```

Create backend records without overwriting previous attempts:

```bash
python scripts/scaffold_backend_record.py <optimization-root> target <target-profile-id>
python scripts/scaffold_backend_record.py <optimization-root> framework <framework-contract-id>
python scripts/scaffold_backend_record.py <optimization-root> pattern <pattern-id> --version 0.1.0
python scripts/scaffold_backend_record.py <optimization-root> capsule <capsule-id> --version 0.1.0
python scripts/scaffold_backend_record.py <optimization-root> task <task-id>
python scripts/scaffold_backend_record.py <optimization-root> plan <plan-id>
python scripts/scaffold_backend_record.py <optimization-root> result <result-id>
python scripts/scaffold_backend_record.py <optimization-root> tuning-session <session-id>
python scripts/scaffold_backend_record.py <optimization-root> tuning-attempt <attempt-id> --session-id <session-id>
```

## Project record layout

```text
<optimization-root>/
├── baseline/
│   └── baseline-config.yaml
├── search/
│   └── search-graph.yaml
├── candidates/
│   └── <candidate-id>/
│       ├── candidate.yaml
│       ├── commands/
│       ├── logs/
│       └── profiles/
│           ├── nsys/<capture-id>/
│           └── ncu/<capture-id>/
├── versions/
│   └── <version-id>/version-manifest.yaml
├── experiments/
│   └── <experiment-id>/experiment.yaml
├── decisions/
│   └── <decision-id>/decision.yaml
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
├── results/
│   └── <derived human-facing views>/
└── experience/
    └── <experience-id>/
        ├── experience.yaml
        └── conclusion.md
```

`candidates/` contains candidate intent and local evidence, not a copy of the implementation. Runtime IR owns execution structure, observations own evidence correlation, Primitive records own deterministic actions, Recipe records own decision and composition, version manifests own source/build identity, experiment records own measurements, decision records own project outcomes, and each experience entry owns one reusable conclusion. See `references/09-record-ownership.md` for the ownership rules.

## Repository contents

- `SKILL.md`: core workflow and instructions for the agent.
- `assets/`: baseline, candidate, version, experiment, decision, search, and experience templates.
- `scripts/`: deterministic workspace and compiler-record scaffolding, search-record validation, and ownership/reference validation.
- `scripts/validate_backend_workspace.py` and `scripts/scaffold_backend_record.py`: independent backend handoff/tuning validation and scaffolding.
- `tests/`: parser semantic regressions and linked-record ownership checks.
- `references/`: framework readiness, validation, search, profiling, optimization patterns, negative results, and the static evidence catalog.

## License

This project is released under the [MIT License](LICENSE).
