# Ariadne

Ariadne is a lightweight, evidence-driven Codex Skill for end-to-end GPU inference optimization. It is designed for SGLang and similar serving stacks, from framework integration and GPU-side control localization to fused-kernel MFU/SOL tuning.

## What Ariadne provides

- A user-configured baseline contract covering the model, weight path, deployment command, topology, workload, and artifact locations.
- Templates for user-defined correctness and performance validation. Ariadne does not impose run counts, thresholds, profiler scope, or promotion rules.
- Lightweight project records with separate owners for contracts, candidate intent, implementation identity, observations, decisions, search topology, and reusable experience.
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
7. Write reusable conclusions against the corresponding version by citing record IDs rather than copying canonical facts.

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
├── results/
│   └── <derived human-facing views>/
└── experience/
    └── <version-id>/experience.md
```

`candidates/` contains candidate intent and local evidence, not a copy of the implementation. Version manifests own source/build identity, experiment records own measurements, decision records own project outcomes, and experience documents own reusable interpretation. See `references/09-record-ownership.md` for the ownership rules.

## Repository contents

- `SKILL.md`: core workflow and instructions for the agent.
- `assets/`: baseline, candidate, version, experiment, decision, search, and experience templates.
- `scripts/`: deterministic workspace initialization, search-record validation, and ownership/reference validation.
- `tests/`: parser semantic regressions and linked-record ownership checks.
- `references/`: framework readiness, validation, search, profiling, optimization patterns, negative results, and the static evidence catalog.

## License

This project is released under the [MIT License](LICENSE).
