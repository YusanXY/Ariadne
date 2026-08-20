# GLM-5.2 Agentic Optimization

This is the GLM-5.2 project profile of Ariadne, specialized for the migrated
8xB300 SGLang 0.5.12 Req128/local-M16 decode workload. It retains Ariadne's
evidence-driven C3 IR, Recipe/Primitive, backend lowering, and tuning protocols.

## What Ariadne provides

- A user-configured baseline contract covering the model, weight path, deployment command, topology, workload, and artifact locations.
- Templates for user-defined correctness and performance validation. Ariadne does not impose run counts, thresholds, profiler scope, or promotion rules.
- Lightweight project records with separate owners for contracts, candidate intent, implementation identity, observations, decisions, search topology, and reusable experience.
- A C3 Runtime Execution Graph IR specification for multi-rank Host/GPU execution, typed readiness, ownership, hierarchy, and backend-independent target graphs.
- A self-evolving compiler workflow: evidence-backed IR observations, strict Primitive Passes, Agentic Recipes, backend realization, bounded tuning, and reusable conclusions.
- A loosely coupled backend protocol: detected Target Profiles, versioned Framework Contracts, Main-Agent Lowering Tasks, child-Agent Plans/Results, deterministic Patterns, bounded Kernel Capsules, and evidence-linked tuning Sessions/Attempts.
- Two reusable search lenses:
  - operator-boundary expansion, GPU-side control localization, and communication restructuring;
  - MFU/SOL analysis and internal tuning of the resulting fused operators.
- A seed experience library assembled from prior DeepSeek V4 and GLM-5.2 optimization work, which project evidence can extend with bounded positive and negative conclusions.

Ariadne deliberately does not require a fixed number of candidates, candidate priorities, a fixed stage order, or a universal validation protocol. Those choices belong to the project and the user.

## Self-evolution mechanism

Ariadne treats self-evolution as versioned capability growth, not as an Agent
remembering an unstructured chat. Each optimization round leaves enough typed
artifacts for another Agent to reproduce the state, retrieve applicable
knowledge, and continue from verified evidence.

```text
baseline + source + NSys/NCU
              |
     observed C3 IR + IR Observation
              |
      Agentic Recipe decision
              |
      ordered Primitive Passes  -- missing Pass --> implement/test/review/version
              |
           target IR
              |
   Main Agent freezes Lowering Task
              |
   Lowering Agent creates Plan  -- missing provider --> Pattern/Capsule work
              |
      realized IR + Version + Result
              |
   frozen Tuning Session -> Attempts -> Experiments
              |
       Decision + one-conclusion Experience
              |
       retrieval in a later optimization round
```

The workflow contains three separate feedback loops:

| Loop | May change | Produces | Must escalate when |
|---|---|---|---|
| Semantic | fusion, dependencies, readiness, ownership, progress behavior | new Recipe/Primitive versions and target IR | the IR cannot express the required behavior or a Primitive is missing |
| Lowering | partition, provider, adapter ABI, resources, physical runtime schedule | Plan, Pattern/Capsule, realized IR, Version, Result | realization requires a target-visible semantic change |
| Tuning | only dimensions declared by a frozen Session | immutable Attempts and evidence-linked implementation variants | a proposed change escapes the Session or changes target semantics |

The Main Agent owns observed and target IR, Recipe choice, semantic changes,
Lowering Task authorization, escalation decisions, and final acceptance. A
stateful Lowering Agent may generate code and tune implementations only inside
that Task. A separate Agent reviews new Primitive contracts and risky backend
realizations so author-generated tests are not the sole trust boundary.

New capabilities are specialized first. A missing semantic action becomes a
versioned Primitive and updates its Recipe; a missing backend implementation
becomes a bounded Kernel Capsule. Promote a specialized Recipe or Capsule into
a reusable Recipe or deterministic Lowering Pattern only after its applicability,
reject conditions, proof obligations, and evidence are clear. Failed, neutral,
and inconclusive attempts remain useful when they can prevent repeated work.

Canonical ownership keeps this loop reproducible: Experiments own measurements,
Versions own implementation identity, Decisions own project outcomes, and each
Experience entry owns one reusable conclusion with references to the underlying
records. Search graph nodes track topology and workflow state; they do not copy
these facts. See [agentic compiler components](references/11-agentic-compiler-components.md),
[self-evolution protocol](references/12-self-evolution-protocol.md),
[backend lowering protocol](references/13-backend-lowering-protocol.md), and
[backend tuning loop](references/14-backend-tuning-loop.md) for the detailed
contracts.

## Install

Check out the `glm52_agentic` branch in the Codex skills directory as a folder
named `glm52-agentic`. For example:

```bash
git clone --branch glm52_agentic https://github.com/YusanXY/Ariadne.git "${CODEX_HOME:-$HOME/.codex}/skills/glm52-agentic"
```

Invoke the Skill as `$glm52-agentic`.

The migrated configuration seed is in [`examples/glm52/`](examples/glm52/).
Copy it to a project workspace and revalidate every machine-local path,
revision, build, topology, and workload fact before measuring.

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
4. Translate the relevant observed path into C3-REIR and attach source, NSys, or NCU evidence through IR Observation records.
5. Retrieve or create a Recipe, execute its available Primitive Passes, and implement a missing Primitive only when the target transformation requires it.
6. Freeze a Lowering Task for verified target IR; let the Lowering Agent return a Plan and Result or an explicit blocker/change request.
7. Tune only inside a Session that freezes semantics, target/framework identity, baseline, workload fingerprint, and allowed implementation dimensions.
8. Keep implementation code in its real source worktree, measurements in Experiments, and project outcomes in Decisions.
9. Close the round with one bounded Experience conclusion that cites canonical record IDs instead of copying their facts.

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
- `assets/`: baseline, evidence, compiler, backend lowering, and tuning record templates.
- `scripts/`: deterministic workspace/compiler/backend scaffolding and independent frontend/backend validation.
- `scripts/validate_backend_workspace.py` and `scripts/scaffold_backend_record.py`: independent backend handoff/tuning validation and scaffolding.
- `tests/`: parser semantic regressions, ownership checks, and adversarial backend-protocol coverage.
- `references/`: framework, IR/compiler, self-evolution, backend lowering/tuning, profiling, optimization, and evidence guidance.

## License

This project is released under the [MIT License](LICENSE).
