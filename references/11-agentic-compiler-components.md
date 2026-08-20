# Agentic compiler components

Use this reference when creating or changing Primitive Passes, Recipes, IR
observations, or reusable experience entries.

## Component boundaries

| Component | Owns | Does not own |
|---|---|---|
| Runtime IR | observed or intended execution structure | measurements, decisions, source identity |
| IR observation | profiler/source-to-IR correlation and diagnostic signatures | raw captures or canonical metrics |
| Primitive Pass | one deterministic IR action and its proof contract | search policy or historical speedup |
| Agentic Recipe | applicability, complete rationale, ordered Pass pipeline, missing capabilities, and backend obligations | experiment results or promotion decision |
| Experience entry | one reusable conclusion, applicability, cautions, and canonical record references | raw measurements, profiler paths, or implementation identity |
| Lowering Task | frozen target-IR slice, semantic boundary, delegated freedom, and forbidden changes | backend choices or measurements |
| Lowering Plan | backend partition, provider, ABI, resources, and schedule for one Task | target semantics or measured outcomes |
| Lowering Pattern | deterministic target-to-backend rule and proof contract | search policy or historical speedup |
| Kernel Capsule | one bounded device implementation, support envelope, ABI, launch, and artifact identity | whole-backend identity or endpoint decision |
| Lowering Result | realization status and canonical references | raw evidence or performance promotion |
| Tuning Session/Attempt | frozen implementation search scope / one evidence-linked iteration | target-IR mutation / raw measurements |
| Search graph | current candidate topology and workflow state | any of the facts above |

## Primitive Pass contract

A Primitive Pass is strict only when its registry record identifies:

- stable `primitive_id` and semantic `primitive_version`;
- input/output IR dialect versions;
- deterministic match, parameters, preconditions, and rewrite effects;
- preserved invariants and invalidated analyses;
- proof obligations and fail-closed behavior;
- implementation status and entrypoint;
- positive, negative, idempotence/composition, and verifier tests as relevant.

Primitive implementation status is independent of backend support:

- `contract_only`: semantics exist but no executable IR rewrite exists;
- `executable`: deterministic IR rewrite and its tests exist;
- `deprecated`: retained for provenance but unavailable for new plans.

Lifecycle maturity (`experimental`, `reviewed`, or `stable`) is separate from
implementation status. An experimental Primitive may be executable; a stable
contract may still be unavailable in a particular tool installation.

An executable Primitive may emit target IR that has no backend realization.
Backend work belongs to the Recipe's obligations and the resulting version.

Primitive `parameters` are structured declarations with `name`, `required`,
`description`, and a `default` for optional parameters. Recipe step
`parameters` are the invocation mapping. Validation rejects missing required
names and names absent from the exact referenced Primitive version.

Do not include workload speedups in a Primitive record. If a Pass changes
floating-point order, progress behavior, or externally visible allocation, its
proof obligations must state the required runtime validation.

## Agentic Recipe contract

A Recipe is both a decision object and a Pass invocation plan. Do not create a
separate PassPlan. A Recipe requires:

- a distinctive name and version;
- `scope` (`specialized` or `general`), without forcing promotion;
- concise retrieval summary plus a complete narrative description;
- structured `applicable_when`, `not_applicable_when`, and diagnostic signals;
- ordered Primitive calls with purpose, parameters, and expected IR effects;
- explicit `missing` steps when the required Primitive does not exist;
- backend obligations needed to realize the target IR;
- proof, correctness, runtime, and performance obligations;
- alternatives, failure interpretation, and rollback guidance.

Use `references/examples/gpu-local-dispatch-overlap.recipe.yaml` as an
authoring example for complete descriptions, retrieval fields, missing
Primitive contracts, backend obligations, and layered validation. It is an
illustrative proposed Recipe, not evidence that the optimization works.

`applicable_when` is a retrieval filter, not a proof of applicability. The
Agent must inspect the current IR slice and canonical observation records.

Recipe pipeline steps use one of these states:

- `available`: references an executable Primitive of the exact version;
- `missing`: specifies the required new Primitive contract before it exists;
- `deprecated`: retained only to explain an old Recipe version.

A Recipe may remain model- or backend-specialized indefinitely. The Agent may
create a new general Recipe version when the applicability conditions and
semantics are genuinely independent of private model details. Promotion is a
judgment recorded as a new Recipe/version, not an automatic result of one win.

## IR observation contract

Translate a baseline or candidate into IR before Recipe retrieval. Map useful
NSys/NCU or source facts into compact observation records:

```text
canonical experiment evidence
  -> IR operation/edge anchors
  -> structured diagnostic signatures
  -> bounded interpretation and uncertainty
```

Examples of signatures include:

- `host_wait_on_critical_path`;
- `host_launch_gap`;
- `bulk_ready_blocks_consumer`;
- `materialization_between_producer_consumer`;
- `rank_skew_exposes_tail`;
- `resource_overlap_infeasible`;
- `low_mfu_compute_bound`;
- `low_sol_memory_bound`;
- `persistent_wait_progress_risk`.

Observation records cite experiment IDs. The experiment remains the owner of
commands, captures, raw samples, statistics, and measured values.

## Experience library contract

One experience entry owns one conclusion. Use a structured YAML index for
retrieval and a Markdown narrative for complete explanation.

The YAML entry contains:

- distinctive title and one-sentence conclusion;
- specialized/general scope and maturity;
- applicability and invalidation conditions;
- Recipe and Primitive references;
- IR, candidate, version, experiment, and decision IDs;
- narrative path.

The narrative explains:

1. diagnosis and relevant IR structure;
2. selected Recipe and rejected alternatives;
3. missing Primitive or backend capability that was developed;
4. implementation and target-to-realized IR comparison;
5. correctness, runtime, and performance evidence boundaries;
6. causal interpretation and competing explanations;
7. failure modes and transfer guidance;
8. unresolved questions.

Evidence is referenced, not copied. Quotations of measurements in prose are
allowed for readability, but the experiment record remains canonical.

## Registry evolution

Do not silently change the semantics of an existing Primitive or Recipe
version. Create a new semantic version and use `supersedes` when match rules,
rewrite effects, invariants, Pass order, or applicability changes materially.

Project-local and general entries share the same schema. Generalization does
not require deleting the specialized entry; both may be useful retrieval
targets.

## Draft and completion validation

Run `validate_workspace.py` in default mode while records are being assembled;
it accepts `CHANGE_ME` placeholders but still enforces structure, canonical
paths, ownership, and resolvable concrete references. Run it with `--strict`
before treating a record set as complete. Strict mode rejects unresolved draft
placeholders and requires evidence-bearing observations and conclusions,
complete Primitive/Recipe contracts, ordered target-IR Pass provenance, and
closed realization links. It validates the record model, not arbitrary backend
equivalence, runtime safety, numerical correctness, or performance.

Backend lowering records use their own validator and schema. Read
`references/13-backend-lowering-protocol.md` and
`references/14-backend-tuning-loop.md`; do not add framework, hardware, kernel,
or tuning fields to Primitive or Recipe records merely to avoid a Backend Task.
