# Agentic compiler self-evolution protocol

Use this protocol when optimizing a model while allowing Ariadne's IR,
Primitive, Recipe, and backend capabilities to grow. It is a development
protocol, not a fixed optimization order or performance promotion policy.

## 1. Reconstruct before proposing

1. Freeze the user-approved baseline and version identity.
2. Translate the relevant source/runtime path into an `observed` C3-REIR.
3. Preserve unknown facts explicitly; do not infer fine-grained readiness from
   fine-grained internal transfers.
4. Collect only the NSys/NCU/source evidence needed to distinguish plausible
   causes.
5. Create compact IR observations that cite the canonical experiments and map
   evidence to stable IR operation IDs.

Do not begin with a preferred Recipe and search for confirming evidence.

## 2. Retrieve, then propose

Search Recipe records by diagnostic signatures, `applicable_when`, scope, and
IR operation families. Read the complete description and relevant positive and
negative experience entries before reuse.

If no Recipe fits, create a project-local Recipe. Give it a distinctive name,
complete explanation, structured applicability, ordered pipeline, expected IR
effects, validation obligations, and rollback guidance. A Recipe can be
specialized permanently or later generalized by a new version.

## 3. Resolve the Recipe pipeline

For every pipeline step:

1. resolve the exact Primitive ID and version;
2. mark it `available` only when the registry says `executable`;
3. mark it `missing` when the semantic action is not implemented;
4. state the target IR effect even when the backend cannot realize it;
5. list backend obligations introduced by the target IR.

A missing action may reveal an IR semantic gap, analysis gap, verifier gap, or
Primitive implementation gap. Extend the appropriate component; do not hide an
IR deficiency behind an opaque Pass parameter.

## 4. Develop a missing Primitive

Before implementation, write its contract and counterexamples. Then:

1. add or revise IR semantics if the target effect cannot be represented;
2. implement a deterministic IR rewrite;
3. implement verifier rules or proof-obligation generation;
4. add positive, negative, fail-closed, and composition tests appropriate to
   the action;
5. run an independent review by a non-author Agent when subagents are
   available; otherwise keep the Primitive experimental until human review;
6. record review findings and resolve or explicitly retain them;
7. mark the Primitive `executable` only after the IR rewrite tests pass.

Independent review lowers correlated author/test errors but does not replace
runtime or human validation.

## 5. Realize the target IR in the backend

Run the Recipe pipeline to produce `target` IR even if lowering is missing.
Use its operation effects, tokens, placement, and ownership rules as the
contract for changes to SGLang, DeepEP, TileLang, CUDA, or another backend.

Keep backend obligations as static requirements in the Recipe. Track project
progress in candidate/search state, the implementation that realizes them in a
version manifest, and validation in experiments. After implementation:

1. create a new version manifest for source/build identity;
2. re-extract `realized` IR and produce a checked source map from its stable
   operation IDs to the implementation;
3. compare target and realized observable dependencies, buffer effects,
   placement, and readiness scopes;
4. reject silent fallback or an implementation that realizes different
   semantics.

Backend inability does not invalidate target IR, but it prevents the candidate
from being called realized or complete.

When a Lowering Agent performs this work, the Main Agent first creates a frozen
Task as defined in `references/13-backend-lowering-protocol.md`. The child
creates a Plan and returns a Result; it must escalate an IR change instead of
editing target semantics. Use a versioned Target Profile and Framework Contract
to keep hardware/framework details outside C3 IR and the Recipe.

Tune alternative implementations only through the Session/Attempt loop in
`references/14-backend-tuning-loop.md`. A Session freezes the Task digest and
declares allowed dimensions. Tuning may create new Plans, Capsules, Versions,
and Experiments, but a semantic change returns to steps 1-3 and creates new
frontend records.

## 6. Validate in separate layers

Keep these outcomes independent:

- IR transform: Pass matched, rewrote, and verified the target graph;
- backend realization: source and realized IR match the target contract;
- semantic correctness: user-approved oracle and numerical contract pass;
- runtime safety: memory, race, progress, supported-mode, and Graph behavior
  pass as applicable;
- endpoint performance: user-approved workload and statistic support the
  performance claim.

Performance failure does not make a Primitive semantically invalid. IR success
does not imply any of the later outcomes.

For a new Primitive or risky backend realization, assign an independent
subagent to review the contract, counterexamples, IR diff, tests, and relevant
code without giving it the author's desired conclusion. Human review remains a
valid additional gate.

## 7. Record one conclusion

Create an experience entry after the canonical candidate, version, experiment,
and decision records are resolved. State one bounded conclusion, cite the IDs,
and provide the complete narrative required by the experience schema.

Run `validate_workspace.py --strict` before treating the compiler records or
experience entry as complete. This closes structural provenance gaps but does
not replace the independent review or runtime experiments above.

Run `validate_backend_workspace.py --strict` before accepting a Lowering Result
or closing its Tuning Session. The two validators are intentionally separate.

Retain accepted, rejected, neutral, invalid-runtime, and inconclusive lessons
when they can change future decisions. Do not promote raw profiler observations
or an unexplained speedup as reusable experience.

## 8. Evolve or generalize

The Agent may revise a specialized Recipe, add another Primitive, or create a
general Recipe version when the accumulated semantics and evidence justify it.
Generalization should remove accidental model constants from applicability and
parameters while preserving explicit proof and backend obligations.

Do not overwrite old semantic versions. Preserve the chain from observation to
Recipe, Primitive versions, target/realized IR, experiments, decision, and
conclusion so failures remain traceable.

## Completion vocabulary

Use precise status language:

- `proposed`: Recipe exists;
- `ir_blocked`: one or more Primitive steps are missing;
- `ir_transformed`: target IR exists and verifies;
- `backend_in_progress`: target IR is not yet realized;
- `backend_realized`: implementation maps to the target IR;
- `validated`: required correctness/runtime checks passed;
- `measured`: the approved performance experiment completed;
- project-defined accepted/rejected/inconclusive outcome: owned by a decision
  record.
