# Backend tuning loop

Use this loop after a Lowering Task freezes target semantics. It accelerates
implementation search without giving a child Agent authority to mutate C3 IR.

## Three nested loops

Keep semantic, lowering, and parameter iteration distinct:

```text
Observation -> Recipe/Primitive -> target IR       semantic loop
                                      |
                        Plan/Pattern/Capsule         lowering loop
                                      |
                launch/layout/tile/pipeline          tuning loop
                                      |
                 build -> validate -> measure
```

The semantic loop may change fusion boundaries, dependencies, readiness scope,
ownership, or progress behavior and therefore creates new target IR. The
lowering loop changes partition/provider/resource choices under fixed target
semantics and therefore creates a new Plan. The tuning loop changes only
dimensions declared in a frozen Session and creates immutable Attempt records.

Do not run all three as one mutation loop. It becomes impossible to tell
whether a result came from a semantic improvement, backend realization choice,
or kernel schedule.

## Create a Tuning Session

One Session pins:

- Task, initial Plan, target IR ID and digest;
- Target Profile and Framework Contract;
- baseline path and workload fingerprint shared with implementation Versions and
  Experiment contracts;
- implementation-level tunable parameters and their domains;
- fixed choices and forbidden changes;
- user-approved validation/measurement scope;
- acceptance and stopping conditions.

Examples of valid tuning dimensions include provider selection among equivalent
lowerings, tile shape, CTA/cluster shape, pipeline stages, shared-memory budget,
vector width, instruction variant, and launch specialization. Readiness scope,
Host waits, buffer ownership, numerical contract, or cross-rank progress are not
tuning dimensions unless the Main Agent creates a new target IR and Task.

Keep the search space bounded enough that an Agent can explain each attempt.
Do not require exhaustive enumeration, ranking scores, or a universal attempt
budget. A shape-keyed best-known table is sufficient before a learned cost
model is justified.

## One iteration

For each Attempt:

1. Inspect the latest relevant Attempt, Pattern/Capsule experience, and profiler
   evidence. Do not load the entire history into the prompt.
2. State one primary implementation hypothesis and the changed dimensions.
   Interacting dimensions may change together when the interaction is the
   hypothesis. `change.parameters` contains exactly those dimensions; extra
   keys are rejected as an undeclared search-space escape.
3. Produce a new Plan only if partition, provider, lifecycle, or runtime
   schedule changes. Otherwise reuse the Plan and create a new Capsule/version.
4. Compile for the exact Target Profile. Record source, compiled artifact,
   disassembly, toolchain, ABI, and launch identity in the appropriate Capsule
   and Version records.
5. Run the cheapest check capable of rejecting the current hypothesis: static
   contract and build checks before differential correctness, runtime/graph and
   multi-rank checks before endpoint measurement, and profiling only when it
   can distinguish a causal explanation.
6. Put commands, raw output, measurements, NSys, and NCU references in an
   Experiment. The Attempt cites Experiment IDs.
7. Assign a bounded disposition and next action. Never rewrite a previous
   Attempt to make the search look monotonic.

Attempt stage vocabulary is:

```text
proposed -> compiled -> differential_validated -> runtime_validated -> measured
```

Stages describe how far one implementation was checked; they do not imply a
performance win. Dispositions are `pending`, `advance`, `retain`, `dominated`,
`invalid`, `inconclusive`, or `stop`.

## Route failures instead of hiding them

| Observation | Route |
|---|---|
| C3 cannot express the required behavior | return to Main Agent for IR extension |
| Primitive cannot create the target | implement/revise Primitive and Recipe |
| Task omits an observable boundary fact | `contract_ambiguous` |
| Correct realization requires different semantics | `target_ir_change_requested` |
| No provider implements a partition | missing Pattern or Capsule |
| ABI or SGLang lifecycle mismatch | Framework Contract or Adapter |
| Compile/codegen failure | Capsule/Pattern implementation and negative case |
| Differential or runtime failure | Capsule, Pattern proof contract, or Plan |
| Correct but slower implementation | tuning disposition or Recipe/Plan reconsideration |
| Noisy or incomparable evidence | Experiment invalid/inconclusive; do not select |

The Lowering Agent may propose a target IR change but must not apply it. The
Main Agent decides whether the proposal changes semantics, merely exposes an
unspecified lowering choice, or should be rejected.

## Promotion and retrieval

After a correct Attempt, keep performance facts in Experiments and one bounded
reusable conclusion in Experience. Promote a Capsule to a deterministic Pattern
only after the support envelope, rejects, ABI, tests, and proof obligations are
clear. Certification means the lowering is valid within that envelope, not that
it is always selected.

Store performance selection separately as target/workload/shape-specific
experience or derived cost data. A later compiler may retrieve:

```text
IR slice signature + Target Profile + Framework Contract + shape envelope
  -> certified Pattern candidates
  -> applicable positive and negative Experience
  -> best-known implementation choice
```

This makes memory executable and reproducible rather than a collection of
free-form PTX advice.

## Stop and close the loop

Stop when a user-defined acceptance condition passes, all remaining candidates
are invalid or dominated, evidence cannot distinguish them, the expected value
of another attempt is low, or a semantic/backend blocker requires escalation.
Do not infer endpoint success from a microbenchmark.

Close the Session explicitly by setting its lifecycle status and closure reason.
When an implementation is selected, link a non-pending Attempt from the same
Session; a blocker may close the Session without selecting an Attempt.

A self-evolution round is closed only when another Agent, without relying on
the previous chat, can retrieve the Task, Plan, Pattern/Capsule, Version,
realized IR, Experiments, disposition, and Experience and reproduce the bounded
conclusion. The quantity of Patterns is not the completion criterion.

## Multi-Agent discipline

Use one stateful Lowering Agent for a bounded Task or Capsule tuning sequence so
implementation context is retained in artifacts and the agent session. The Main
Agent reviews every escalation and accepts realized semantics. Use a different
Agent for independent review; an author reviewing its own generated tests does
not satisfy the review obligation.

Separate Agents may tune independent Capsules or shapes in parallel only when
they use separate source worktrees, record IDs, and measurement slots. The Main
Agent owns composition across shared buffers, streams, ranks, and lifecycle.
