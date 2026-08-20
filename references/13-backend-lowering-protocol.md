# Backend lowering protocol

Use this protocol after a Recipe and Primitive pipeline has produced a frozen
target C3-REIR slice. It defines the contract between the Main Agent that owns
semantic/search decisions and a Lowering Agent that realizes those decisions.
It does not prescribe one kernel language or require SGLang-specific concepts
in C3 IR.

## Architectural boundary

```text
observed IR -> Recipe/Primitive -> target IR       frontend ownership
                                      |
                              Lowering Task
                                      |
                  Target/Framework contracts
                                      v
            Lowering Plan -> Pattern/Capsule -> Result
                                      |
                         realized IR + Version       backend realization
```

The Main Agent owns canonical observed and target IR, Recipe selection,
semantic optimization, the authorized lowering slice, and final acceptance.
The Lowering Agent owns implementation choices within the Task, code generation
or integration, bounded device tuning, and the candidate Result. Ownership does
not mean every byte must be authored by that Agent: source extraction and IR
drafting may be delegated, but the owner must validate and approve the record.

The Lowering Agent must never edit the Task's target IR in place. If a backend
constraint exposes an IR defect or a potentially better semantic schedule, it
returns `target_ir_change_requested` with evidence. The Main Agent decides
whether to create a new Recipe/Primitive/target IR version.

## Backend record ownership

| Record | Owns | Must not own |
|---|---|---|
| Target Profile | detected hardware, driver, toolkit, compiler target, and target constraints | workload measurements or a hard-coded meaning of a product name |
| Framework Contract | pinned framework revision, adapter boundary, lifecycle, mode matrix, and ownership split | backend implementation or performance |
| Lowering Pattern | deterministic match, emitted ABI/effects, rejection rules, and proof contract | workload speedups or search policy |
| Kernel Capsule | one bounded device implementation, support envelope, ABI, launch contract, and artifact identity | whole-backend identity or endpoint decision |
| Lowering Task | Main-Agent semantic authorization, frozen IR digest/slice, delegation limits, and required validation | implementation choices or measurements |
| Lowering Plan | partitioning and providers for one frozen Task | target semantics, measurements, or promotion decisions |
| Lowering Result | realization status and links to Version, realized IR, Capsules, Experiments, and review | copied measurements or endpoint promotion |
| Tuning Session | frozen semantics, implementation search space, validation and stop contracts | attempt measurements |
| Tuning Attempt | one implementation hypothesis, configuration, evidence links, disposition, and next route | raw samples or profiler captures |

Backend records live under `backend/` and reference frontend records by stable
IDs. The frontend validator does not need to understand backend schemas. The
backend validator reads only the small identity and realization fields needed
to close cross-domain references.

## Lowering Task Packet

Create a Task only after target IR verifies. Its `frontend_contract` pins:

- target IR ID and content digest;
- every operation assigned to the child and all external dependency values;
- the exact Recipe version and backend obligation IDs;
- externally visible inputs, outputs, tokens, buffer effects, placement, and
  progress requirements.

Its `backend_contract` chooses a detected Target Profile and a pinned Framework
Contract. `delegation.allowed_freedom` names implementation choices the child
may change. `delegation.forbidden_changes` names semantic or integration
changes that must fail closed. An empty allowed list is ambiguous; state
explicitly that no freedom is permitted when exact lowering is required.

Send this record, not an unbounded chat transcript, to the Lowering Agent.
Additional source context can be supplied, but it cannot override the Task.

## Lowering Plan

The Plan is a lightweight derived record, not another semantic IR. It assigns
each Task operation to one primary partition such as:

- framework adapter or Host launcher;
- communication runtime;
- existing library call;
- Kernel Capsule;
- CUDA Graph or resource-lifecycle implementation.

Every partition has an `available` provider or a `missing` capability. Known
Pattern matching is deterministic and fail closed. Unknown implementations
become Capsules first; they do not silently become general Patterns. Runtime
resource, stream/event, and graph-capture choices are recorded separately from
the semantic operation partition.

Plans may have parent Plans. A new Plan is required when partitioning, provider
choice, resource lifecycle, or target-visible runtime scheduling changes. A
pure launch-parameter variant may remain inside one Tuning Session.

## Pattern and Capsule lifecycle

A Lowering Pattern is strict in the same sense as a Primitive Pass: exact
version, deterministic match, explicit rejects, preserved semantics, emitted
ABI, proof obligations, executable entrypoint, and negative tests. Pattern
maturity is one of:

```text
draft -> compiled -> differential_validated -> runtime_validated
      -> certified_lowering
```

Semantic certification and performance selection are separate. A correct but
slow Pattern may be certified and excluded by later cost data. Do not corrupt a
semantic registry by treating speed as correctness.

A Kernel Capsule stores the IR-slice signature, shapes/dtypes/layouts/ranks,
memory and synchronization effects, flat parameter ABI, source and compiled
artifacts, vendor-appropriate disassembly when applicable, exact Target Profile,
launch rules, negative conditions, and canonical Experiment references. PTX alone is insufficient for
reproduction; retain the compiled artifact and disassembly with the toolchain
identity when they support a claim.

Promote a Capsule mechanism to a fixed Pattern only when its match/reject rules,
ABI, deterministic implementation path, and proof obligations are reusable.
Specialized Capsules and Patterns may remain specialized indefinitely.

## Framework adapter contract

Framework coupling ends at a versioned Framework Contract and thin Adapter.
The runtime plugin ABI has four required operations:

```text
supports(context, ir_slice) -> supported | explicit reason
create(static_resources, lowering_plan) -> handle
enqueue(handle, tensor_views, metadata, stream) -> outputs/tokens
destroy(handle)
```

The Adapter converts framework objects into flat pointers, shapes, strides,
POD metadata, streams, and opaque handles. Kernel Capsules must not depend on
`ForwardBatch`, Python framework classes, or unbounded framework globals.
Ownership of weights, communicators, workspaces, stream/event lifetimes, graph
capture, and replay-stable addresses must be explicit.

An external runtime or library symbol is available only when the pinned
Framework Contract declares it. A free-form symbol in a Plan is not proof that
the exact framework revision exports a compatible implementation.

For SGLang 0.5.12, pin both the version and exact revision in the Framework
Contract. The public source contains `MoeA2ABackend.CUSTOMIZED`, but its MoE
dispatcher factory does not implement that branch. It also exposes synchronous
`BaseDispatcher.dispatch/combine` while GLM MoE and overlap paths use split
`dispatch_a/b` and `combine_a/b` behavior. A minimal compatibility patch should
register or construct the Adapter in one factory location and specify the split
asynchronous protocol, CUDA Graph behavior, empty-rank behavior, and unsupported
modes. Do not distribute Ariadne selection logic across model files.

The first Adapter implementation should delegate to the existing native path.
Establish eager, graph-capture/replay, overlap, empty-rank, and multi-rank
equivalence before replacing one partition with an experimental implementation.

## Result and completion

A Result has exactly one status:

- `lowered`: Version and realized IR exist, source mapping and fail-closed
  checks pass, and the Version links target to realized IR;
- `lowering_blocked`: a required Pattern, Capsule, ABI, toolchain, or runtime
  capability is missing;
- `target_ir_change_requested`: realization would require an unauthorized
  observable semantic change;
- `contract_ambiguous`: the Task does not determine a safe implementation.

The Version manifest is the single owner of realized backend obligation IDs;
the Result checks that Version against the Task instead of copying the list.
`lowered` does not mean semantically validated or faster. Correctness, runtime,
and performance facts remain in Experiments; project promotion remains in a
Decision. A Result references those records without copying values.

For new Patterns, Capsules, or risky integration, an independent Agent reviews
the Task, semantic boundary, Plan, source diff, realized IR/source map, negative
tests, and unsupported modes without receiving the author's desired outcome.
The Main Agent resolves the findings and remains the acceptance authority. A
strict `lowered` Result retains a hashed review artifact; a claim that review
occurred without a reproducible artifact is insufficient.

Run:

```text
<python> scripts/validate_backend_workspace.py <optimization-root>
<python> scripts/validate_backend_workspace.py <optimization-root> --strict
```

Default mode supports drafts. Strict mode closes placeholders, frozen-contract
links, partition coverage, provider references, realization links, and tuning
state. It does not prove arbitrary device code, distributed progress, numerical
correctness, or endpoint performance.
