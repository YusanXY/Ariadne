# C3 Runtime Execution Graph IR v0.1

Use this reference when reconstructing an execution graph, proposing an IR
rewrite, implementing a Primitive Pass, or checking whether a backend realizes
the intended runtime semantics.

## Purpose and boundary

C3 Runtime Execution Graph IR (C3-REIR) represents the control, compute,
communication, memory-ownership, and temporal dependencies of one distributed
inference execution. It is the canonical owner of the current or intended
execution structure. It does not own profiler measurements, optimization
decisions, source revisions, or reusable conclusions.

The IR is intentionally independent of current backend support. A valid target
IR may describe semantics that SGLang, DeepEP, or a kernel backend cannot yet
realize. That gap is a backend obligation, not a reason to weaken the IR. Keep
these states distinct:

- `observed`: reconstructed from source and runtime evidence;
- `target`: produced by a Recipe and Primitive Pass pipeline;
- `realized`: re-extracted from the modified backend and matched to the target;
- `validated`: realized and checked under the user-defined correctness and
  runtime protocol.

Every IR record has exactly one of these states. `not_applicable` is not an IR
state; omit the IR record when no graph applies.

Generating a valid target IR does not imply backend realization, runtime
correctness, forward progress, or performance improvement.

## Representation strategy

Use an MLIR-inspired textual surface: operations, SSA values, typed dependency
tokens, attributes, nested regions, and stable operation IDs. Familiar syntax
reduces Agent authoring cost; C3 semantics remain defined by this document.
Version 0.1 is a specification and interchange format, not a claim that a
compiled MLIR dialect already exists.

For a concrete multi-rank authoring example, read
`references/examples/deepep-moe-runtime.c3.mlir`. It illustrates a
DeepEP-style MoE dispatch/compute/combine path but is not an exact lowering of
any DeepEP release; real records must replace its unknowns from source maps.

Store one graph at `ir/<ir-id>/graph.c3.mlir` and its identity and provenance at
`ir/<ir-id>/manifest.yaml`. The manifest owns identity and provenance; the graph
owns operations and dependencies. Do not copy the graph into the search record
or an experience entry.

## Three levels in one graph

C3-REIR permits three nested levels rather than forcing every fact into a flat
kernel graph.

1. Semantic level: model and collective contracts such as Router, grouped
   experts, All-to-All, reduction, and external outputs.
2. Runtime level: Host submission, ranks, K/P/C roles, ready/done tokens,
   logical shapes, buffers, slots, epochs, and fusion regions.
3. Execution level: streams, kernel partitions, transport choices, PDL/events,
   CTA/resource assignments, and implementation symbols.

Unknown execution details remain explicit `#c3.unknown<reason>` attributes.
Never invent an execution mapping merely to make the IR look complete.

## Core entities

Every operation has a stable `id`, a placement when it executes somewhere, and
optional source/profile locations.

```mlir
%submitted, %completed = "c3.host.enqueue"(%input) <{
  id = "dispatch.enqueue",
  target = #c3.place<process = 3, rank = 3, device = 3,
                     lane = "deep_ep_comm">,
  callee = @deep_ep_dispatch
}> : (...) -> (!c3.submitted, !c3.completed)
```

The minimum placement dimensions are independent:

- `node`: physical host or node when relevant;
- `process`: Host process or worker identity;
- `rank`: logical communication rank;
- `device`: physical or logical accelerator;
- `lane`: Host thread, CUDA stream, persistent role, or other scheduling lane.

Do not encode Host as rank `-1`; a rank worker can have both Host and GPU work.

## Operation families

The core operation families are deliberately small:

| Family | Meaning |
|---|---|
| `c3.host.compute` | Host-only preparation or decision work |
| `c3.host.enqueue` | Host submission of asynchronous device work |
| `c3.host.await` | Host blocking wait for a device or mapped-memory condition |
| `c3.stream.wait` | Scheduler-visible device-stream dependency, not a Host wait |
| `c3.compute` | GPU or accelerator compute (`K`) |
| `c3.control` | GPU-resident metadata or control work (`M`) |
| `c3.collective` | Integrated collective with an external semantic contract (`A`) |
| `c3.publish` | Producer endpoint that writes or transfers and publishes visibility (`P`) |
| `c3.acquire` | Consumer endpoint that waits for visibility and forms a consumable view (`C`) |
| `c3.join` | Typed multi-predecessor synchronization |
| `c3.buffer.acquire/release/reuse` | Ownership and epoch/slot lifecycle |
| `c3.fusion` | Hierarchical optimization region `F[S]`; not necessarily one kernel |
| `c3.schedule` | Physical kernel partition, lane, and resource schedule `chi` |
| `c3.spmd.forall_rank` | Parameterized rank region with optional rank-specialized branches |

Domain dialects may add operations such as `c3.moe.router`,
`deepep.dispatch`, or `deepep.combine`. They must define their external values,
dependency tokens, buffer effects, placement, and expansion into core families.

## Dependency types

Do not represent every edge as an untyped `depends_on` string. Use SSA values
and typed tokens:

| Type | Meaning |
|---|---|
| ordinary value or view | data dependence |
| `!c3.submitted` | Host has enqueued work |
| `!c3.completed` | device work completed |
| `!c3.ready<scope>` | payload is visible in the declared scope |
| `!c3.done<resource>` | consumer finished using a slot or buffer |
| `!c3.control_token` | event, metadata, or ordering condition |
| `!c3.join_token<kind>` | all declared predecessors satisfied |

Ready scope is part of the type. Useful scopes include `bulk`, `rank`,
`destination`, `expert`, `token`, and `tile`; parameters identify the group,
source, destination, expert/tile, slot, and epoch. Internal per-token transfer
does not justify an externally visible per-token ready token when the consumer
is released only after a bulk barrier.

## Values, buffers, and dynamic shapes

A cross-rank value must pass through a channel or remote/symmetric buffer. Do
not make a rank-local SSA tensor directly usable on another rank.

Represent dynamic outputs with separate logical extent and physical capacity:

```mlir
%storage = "c3.buffer.allocate"(%capacity) <{
  id = "dispatch.recv.storage",
  logical_extent = %gpu_count,
  capacity_policy = #c3.capacity<worst_case>
}> : (...) -> !c3.buffer<...>
```

Model ownership using buffer effects and explicit lease/slot tokens. Reuse in
epoch `e+n` must depend on the corresponding consumer `done` token from epoch
`e`. Attributes must distinguish `unknown`, `not_applicable`, and known values.

## Multi-rank and hierarchical form

Keep symmetric behavior parameterized:

```mlir
"c3.spmd.forall_rank"() ({
  ^bb0(%rank: !c3.rank):
    // Rank-local Host and device operations.
}) {group = @ep} : () -> ()
```

Expand only rank-skewed paths, critical slices, or concrete transactions needed
for diagnosis. Macro/fusion operations contain an inspectable region. A fusion
region selects the logical optimization domain `F[S]`; `c3.schedule` separately
records whether it lowers to one kernel, multiple kernels, streams, or
persistent roles.

## Minimal publish/acquire transaction

```mlir
%lease = "c3.buffer.acquire"(%previous_done) <{
  id = "dispatch.slot.acquire",
  buffer = @ep_symmetric,
  slot = %slot,
  epoch = %epoch
}> : (!c3.done<slot>) -> !c3.lease<slot>

%remote, %ready = "c3.publish"(%payload, %lease) <{
  id = "dispatch.publish",
  src = %src_rank,
  dst = %dst_rank,
  scope = #c3.scope<destination_token>,
  transport = #c3.unknown<selected_during_lowering>
}> : (...) -> (!c3.remote_view<...>, !c3.ready<destination_token>)

%view = "c3.acquire"(%remote, %ready) <{
  id = "dispatch.acquire",
  rank = %dst_rank
}> : (...) -> !c3.view<...>

%result, %done = "c3.compute"(%view) <{
  id = "expert.consume"
}> : (...) -> (..., !c3.done<slot>)

"c3.buffer.reuse"(%lease, %done) <{
  id = "dispatch.slot.reuse"
}> : (...) -> ()
```

## Required verifier rules

A C3-REIR verifier must reject or leave unverified:

1. a use not dominated by its data/control/ready dependency;
2. acquire and publish with incompatible channel, scope, identity, or epoch;
3. reuse without the previous consumer's done token;
4. rank-local values consumed remotely without an explicit transfer/view;
5. logical extent that can exceed physical capacity;
6. a fusion region that loses externally observable inputs, outputs, or tokens;
7. a cyclic wait without a declared external progress source;
8. persistent/cooperative waits without a resource/progress obligation;
9. unsupported shapes, rank counts, numerical contracts, or modes that do not
   fail closed;
10. an operation claimed as realized without a source/lowering mapping.

Verifier success proves consistency with the encoded model, not equivalence of
arbitrary CUDA code, numerical correctness, forward progress on hardware, or
endpoint performance.

## Target-to-backend realization

Pass output may introduce valid target operations with no current lowering.
Record those as Recipe backend obligations. The Agent may then change the
backend to realize the target IR. Completion requires:

1. target IR and Primitive Pass verification;
2. backend source implementation and stable version identity;
3. re-extracted realized IR plus a checked source map matching its operations
   to the backend and the target's observable dependencies and effects;
4. user-defined semantic/runtime validation;
5. performance evidence only for performance claims.

This separation lets IR extend backend capability without allowing an IR-only
rewrite to masquerade as a working optimization.
In workspace records, a `validated` IR must cite at least one Experiment with
canonical correctness evidence; a profile-only capture cannot establish this
state.

## Profiler mapping

NSys/NCU measurements remain owned by experiment records. An IR observation
record may map canonical evidence to stable operation IDs and derive retrieval
signatures such as `host_wait_on_critical_path`, `bulk_ready_blocks_expert`, or
`persistent_consumer_starves_producer`. It must cite experiment IDs rather than
copy profiler paths or raw measurements.

Observation `operation_ids` name operation `id` attributes.
`dependency_ids` name defining SSA results such as `%dispatch_ready`; they are
not free-form edge labels. Strict workspace validation rejects anchors absent
from the referenced graph. The lightweight scanner checks identity and
cross-record linkage only; it is not the full C3 semantic verifier described
above.
