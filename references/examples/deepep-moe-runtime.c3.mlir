// Illustrative C3-REIR authoring example for a DeepEP-style MoE dispatch and
// combine path. It is not an exact lowering of any DeepEP release. Source-map
// records must replace unknown transport and schedule details for a real run.
module {
  "c3.spmd.forall_rank"() ({
    ^bb0(%rank: !c3.rank):
      %routes, %weights = "c3.moe.router"(%hidden) <{
        id = "moe.router",
        placement = #c3.place<process = %rank, rank = %rank,
                              device = %rank, lane = "compute">
      }> : (!c3.tensor) -> (!c3.route_map, !c3.tensor)

      %dispatch_lease = "c3.buffer.acquire"(%previous_combine_done) <{
        id = "dispatch.slot.acquire",
        buffer = @dispatch_symmetric,
        slot = %slot,
        epoch = %epoch
      }> : (!c3.done<slot>) -> !c3.lease<slot>

      %dispatch_submitted, %dispatch_completed = "c3.host.enqueue"(
          %hidden, %routes, %dispatch_lease) <{
        id = "dispatch.host.enqueue",
        target = #c3.place<process = %rank, rank = %rank,
                           device = %rank, lane = "deep_ep_comm">,
        callee = @deepep_dispatch
      }> : (...) -> (!c3.submitted, !c3.completed)

      %expert_view, %dispatch_ready, %dispatch_handle = "deepep.dispatch"(
          %hidden, %routes, %dispatch_lease, %dispatch_submitted) <{
        id = "dispatch.exchange",
        group = @ep,
        readiness = #c3.scope<destination_expert>,
        transport = #c3.unknown<selected_by_deepep_backend>,
        logical_extent = %gpu_recv_token_count,
        capacity = %dispatch_capacity
      }> : (...) -> (!c3.remote_view, !c3.ready<destination_expert>,
                     !c3.dispatch_handle)

      %expert_output, %expert_done = "c3.compute"(
          %expert_view, %dispatch_ready) <{
        id = "expert.grouped_gemm",
        placement = #c3.place<process = %rank, rank = %rank,
                              device = %rank, lane = "expert_compute">,
        implementation = @grouped_gemm
      }> : (...) -> (!c3.tensor, !c3.done<dispatch_slot>)

      %combine_view, %combine_ready = "deepep.combine"(
          %expert_output, %dispatch_handle, %expert_done) <{
        id = "combine.exchange",
        group = @ep,
        readiness = #c3.scope<source_token>,
        transport = #c3.unknown<selected_by_deepep_backend>
      }> : (...) -> (!c3.remote_view, !c3.ready<source_token>)

      %combined, %combine_done = "c3.acquire"(
          %combine_view, %combine_ready) <{
        id = "combine.acquire",
        rank = %rank
      }> : (...) -> (!c3.tensor, !c3.done<slot>)

      "c3.buffer.reuse"(%dispatch_lease, %combine_done) <{
        id = "dispatch.slot.reuse",
        slot = %slot,
        next_epoch = %next_epoch
      }> : (...) -> ()

      "c3.yield"(%combined, %weights, %dispatch_completed) : (...) -> ()
  }) {group = @expert_parallel_group} : () -> ()
}
