// C3 Runtime Execution Graph IR v0.1 template.
// Preserve unknown semantics explicitly instead of inventing operations.
// Identity, lifecycle state, and provenance are owned only by manifest.yaml.
module {
  "c3.spmd.forall_rank"() ({
    ^bb0(%rank: !c3.rank):
      // Add Host, compute, control, collective, publish/acquire, ownership,
      // fusion, and schedule operations required by the observed or target graph.
      "c3.unknown"() <{
        id = "CHANGE_ME_OPERATION_ID",
        reason = "CHANGE_ME_OR_REMOVE_OPERATION"
      }> : () -> ()
      "c3.yield"() : () -> ()
  }) {group = @CHANGE_ME_GROUP} : () -> ()
}
