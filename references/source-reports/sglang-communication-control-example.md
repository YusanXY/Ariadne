# SGLang Native 与 Huge 的通信控制链对照示例

> 对照范围：DeepSeek V4 Flash，TP4/EP4/Attention-DP4，Prefill  
> 代表链路：Attention-DP 输入准备 → shared/routed MoE → TP 输出归约 → mHC post  
> 更新日期：2026-08-13

## 0. 先给结论

Native SGLang 并不是由 CPU 复制 GPU tensor。其 NCCL collective、GEMM 和 MoE kernel 都在 GPU 上异步执行；Host 的作用主要是：

- 逐段运行 Python/C++ forward；
- 选择 collective 路径和参数；
- 提交 NCCL/计算 kernel；
- 建立 stream event/wait；
- 管理 Tensor/workspace 生命周期；
- 在框架算子边界上重新组织 tensor、布局和 metadata。

Huge 的核心变化也不是“把所有 NCCL 换掉”，而是：

1. 将整个 Decoder Layer 变成一个显式控制域；
2. 在初始化阶段固定 shape、workspace、peer pointer 和 stream；
3. 将 local/shared/routed 数据所有权显式化；
4. 让 GEMM producer 直接生成对称内存中的通信/消费者布局；
5. 用 GPU ready/done epoch 和 slot 表达跨 rank 所有权转移及复用；
6. 用 NVLS 直接归约 TP partial，并在尾部完成 shared add 和 mHC post；
7. 仍保留当前路径中必要的输入侧 NCCL AllGatherv/DP gather。

因此这是从“Host 编排的一组 GPU 算子”转成“Host 提交粗粒度入口、GPU 执行显式所有权协议的计算通信链”。

---

## 1. 对照场景

以一个 MoE Decoder Layer 为例。进入该层时，Attention-DP4 下四个 rank 各拥有不相交的 local token shard。该层需要完成：

1. 必要的 DP/TP 输入组织；
2. routed MoE；
3. replicated shared expert；
4. 汇总多个 TP rank 的输出贡献；
5. 加入 residual/shared 分支并执行 mHC post；
6. 将结果交给下一层。

注意三种“所有权”不能混淆：

- **token owner**：Attention-DP 下，哪个 rank 最终拥有某些 token rows；
- **expert owner**：EP 下，哪个 rank 承载某个 routed expert；
- **TP partial producer**：每个 TP rank 生成最终 hidden output 的一部分贡献。

“每个 TP rank 生成 partial”不等于“每个 GPU 只计算自己的本地专家”。

---

## 2. Native SGLang：Host 编排、GPU 执行

### 2.1 文字流程

Native 的逻辑流程可以抽象为：

1. Python ModelRunner/Decoder Layer 依次调用 Attention、MoE、collective 和 mHC 模块。
2. Attention-DP/TP 模块根据本轮 token 长度、rank 和 process group 准备 gather/scatter 参数与 output tensor。
3. Host 调用 collective wrapper，将 NCCL AllGather/AllGatherv 或 ReduceScatter/AllReduce 提交到通信 stream。
4. Host 通过 CUDA event/stream wait 连接通信 stream 和计算 stream。等待发生在 GPU stream 上，通常不阻塞 CPU，但依赖由 Host 提交。
5. routed MoE 的路由、dispatch、GEMM1、activation、GEMM2、combine 通过各自 backend 执行；不同 backend 可能内部进一步融合。
6. shared expert 通常作为另一模块执行；若使用 alt stream，Host 负责 fork、record/wait 和 Tensor lifetime annotation。
7. routed/shared 结果回到框架边界后，再执行相加、TP reduction 或 mHC post。
8. 输出 Tensor 的“可读取/可释放”主要由 Python 引用、PyTorch caching allocator、stream 顺序和 `record_stream` 隐式保证，而不是一个统一的跨 rank ownership state machine。

每个算子本身可能很快，但层内控制状态分散在：

- Python call stack；
- ProcessGroup/NCCL handle；
- 当前 stream 和通信 stream；
- 临时 Tensor/allocator；
- event/wait；
- 各 backend 自己的 metadata 和 workspace。

### 2.2 Native 流程图

```mermaid
flowchart TB
    H0["Host: ModelRunner / DecoderLayer.forward"]
    H1["Host: 计算 batch/rank/length 元数据"]
    H2["Host: 调用 DP/TP collective wrapper"]
    H3["Host: 调用 routed MoE backend"]
    H4["Host: 调用 shared expert"]
    H5["Host: 提交 stream event/wait"]
    H6["Host: 调用 add / reduce / mHC post"]

    G1["GPU comm stream: NCCL AllGather(v)"]
    G2["GPU main stream: route/dispatch"]
    G3["GPU main stream: GEMM1 → activation → GEMM2"]
    G4["GPU alt/main stream: shared expert"]
    G5["GPU comm/main stream: ReduceScatter/AllReduce/combine"]
    G6["GPU main stream: shared add + mHC post"]

    T1["gathered/global intermediate tensor"]
    T2["routed output tensor"]
    T3["shared output tensor"]
    T4["reduced/local output tensor"]

    H0 --> H1 --> H2 --> G1 --> T1
    T1 --> H3 --> G2 --> G3 --> T2
    H1 --> H4 --> G4 --> T3
    T2 --> H5
    T3 --> H5
    H5 --> H6 --> G5 --> T4 --> G6

    classDef host fill:#ffe1b3,stroke:#b36b00,color:#111;
    classDef gpu fill:#d8ecff,stroke:#1769aa,color:#111;
    classDef tensor fill:#e9e9e9,stroke:#666,color:#111;
    class H0,H1,H2,H3,H4,H5,H6 host;
    class G1,G2,G3,G4,G5,G6 gpu;
    class T1,T2,T3,T4 tensor;
```

图中的箭头不表示 Host 等待每个 GPU kernel 完成。大多数调用是异步 enqueue；问题是每段依赖和 buffer 合约仍由 Host/框架模块分别表达。

### 2.3 Native 的控制序列图

```mermaid
sequenceDiagram
    participant Host
    participant MainStream
    participant CommStream
    participant AltStream
    Host->>CommStream: Submit input collective
    Host->>MainStream: Submit wait for communication
    Host->>MainStream: Submit routing and routed MoE
    Host->>AltStream: Submit shared expert
    Host->>MainStream: Submit wait for shared expert
    Host->>CommStream: Submit output collective
    Host->>MainStream: Submit wait for output collective
    Host->>MainStream: Submit add and mHC post
    Note over Host,AltStream: GPU executes the data path asynchronously
    Note over Host,MainStream: Host submits stages and dependencies
```

### 2.4 Native 的所有权表示

Native 中的所有权常是隐式的：

```text
Python Tensor reference
    + caching allocator allocation
    + same-stream program order
    + record_stream / event wait
    + ProcessGroup collective semantics
    = “这个 Tensor 现在应该可以被下游使用”
```

这种表示是正确且通用的，但很难让跨模块优化器直接回答：

- GEMM2 是否能直接写 communication buffer；
- 这个输出是否还有别的消费者；
- 哪些 rank 已完成写入；
- 下一层何时能覆盖同一块对称内存；
- shared branch 能否推迟到更晚才 join；
- 是否可以删除一个 intermediate layout。

---

## 3. Huge：整层控制域与 GPU 所有权协议

### 3.1 初始化阶段

Huge Worker/ModelRunner 在模型加载后一次性完成：

- 为每层绑定固定权重和 kernel handle；
- 为已支持 shape 分配 graph-stable workspace；
- 建立 symmetric memory 及四个 rank 的 peer views；
- 绑定 main/alt stream；
- 分配 ready/done flags、epoch counter 和双缓冲 slot；
- 固定 TP4/EP4/DP4、每请求 new=4096 等 strict workload contract；
- 为每个 ForwardBatch 只生成一次 GPU batch descriptor。

Host 仍决定 `native` 或 `huge` 并 launch 整层 executor，但不在每个子算子边界重新构造完整控制状态。

### 3.2 Huge 热路径文字流程

以优化后的输出链为例：

1. local token shard 保持本地所有权，shared expert 直接消费本地预量化输入，不先对全局 gathered buffer 重复计算。
2. shared expert 在 alt stream 上执行；routed branch 在 main stream 上执行，两者在 GPU 上重叠。
3. routed MoE 的 GEMM2 被传入固定 symmetric output slot，直接写入通信和下游需要的 BF16/packed layout。
4. 每个 TP rank 完成本 rank partial 后，以 system-scope 语义发布 `ready(epoch, rank, slot)`，或者由现有同步 primitive 证明所有 partial 已发布。
5. owner rank 的 GPU consumer 等待四个 rank 的同一 epoch ready，然后通过 NVLS multimem 直接归约四份 partial。
6. 同一尾部 kernel/链继续加入 local shared-expert output、residual，并完成 mHC post，直接写下一层需要的 output workspace。
7. consumer 完成所有远端读取后发布 `done(epoch, slot)`；只有观察到 done 后，未来 epoch 才能获得该 slot 的 reuse capability。
8. 非法 shape、slot、peer pointer、epoch 或 workload 立即报错，不转回 Native。

当前最佳实现中，有些 ready 条件仍通过已有 barrier/stream primitive 完成，不代表每条通信都已经变成自旋 mailbox；论文抽象强调的是显式所有权协议和直接消费路径。

### 3.3 Huge 流程图

```mermaid
flowchart TB
    H0["Host: launch Whole-Layer Executor"]
    D["Persistent GPU batch/layer descriptor"]

    subgraph GPU["GPU-resident layer chain"]
        IN["rank-local token shard"]

        subgraph ALT["alt stream"]
            S1["shared expert on local tokens"]
            S2["shared output ready"]
        end

        subgraph MAIN["main stream"]
            R1["route/dispatch + routed MoE"]
            R2["GEMM2 direct-write symmetric slot"]
            R3["publish ready(epoch,rank,slot)"]
            R4["wait required peer-ready"]
            R5["NVLS reduce 4 TP partials"]
            R6["shared add + residual + mHC post"]
            R7["publish done(epoch,slot)"]
            OUT["next-layer consumer layout"]
        end

        SYM["double-buffered symmetric partials\nslot=e mod 2"]
        FLAGS["GPU ready/done epoch state"]

        IN --> S1 --> S2
        IN --> R1 --> R2 --> SYM
        R2 --> R3 --> FLAGS --> R4
        SYM --> R5
        R4 --> R5
        S2 --> R6
        R5 --> R6 --> OUT --> R7 --> FLAGS
    end

    H0 --> D --> IN

    classDef host fill:#ffe1b3,stroke:#b36b00,color:#111;
    classDef gpu fill:#d8ecff,stroke:#1769aa,color:#111;
    classDef state fill:#daf5dc,stroke:#28853a,color:#111;
    class H0 host;
    class IN,S1,S2,R1,R2,R3,R4,R5,R6,R7,OUT gpu;
    class D,SYM,FLAGS state;
```

### 3.4 Huge 的控制序列图

```mermaid
sequenceDiagram
    participant Host
    participant MainStream
    participant AltStream
    participant PeerMemory
    Host->>MainStream: Submit whole layer executor
    MainStream->>MainStream: Run routed MoE and GEMM2
    MainStream->>PeerMemory: Write partial to symmetric slot
    AltStream->>AltStream: Run local shared expert
    MainStream->>PeerMemory: Publish ready epoch
    PeerMemory-->>MainStream: Confirm peer partials ready
    MainStream->>PeerMemory: Run NVLS reduction
    AltStream-->>MainStream: Signal shared output ready
    MainStream->>MainStream: Run shared add and mHC post
    MainStream->>PeerMemory: Publish done epoch
    Note over MainStream,AltStream: Routed and shared branches may overlap
    Note over MainStream,PeerMemory: Reuse the slot only after done
```

### 3.5 Huge 的所有权状态机

```mermaid
stateDiagram-v2
    [*] --> FREE
    FREE --> PRODUCING: acquire write(epoch,slot)
    PRODUCING --> READY: data stores + release ready
    READY --> CONSUMING: all peer-ready + acquire
    CONSUMING --> DONE: remote reads/post complete
    DONE --> FREE: release/acquire reuse
```

对四 rank TP partial，可更具体地表示为：

```text
rank 0 writes partial[0, slot] ─┐
rank 1 writes partial[1, slot] ─┤
rank 2 writes partial[2, slot] ─┼→ owner waits ready[e,0..3,slot]
rank 3 writes partial[3, slot] ─┘        ↓
                                   NVLS reduce
                                        ↓
                               shared add + mHC
                                        ↓
                                    done[e,slot]
                                        ↓
                              allow overwrite[e+2,slot]
```

---

## 4. 同一链路的逐项对照

| 环节 | Native SGLang | Huge 优化后 | 主要效果 |
|---|---|---|---|
| 调度边界 | Attention、MoE、collective、post 分模块调用 | Whole-Layer Executor 统一控制域 | 允许跨模块删除边界和共享资源 |
| 静态元数据 | 多模块按 forward 读取/整理 shape、group、workspace | bind 阶段固定，ForwardBatch 复用 descriptor | 减少 Host/FFI 元数据与动态分配 |
| Attention-DP token | gather 后供通用路径消费 | local ownership 尽量保持，只有必要数据通信 | 减少重复计算和宽表示移动 |
| shared expert | 可能消费 gathered/global representation，并在模块边界 join | local token 上执行，alt stream 与 routed 分支重叠 | 删除重复 shared compute，隐藏支路时延 |
| routed GEMM2 输出 | 先生成普通结果，再由下游 combine/reduce/layout 消费 | 直接写 symmetric consumer slot | 删除 copy、减少中间 tensor 和布局转换 |
| 跨 rank 就绪 | collective 语义、event/stream 顺序隐式表达 | ready(epoch,rank,slot) 或等价 GPU 同步协议显式表达 | consumer 可直接判断数据版本和完整性 |
| TP partial 汇总 | 通用 NCCL/框架 collective，可能产生 reduced local tensor | NVLS 直接读取四份 symmetric partial | 减少中间物化和输出侧 collective 边界 |
| shared add/mHC | reduction 后的独立算子/边界 | NVLS 尾部继续完成 shared add 和 mHC post | 减少读写与 launch，直接产出下游布局 |
| buffer 复用 | allocator、Tensor lifetime、stream order | done(epoch,slot) + 双缓冲 reuse capability | 跨 rank 远端读取完成前禁止覆盖 |
| 错误路径 | 通用框架可能选择其他 backend/path | strict gate，非法即报错，不 fallback | 保证测到的就是候选图，便于定位错误 |
| NCCL 状态 | 用于 DP/TP/EP 通信 | **输入侧仍保留必要 NCCL AllGatherv**；输出 partial 尾部部分改用 symmetric+NVLS | 不是“完全去 NCCL”，而是重构关键输出链 |

---

## 5. 用 ORHC 所有权—资源超图表示对比

### 5.1 Native ORHC 子图

```text
K_gather ─data→ T_global ─data→ K_route/MoE ─data→ T_routed
    │                                                │
    ├─control owned by Host/ProcessGroup             ├─Tensor lifetime
    └─resource: NCCL stream/NVLink                    └─main stream/HBM

K_shared ─data→ T_shared ─event/wait→ K_join

T_routed + T_shared
    → K_collective/reduce
    → T_reduced
    → K_add/post
    → T_output
```

所有权边主要表现为：

```text
Host enqueues collective
collective completion event
main stream acquires tensor use
allocator retains allocation until stream use completes
```

### 5.2 Huge ORHC 子图

```text
local tokens ─┬→ K_shared(alt) ─→ shared_region ─ready-event─┐
              │                                             │
              └→ K_routed/GEMM2(main)                       │
                    └─write capability(e,s)                  │
                    └→ symmetric_partial[e,s,rank]           │
                    └─release ready[e,s,rank]                │
                                                              ↓
all ready[e,s,0..3] ─acquire→ K_NVLS+shared+mHC ─→ output_region
                                         └─release done[e,s]
done[e,s] ─acquire→ grant write capability[e+2,s]
```

相应图重写为：

```text
1. Shard/localize:
   global shared input → rank-local shared input

2. Producer-layout forwarding:
   GEMM2 → ordinary tensor → copy/layout → collective buffer
   becomes
   GEMM2 → symmetric consumer layout

3. Collective sinking/direct partial consumption:
   reduced tensor materialization → post
   becomes
   NVLS partial reduction inside output post chain

4. Control localization:
   Host event/barrier ownership
   becomes
   GPU ready/done epoch and CUDA-visible stream dependency

5. Buffer coalescing:
   per-layer temporary output
   becomes
   fixed double-buffered symmetric arena
```

### 5.3 资源变化

| 资源项 | Native 图 | Huge 图 |
|---|---|---|
| HBM 流量 | global/gathered intermediates、普通 output、reduced tensor、post 再读写 | local shared input、direct symmetric partial、tail 直接输出 |
| NVLink | 通用 collective payload | 输入 collective仍保留；输出侧直接读取必要 TP partial |
| Host control | 多模块调用、wrapper、event/stream 和 metadata | 粗粒度 executor；大部分状态预绑定，输出 ready/done 在 GPU |
| CTA/SM | 各 kernel 独立调度 | NVLS/fused tail 资源更耦合，必须检查 residency/progress |
| Workspace | 多个动态/通用 tensor | 更大的固定/对称 arena 和双 slot |
| 可组合性 | 通用 backend 强 | 对 strict shape 专门化，但整层内部优化空间更大 |

Huge 并非在每个维度都“更少”：它用固定 workspace、对称内存和协议状态换取更短的数据路径与更少的动态控制。

---

## 6. 一个具体的前后伪代码

### 6.1 Native 风格

```python
# Host/Python pseudo-code
x_global = dp_group.all_gather_v(x_local)

routed = moe_backend(
    x_global,
    topk_indices,
    topk_weights,
)

with alt_stream:
    shared = shared_expert(x_global_or_local)

main_stream.wait_stream(alt_stream)
shared.record_stream(main_stream)

local = dp_group.reduce_scatter_v(routed)
hidden = local + shared
output = mhc_post(hidden, residual, post, comb)
```

这段代码中的 collective 和 GEMM 仍在 GPU 上执行，Host 只是按顺序构造和提交它们。

### 6.2 Huge 风格

```python
# Host/Python pseudo-code
descriptor = prebound_descriptor.for_batch(forward_batch)
whole_layer_executor.launch(descriptor)
```

```cuda
// Conceptual GPU-side chain, not a claim that v76 is one physical kernel.

// alt stream
shared_hidden = shared_expert(local_shared_input);
record_scheduler_visible_shared_ready(layer_event);

// main stream
routed_raw = routed_moe(local_or_gathered_routed_input);
gemm2_finalize_direct_to_symmetric(
    routed_raw,
    peer_visible_partial[epoch & 1]
);
system_release(ready[rank][epoch & 1], epoch);

wait_all_peer_ready(epoch);
partial_sum = nvls_reduce(peer_visible_partial[epoch & 1]);
wait_shared_ready(layer_event);
output = mhc_post(partial_sum + shared_hidden, residual, post, comb);

system_release(done[epoch & 1], epoch);
wait_done_before_reuse(epoch + 2);
```

实际 v76 由多个物理 kernel、barrier/stream primitive 和 FFI 入口组成；伪代码表达的是逻辑所有权链，而非“单一 Huge kernel”。

---

## 7. 性能收益如何从控制链产生

收益不是来自某一个 ready flag，而是几类变化叠加：

1. **减少重复计算**：shared expert 在 local token 上计算，而不是对 gathered global token 重复执行。
2. **减少表示物化**：GEMM2 直接写 symmetric slot，减少普通结果和通信结果之间的 copy/layout。
3. **减少输出侧通信边界**：NVLS 直接消费四个 TP partial。
4. **缩短尾部数据路径**：reduce、shared add 和 mHC post 不再经过多个中间 tensor。
5. **增加合法 overlap**：shared/routed 分支并发，仅在真正消费点 join。
6. **降低动态 Host 控制**：固定 descriptor/workspace 避免逐层重新绑定。

但下列变化不必然产生性能收益：

- 只把 PyTorch event wrapper 换成原生 CUDA event；
- 只减少 kernel 数；
- 把所有阶段强行塞进一个 cooperative kernel；
- 在占满 SM 的 consumer 中轮询尚未执行的 producer。

这就是 v77a–v77e 的证据所展示的边界。

---

## 8. 当前结果与边界

在 4×B300、Eager、TP4/EP4/Attention-DP4、每请求 cached=16384/new=4096 的五轮中位数中：

| 实现 | Req16 | Req128 |
|---|---:|---:|
| Native | 695.3 ms | 4462.3 ms |
| Huge v76 | 460.2 ms | 3690.2 ms |
| 加速 | 1.5109× | 1.2092× |

不能把全部收益归因于 ready/done 或 NVLS；v76 是整层 executor、数据本地化、shared overlap、直接对称输出、packed/finalize 边界和尾部 CUDA 优化的累计结果。

也不能声称 Huge 已经实现：

- 完全无 Host；
- 完全无 NCCL；
- 整层单 kernel；
- 任意 workload 自动适配。

准确表述应是：

> Native 由 Host/框架组合多个异步 GPU 计算和 collective；Huge 将关键整层路径的布局、所有权、跨 rank 就绪和缓冲复用显式化并尽量下沉到 GPU，同时让 producer 直接生成 communication-consumer layout。Host 仍负责粗粒度 launch，输入侧必要 collective 仍被保留。

---

## 9. 代码和证据位置

- Huge whole-layer runtime：`D:/work/agent4kernel/.tmp/dsv4_attention_dp4/dsv4_whole_layer_runtime.py`
- GPU NVLS/epoch operators：`D:/work/agent4kernel/.tmp/dsv4_attention_dp4/e2e.py`
- FlashInfer external symmetric output integration：`D:/work/agent4kernel/.tmp/dsv4_attention_dp4/mxfp4_flashinfer_trtllm_moe.py`
- Attention-DP 初期结果：`D:/work/agent4kernel/reports/b300_huge_attention_dp4_20260811.md`
- 当前 v76 总结果：`D:/work/agent4kernel/reports/dsv4-attention-dp4-optimization-progress-20260812.md`
- ORHC 理论：`D:/work/agent4kernel/reports/ownership-resource-hypergraph-agent-search-theory.md`
- v76 Nsys：`D:/work/temp_nsys_reports/v76_deferred_raw`
- Native/MegaMoE Nsys：`D:/work/temp_nsys_reports/native_megamoe_dp4_strict_20260812`

聚焦 A2A 因子分解、`P/C` 可并行窗口和融合变换的简化时序理论见：

- `D:/work/agent4kernel/reports/control-compute-communication-temporal-dependency-theory.md`
