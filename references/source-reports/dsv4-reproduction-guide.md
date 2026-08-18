# DeepSeek V4 Flash Native/Huge 端到端复现手册

最后核验：2026-08-11  
目标主机：B300-M3（`gpu-b300sxm288g-10-24-0-47`）

## 1. 目的与复现范围

本文给出一套可由第三方对照执行的完整流程，用于复现 DeepSeek V4 Flash 在 SGLang 上的两条推理路径：

- `native`：原生 SGLang baseline；
- `huge_kernel`：DSV4 Flash 专用 Worker、ModelRunner 与整层执行器路径。

复现覆盖以下三类结论：

1. Req16 和 Req128 高负载 Prefill 的 25 次端到端 TTFT、稳定性和加速比；
2. Native/Huge 在相同输入上的首 token ID 与 selected-token logprob 相对误差；
3. Native 对相同输入连续运行两次的数值噪声底限，用于判断 Huge 是否引入了显著额外误差。

本手册复现的是 **Eager、无 CUDA Graph** 的最终最佳版本。性能计时不包含模型加载、JIT、prefix cache 构建和 exact-shape warmup。本文不把 Nsys/Ncu profiler 下的时间当作正式性能数字，也不声称覆盖完整词表 logits、bitwise determinism 或多 token 自回归累计误差。

## 2. 参考结果

在 B300-M3 的 GPU 0–3、TP4/EP4 下，参考 25 次结果如下：

| Case | Backend | N | TTFT 中位数 | Mean | P5–P95 | CV | 增量吞吐 | Huge 加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Req16 | Native | 25 | 1027.9 ms | 1028.432 ms | 1025.720–1030.620 ms | 0.221% | 63,757 tok/s | — |
| Req16 | Huge | 25 | 679.4 ms | 679.792 ms | 675.780–683.440 ms | 0.379% | 96,462 tok/s | 1.513× |
| Req128 | Native | 25 | 8302.5 ms | 8306.208 ms | 8282.320–8339.240 ms | 0.239% | 63,148 tok/s | — |
| Req128 | Huge | 25 | 5454.8 ms | 5475.088 ms | 5435.820–5497.820 ms | 1.672% | 96,115 tok/s | 1.522× |

Huge 在两个 case 中均为 25/25 胜出。Req16 的 median-ratio bootstrap 95% CI 为 1.512–1.515×，Req128 为 1.519–1.525×。

考虑到机器温度、功耗状态、同机干扰和软件缓存变化，复现时不要求逐毫秒相同。建议验收区间为：

- 两条路径的 TTFT 中位数相对上表偏差不超过 ±5%；
- Huge 中位数加速比位于 1.45–1.60×；
- Huge 至少赢得 23/25 次配对；
- Req16 CV 不超过 1%，Req128 CV 不超过 3%。

若绝对 TTFT 同时同方向偏移、但加速比和波形语义一致，优先判断为机器状态差异；若只偏移一个后端，按第 12 节排查配置或路径错误。

## 3. 固定环境和不可替换的工件

### 3.1 主机与 GPU

| 项目 | 固定值 |
|---|---|
| SSH Host | `B300-M3` |
| HostName | `10.24.0.47` |
| User | `gjy` |
| GPU | 8× NVIDIA B300 SXM6 AC，正式测试使用 0–3 |
| Compute capability | 10.3 / SM103 |
| 单卡显存 | 275040 MiB |
| Driver | 610.43.02 |
| 并行配置 | TP4、EP4、DP1、PP1、CP1、DCP1 |

开始前应确认 GPU 0–3 没有其他计算进程。驱动脚本最多等待 10 分钟；不要在同机存在其他负载时强行开始。

### 3.2 路径和提交

```bash
ROOT=/mnt/b300-shared/home/gjy/sglang_huge
REPO=$ROOT/.runtime/moe_mhc_v37_worktree
RUNTIME=/mnt/b300-shared/home/gjy/data/agent4kernel/.runtime/b300
MODEL=/mnt/b300-shared/models/DeepSeek-V4-Flash
OVERLAY=$ROOT/.runtime/sgl_kernel_flashmla_tp4_peer_q_prefetch_64_overlay_v48c
STATIC_MAP=$ROOT/.runtime/dsv4_req128_layer42_swap5_map_v70j.pt
TOOLS=$ROOT/.runtime/dsv4_stability_tools_20260810
```

固定版本：

- 工作树 HEAD：`a60a1da30f7d8ae26fa2a6936424d4031a489214`；
- 实现父提交：`20148a8c44e9d28cbe3070e009213e5712556337`；
- 分支：`dsv4_huge_eager_req16_req128_v70k_moe_barrier_work_20260810`；
- Python：3.12.13。

HEAD 是最终证据报告提交，实际 Huge 运行时实现位于其父提交。复现前要求 `git status --short` 为空；不要从另一个开发工作树临时拼入未提交文件。

### 3.3 SHA256

| 工件 | SHA256 |
|---|---|
| `flashmla_ops.abi3.so` | `f82d8cc6e80cdf73d318766010fbd2a287651aa5bf3d3a342b3b749d36473c71` |
| `dsv4_req128_layer42_swap5_map_v70j.pt` | `1548a42f7664ffd6c4659272d53c7a552c7c4e085d31492875245941d7aa6c4c` |
| `one_batch_server_capture.py` | `6d7799ea92f4e6af7d2b123465b190735519ed415f1e9d2f3c3458794f71c693` |
| `run_dsv4_stability_25.sh` | `e088c01b88ead03f2f33e894a086b363aedd2752847e6cf6d6ed0deebef9dd11` |
| `summarize_dsv4_stability_25.py` | `36f69487cfdb5d37c51902c9188d2d2e873a01eb33c837b084447a48b241f528` |
| `run_dsv4_greedy_output_25.sh` | `3ef7b00667e85d047435b041788a97717fc35d789e63f07229218c9201e1e7b6` |
| `run_dsv4_baseline_repeat25.sh` | `f149eb39f2ddec6616edcc83c4797d923988a7719cc258d12693972612571908` |
| `summarize_dsv4_greedy_output_25.py` | `4cd4cbbcb1bcab2d14a355fe10126a8ccbfaf0acd3cb3e4e411e2acd57a3ff3b` |
| `summarize_dsv4_baseline_repeat25.py` | `f8b159f6e4be12de61e8916cc482dc917e99b3440988e309fbd1e2ef4691bf39` |
| `run_dsv4_native_dp4_5.sh` | `e3bdd39ee52307b91a071f88ac9350b8c77e2987339dc833c0d712a7ec90ea89` |
| `summarize_dsv4_native_dp4_5.py` | `0457b47886fdffb3f2d3c917487dc17fb58187d4c5f6805ae5fc6f208a4ca05f` |

说明：历史正式性能目录的 manifest 记录的是当时版本的 capture helper，SHA256 为 `acf76de1003631f378cc1f4d7199aa6b1f8a722d747f3525f20212669e10c415`。之后 helper 只增加了输入哈希、按 case 重置 seed 和 Req128 唯一 suffix 等复现控制；计时边界没有改变。上表列出的是当前推荐复现入口，历史原始数据仍保留其原 manifest 和校验和，不应覆盖。

在主机上执行：

```bash
git -C "$REPO" rev-parse HEAD
git -C "$REPO" status --short
sha256sum \
  "$OVERLAY/sgl_kernel/flashmla_ops.abi3.so" \
  "$STATIC_MAP" \
  "$TOOLS/one_batch_server_capture.py" \
  "$TOOLS/run_dsv4_stability_25.sh" \
  "$TOOLS/summarize_dsv4_stability_25.py"
nvidia-smi -L
nvidia-smi topo -m
```

任一核心二进制、静态 map 或源代码提交不一致时，结果应标为“近似复现”，不能与参考值作严格回归判定。

## 4. Native 与 Huge 的推理方式

### 4.1 Native baseline

Native 使用：

```text
--dsv4-worker-backend native
--attention-backend dsv4
--moe-runner-backend flashinfer_mxfp4
```

请求由通用 SGLang TP Worker 和 ModelRunner 调度。`DeepseekV4DecoderLayer` 进入原生 layer forward，按现有算子边界依次组织 normalization、attention/indexer、output projection、mHC、MoE 和必要的 TP/EP 通信。Attention backend 仍是 DSV4 专用实现，但整层的 Python/Host 调度、元数据整理和各算子 launch 保持 baseline 语义。

Native 必须清除全部 Huge 专用环境变量，也不加载 Req128 静态 expert map：

```bash
unset SGLANG_DSV4_HUGE_TP4_TOKEN_SHARD_ATTN
unset SGLANG_DSV4_HUGE_TP4_LOCAL_WOB
unset SGLANG_DSV4_HUGE_TP4_LOCAL_WOB_DIRECT_GATHER
unset SGLANG_DSV4_HUGE_TP4_SYMM_WOB_A2A
unset SGLANG_DSV4_HUGE_TP4_DIRECT_PUSH_WOB
unset SGLANG_DSV4_STATIC_EXPERT_MAP
```

### 4.2 Huge whole-layer 路径

Huge 使用：

```text
--dsv4-worker-backend huge_kernel
```

该选项显式创建：

- `Dsv4HugeKernelTpModelWorker`；
- `Dsv4HugeKernelModelRunner`；
- `Dsv4HugeKernelWholeLayerRunner`；
- 每层预绑定的 whole-layer executor/handle/workspace。

ModelRunner 在模型权重、KV pool 和 attention backend 就绪后，为 43 层一次性绑定资源。每个 ForwardBatch 只构造一次 GPU descriptor，随后由各层复用。`DeepseekV4DecoderLayer.forward` 是整层分发边界；Huge 不捕获异常后回落 Native，非法 shape 或 kernel 错误会直接报出。

模型的压缩率是逐层属性，不是全模型单一值：

```text
43 layers = 2×C0 + 21×C4 + 20×C128
pattern   = (0, 0) + (4, 128) × 20 + (4,)
```

Huge 将 C4 indexer、C4 sparse attention、C0/C128 dense/compressed attention、WO_A/WO_B、mHC 边界、量化和布局处理放进统一的整层执行/资源管理域，并尽量将控制与中间状态留在 GPU。Tensor Core GEMM、FlashMLA、MoE 和 NCCL/EP 通信仍存在必要的物理 kernel/通信边界，因此 “whole layer” 表示一个对上层暴露的执行边界，不表示 43 层或单层最终只有一个 CUDA kernel。

固定 Huge 环境变量：

```bash
export SGLANG_DSV4_HUGE_TP4_TOKEN_SHARD_ATTN=1
export SGLANG_DSV4_HUGE_TP4_LOCAL_WOB=1
export SGLANG_DSV4_HUGE_TP4_LOCAL_WOB_DIRECT_GATHER=1
unset SGLANG_DSV4_HUGE_TP4_SYMM_WOB_A2A
unset SGLANG_DSV4_HUGE_TP4_DIRECT_PUSH_WOB
```

Req16 使用 v70h identity expert placement。Req128 额外使用 v70j 的 layer42 five-swap static map：

```text
(119,238), (18,98), (14,74), (7,195), (25,176)
```

对应参数：

```bash
--init-expert-location "$STATIC_MAP" --ep-dispatch-algorithm static
```

不得给 Native 加上该参数，也不得给 Req16 Huge 加该 map，否则比较的就不是本报告定义的最佳版本。

### 4.3 关键代码入口

相对 `$REPO` 的主要入口如下：

| 作用 | 文件 |
|---|---|
| 命令行参数 | `python/sglang/srt/server_args.py` |
| Worker/ModelRunner factory | `python/sglang/srt/model_executor/model_runner_factory.py` |
| Huge TP Worker | `python/sglang/srt/managers/dsv4_huge_kernel_tp_worker.py` |
| Huge ModelRunner | `python/sglang/srt/model_executor/dsv4_huge_kernel_model_runner.py` |
| Whole-layer runner | `python/sglang/srt/model_executor/dsv4_huge_kernel_whole_layer_runner.py` |
| Decoder layer 分发 | `python/sglang/srt/models/deepseek_v4.py` |
| Whole-layer runtime | `python/sglang/srt/models/dsv4_whole_layer_runtime.py` |
| DSV4 attention backend | `python/sglang/srt/layers/attention/deepseek_v4_backend.py` |
| C4 indexer | `python/sglang/srt/layers/attention/dsv4/indexer.py` |
| Sparse prefill | `python/sglang/srt/layers/attention/dsv4/sparse_prefill_utils.py` |
| JIT/CUDA 接口 | `python/sglang/jit_kernel/dsv4/e2e.py`、`clustered_mqa_logits.py` |

## 5. Workload 的精确定义

所有长度都是“每个请求”的语义，不是 batch 汇总值：

| 参数 | Req16 | Req128 |
|---|---:|---:|
| 请求数 | 16 | 128 |
| 每请求 `input_len` | 20480 | 20480 |
| 每请求 cache hit rate | 0.8 | 0.8 |
| 每请求 cached tokens | 16384 | 16384 |
| 每请求 new tokens | 4096 | 4096 |
| 每请求 output tokens | 1 | 1 |
| batch 汇总 cached | 262144 | 2097152 |
| batch 汇总 new / 增量 M | 65536 | 524288 |
| `max_prefill_tokens` | 65536 | 131072 |
| `max_total_tokens` | 331776 | 2654208 |
| timeout | 2400 s | 3600 s |

共同参数：

- `context-length=73728`；
- `page-size=256`；
- `swa-full-tokens-ratio=0.5`；
- `output_len=1`；
- random-id dataset，`seed=42`；
- batch 内共享 cached prefix；
- Eager，Prefill/Decode CUDA Graph 均关闭；
- overlap schedule 关闭；
- `temperature=0`。

Req16 的测量请求是一个 M=65536 wave，服务日志应出现：

```text
#new-seq: 16 ... #new-token: 65536 ... #cached-token: 262144
```

Req128 的 128 个请求由调度器拆成四个 Req32 wave，每个 wave 的 M=131072，日志至少四次出现：

```text
#new-seq: 32 ... #new-token: 131072 ... #cached-token: 524288
```

Req128 helper 会让 128 个请求的第一个 uncached suffix token 互不相同。这不改变每请求 16384 cached + 4096 new 的语义；它用于阻止 radix cache 把随机 suffix 合并后产生 M=127232 等非严格 shape。Huge 没有 fallback，若实际 M 不在支持矩阵内，正确行为是立即报错。

## 6. 运行前准备

登录并加载固定环境：

```bash
ssh B300-M3

ROOT=/mnt/b300-shared/home/gjy/sglang_huge
REPO=$ROOT/.runtime/moe_mhc_v37_worktree
RUNTIME=/mnt/b300-shared/home/gjy/data/agent4kernel/.runtime/b300
MODEL=/mnt/b300-shared/models/DeepSeek-V4-Flash
OVERLAY=$ROOT/.runtime/sgl_kernel_flashmla_tp4_peer_q_prefetch_64_overlay_v48c
STATIC_MAP=$ROOT/.runtime/dsv4_req128_layer42_swap5_map_v70j.pt
TOOLS=$ROOT/.runtime/dsv4_stability_tools_20260810
CACHE_DIR=$ROOT/.runtime/b300_smoke

source "$RUNTIME/env.sh"
export SGLANG_KDA_ROOT="$REPO"
export PYTHONPATH="$OVERLAY:$REPO/python:/mnt/b300-shared/home/gjy/data/agent4kernel/llm_flops/src"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include/cccl"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DSV4_FP4_EXPERTS=1
export TORCH_EXTENSIONS_DIR="$CACHE_DIR/torch_extensions"
export XDG_CACHE_HOME="$CACHE_DIR/xdg"
export TRITON_CACHE_DIR="$CACHE_DIR/triton"

mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"
nvidia-smi --id=0,1,2,3 --query-compute-apps=pid,process_name,used_memory --format=csv
```

如果输出仍有其他作业 PID，应等待或换到已预约的 GPU；不能终止不属于本实验的进程。

## 7. 25 次端到端性能复现

### 7.1 推荐的一键入口

当前固定驱动会自动完成八个 server session、检查 shape 日志、生成统计和校验和：

```bash
RUN_ID=repro_$(date -u +%Y%m%dT%H%M%SZ) \
bash "$TOOLS/run_dsv4_stability_25.sh"
```

运行顺序固定为：

1. Req16 Native A13；
2. Req16 Huge A13；
3. Req128 Native A13；
4. Req128 Huge A13；
5. Req16 Huge B12；
6. Req16 Native B12；
7. Req128 Huge B12；
8. Req128 Native B12。

每个 backend/case 合并 A13+B12 得到 25 个样本。第二窗口反转后端顺序，用于削弱单方向的温度、时钟和时间漂移。一个 session 内模型只加载一次，13 或 12 个测量 batch 连续执行；不同 backend 使用独立 server session，避免状态串扰。

脚本最终打印 `RUN_DIR=...`。目录中至少应有：

```text
manifest.txt
driver.log
req16_native_A13.jsonl   req16_native_B12.jsonl
req16_huge_A13.jsonl     req16_huge_B12.jsonl
req128_native_A13.jsonl  req128_native_B12.jsonl
req128_huge_A13.jsonl    req128_huge_B12.jsonl
samples.csv
summary.json
summary.md
SHA256SUMS
```

不要复用已有 `RUN_ID` 覆盖历史目录。脚本只会跳过已经完整的 block；不完整的已有 block 会直接报错。

### 7.2 展开的核心命令

驱动对四种组合都使用以下公共参数；`BACKEND`、`BATCH`、`MAX_TOTAL`、`MAX_PREFILL`、`TIMEOUT` 和 expert map 按第 5 节替换：

```bash
"$RUNTIME/venv/bin/python" "$TOOLS/one_batch_server_capture.py" \
  --model-path "$MODEL" --trust-remote-code \
  --tp-size 4 --ep-size 4 \
  --attention-backend dsv4 \
  --moe-runner-backend flashinfer_mxfp4 \
  --disable-flashinfer-autotune \
  --dsv4-worker-backend "$BACKEND" \
  $EXPERT_ARGS \
  --context-length 73728 \
  --max-total-tokens "$MAX_TOTAL" \
  --max-running-requests "$BATCH" \
  --max-prefill-tokens "$MAX_PREFILL" \
  --mem-fraction-static 0.75 \
  --page-size 256 \
  --swa-full-tokens-ratio 0.5 \
  --chunked-prefill-size "$MAX_PREFILL" \
  --cuda-graph-backend-decode disabled \
  --cuda-graph-backend-prefill disabled \
  --skip-server-warmup --skip-warmup \
  --disable-overlap-schedule \
  --enable-metrics --random-seed 42 \
  --watchdog-timeout "$TIMEOUT" \
  --request-timeout "$TIMEOUT" \
  --batch-size "$BATCH" \
  --input-len 20480 --output-len 1 \
  --temperature 0 \
  --dataset-name random-ids \
  --cache-hit-rate 0.8 --seed 42 \
  --share-cached-prefix-across-batch \
  --warmup-cached-prefill-shape \
  --no-append-to-github-summary \
  --result-filename "$RESULT_JSONL"
```

正式脚本会把 `--batch-size` 重复 13 次或 12 次，不能只运行一次后复制结果。

FlashInfer workspace 也属于路径配置的一部分：

| Case/backend | `FLASHINFER_WORKSPACE_BASE` |
|---|---|
| Native | `$ROOT/.runtime/b300_req16_native_user/flashinfer` |
| Req16 Huge | `$ROOT/.runtime/b300_req16_user/flashinfer` |
| Req128 Huge | `$ROOT/.runtime/b300_req128_user/flashinfer` |

### 7.3 必须检查的日志

每条正式样本前应有类似标记：

```text
SGLANG_BENCH_MEASURED_REQUEST_BEGIN {"batch_size": 16, "cached_tokens_per_request": 16384, "input_len": 20480, "new_tokens_per_request": 4096, "output_len": 1}
```

或 Req128 的 `batch_size: 128`。同时确认：

- server 日志显示 `cuda graph: False`；
- backend 与当前 session 一致；
- Req16 每条样本至少有一个精确 wave marker；
- Req128 每条样本至少有四个精确 wave marker；
- JSONL 行数分别等于 13 或 12；
- 没有 fallback、OOM、watchdog、unsupported M、NCCL error 或进程重启。

exact-shape warmup 会在正式请求前产生额外 prefill 行，所以不能简单把所有 `#new-token` 行都当成样本。样本数以 JSONL 行数和 `SGLANG_BENCH_MEASURED_REQUEST_BEGIN` 为准。

### 7.4 Native attention-DP4 五次补充基线

若要复现 Native 开启 attention DP4 的补充数据，执行：

```bash
RUN_ID=repro_native_dp4_$(date -u +%Y%m%dT%H%M%SZ) \
bash "$TOOLS/run_dsv4_native_dp4_5.sh"
```

该脚本只改变 Native 并行参数：

```text
--dsv4-worker-backend native
--tp-size 4 --ep-size 4
--dp-size 4 --enable-dp-attention
```

其余 workload、模型、GPU 0–3、Eager/Graph 配置、`temperature=0` 和 `last_ttft` 边界与正式 baseline 相同。`dp_size=4` 在这里表示同一组四卡上的 attention DP4/attention-TP1，FFN 仍为 TP4，不表示 TP4×DP4 使用 16 卡。

参考五次结果：

| Case | Raw TTFT ms | Median | Mean | CV | 增量吞吐 |
|---|---|---:|---:|---:|---:|
| Req16 | 700.9, 697.4, 695.3, 667.7, 680.6 | **695.3 ms** | 688.4 ms | 2.021% | 94,256 token/s |
| Req128 | 4432.1, 4519.6, 4462.3, 4445.0, 4559.4 | **4462.3 ms** | 4483.7 ms | 1.203% | 117,493 token/s |

与其他路径对照：

| Case | Native 无 DP | Native DP4 | Huge | 结论 |
|---|---:|---:|---:|---|
| Req16 | 1027.9 ms | 695.3 ms | 679.4 ms | DP4 比无 DP 快 1.478×；Huge 比 DP4 快 1.023× |
| Req128 | 8302.5 ms | 4462.3 ms | 5454.8 ms | DP4 比无 DP 快 1.861×；DP4 比 Huge 快 1.222× |

DP4 日志中每个 rank 的 `max_running_requests` 应为 Req16=4、Req128=32；本地 `chunked_prefill_size` 分别为 16384 和 32768。全局请求数和每请求 4096 new 不变，但 attention/KV 工作被四个 rank 分片，所以不要再用无 DP 路径的单个 M=65536 或四个 M=131072 日志模板验证 DP4。

首次运行可能在 warmup 中触发 FlashInfer SM103 `fused_moe_trtllm` specialization 的 CICC/PTXAS 编译，单个大文件可能需要约十分钟。当前驱动让 Req16/Req128 共享 `$ROOT/.runtime/b300_native_dp4_user/flashinfer`，避免编译两遍；该编译发生在 `tic` 之前，不计入 TTFT。只有看到 JSONL 中五条 `last_ttft` 才表示正式样本完成。

该补充仅有 N=5 且不是和 Huge 同窗口交替运行。Req128 的差距可以作为明确的方向性结果；若把 DP4 作为新的正式 baseline，应再执行 25 次 A13/B12 反序 A/B，并采集 DP4 四 rank Nsys 做通信和 attention 归因。

## 8. 比较与计时方法

### 8.1 `last_ttft` 的边界

客户端先完成以下工作：

1. 构造随机 token ID 输入；
2. 构建共享 prefix cache；
3. 发出与正式 M 相同的 warmup；
4. 查询测量前 metrics；
5. 打印 `SGLANG_BENCH_MEASURED_REQUEST_BEGIN`。

然后在发起正式 streaming HTTP POST 前立即执行：

```python
tic = time.perf_counter()
```

客户端读取 streaming response。每收到一个请求的首 token 就更新当前 TTFT；当 batch 中最后一个请求收到首 token 时，最终的：

```python
last_ttft = time.perf_counter() - tic
```

即本报告主指标。因为 `output_len=1`，它近似代表这一整个增量 Prefill batch 的端到端完成时间。HTTP 返回已经形成 GPU 输出，因此不需要在客户端额外调用 `torch.cuda.synchronize()`。

计入 `last_ttft` 的内容包括：请求传输与调度、ForwardBatch 构造、43 层模型执行、GPU kernel、TP/EP 通信、首 token 采样和首 token response 返回。明确不计入：服务进程启动、权重加载、JIT/extension 构建、prefix cache 构建和 exact-shape warmup。

### 8.2 吞吐与加速比

报告的增量吞吐只计算每请求新增的 4096 token：

```text
incremental_tok_per_s = batch_size × 4096 / last_ttft_seconds
```

不要使用 benchmark 原生打印的 `input_throughput = batch_size × 20480 / TTFT` 作为本报告吞吐；后者把 16384 cached token 也算入分子，会把绝对值放大 5 倍。

主加速比：

```text
speedup = median(Native last_ttft) / median(Huge last_ttft)
```

补充统计：

- mean、sample standard deviation、CV；
- P5/P10/P50/P90/P95，使用线性插值 percentile；
- ordinal paired speedup `Native[i] / Huge[i]`；
- Huge 胜出次数；
- 20,000 次 paired bootstrap 的 median-ratio 95% CI，固定 bootstrap seed `20260810`；
- A13 与 B12 各自的 median ratio，用于观察时间漂移。

ordinal pairing 表示使用相同 block、相同序号和当前 helper 的相同输入 seed；它不是把不同温度或任意两次样本强行配对。

### 8.3 为什么不用 profiler 数字替代 TTFT

Nsys/Ncu 会增加 tracing、replay 和 serialization 开销；Ncu `set full` 更不适合给端到端延迟定标。它们用于解释 kernel 数量、CUDA API 同步、GPU idle gap、内存/算力瓶颈和通信占比，正式加速比必须来自无 profiler 的 HTTP 端到端运行。

## 9. Native/Huge 正确性复现

### 9.1 25 组相同输入比较

执行：

```bash
RUN_ID=repro_greedy_$(date -u +%Y%m%dT%H%M%SZ) \
bash "$TOOLS/run_dsv4_greedy_output_25.sh"
```

该脚本对 Req16/Req128 分别运行 Native 25 次和 Huge 25 次，显式使用：

```text
temperature=0
return_logprob=true
input_seed=42+i, i=0..24
```

每条 JSONL 都保存完整输入 batch 的 SHA256、输出 token ID 向量和每个请求实际选中 token 的 logprob。只有 Native/Huge 对应样本的输入 SHA256 完全相同，才允许做误差比较。Req128 继续使用唯一首 suffix token，保证四个严格 M=131072 wave。

参考结果：

| Case | 输入 hash | Token 元素一致率 | Token-ID 全局 cosine | Logprob MAE | Logprob RMSE | Logprob cosine |
|---|---:|---:|---:|---:|---:|---:|
| Req16 | 25/25 | 90.000% | 0.983776602 | 0.129068 | 0.207962 | 0.999255020 |
| Req128 | 25/25 | 88.875% | 0.997114789 | 0.120635 | 0.197678 | 0.999322923 |

Token ID 是离散类别标签，ID 之间的数值距离没有连续语义。Token-ID 的 L1、RMSE 和 cosine 只为满足向量误差记录，不能取代 exact match。selected-token logprob 是模型最终被选中 token 的对数概率，不是完整词表 logits 向量；其连续值 MAE/RMSE/cosine 更适合观察两条路径的置信度偏移，但也不能证明完整分布完全一致。

### 9.2 Native 自重复噪声底限

执行五组输入、两轮连续 Native：

```bash
RUN_ID=repro_native_repeat5_$(date -u +%Y%m%dT%H%M%SZ) \
bash "$TOOLS/run_dsv4_baseline_repeat25.sh"
```

helper 实际发出 10 个 batch：前 5 个 seed 为 42–46，后 5 个用 `--input-seed-cycle 5` 再次复用同样 seed。两轮在同一个 Native server 中连续执行。

参考结果：

| Case | 输入 hash | Token 元素一致率 | Token-ID cosine | Logprob MAE | Logprob RMSE | Logprob cosine |
|---|---:|---:|---:|---:|---:|---:|
| Req16 | 5/5 | 90.000% | 0.844091338 | 0.128280 | 0.214392 | 0.999220988 |
| Req128 | 5/5 | 90.625% | 0.986769013 | 0.117245 | 0.189388 | 0.999396141 |

这说明 FP8、MoE/通信归约和低 margin top-1 在 Native 自身也会产生约 9%–10% 的首 token 翻转。Huge 的精度验收采用相对 Native 自重复噪声底限，而不是要求 100% token exact。

### 9.3 正确性判据

每个 case 必须同时满足：

- Native/Huge 输入 SHA256 逐样本一致；
- selected-token logprob cosine ≥ 0.999；
- Huge 的 logprob MAE 和 RMSE 均不超过 Native 自重复值的 1.1 倍；
- Huge 的 token mismatch rate 相对 Native 自重复增加不超过 2 个百分点；
- 没有 fallback、unsupported shape 或丢失 response index。

参考对照：

| Case | 指标 | Native→Native | Native→Huge | 相对变化 | 结果 |
|---|---|---:|---:|---:|---:|
| Req16 | Token mismatch | 10.000% | 10.000% | +0.00 pp | 通过 |
| Req16 | Logprob MAE | 0.128280 | 0.129068 | 1.006× | 通过 |
| Req16 | Logprob RMSE | 0.214392 | 0.207962 | 0.970× | 通过 |
| Req16 | Logprob cosine | 0.999221 | 0.999255 | +0.000034 | 通过 |
| Req128 | Token mismatch | 9.375% | 11.125% | +1.75 pp | 通过 |
| Req128 | Logprob MAE | 0.117245 | 0.120635 | 1.029× | 通过 |
| Req128 | Logprob RMSE | 0.189388 | 0.197678 | 1.044× | 通过 |
| Req128 | Logprob cosine | 0.999396 | 0.999323 | -0.000073 | 通过 |

## 10. 结果判定顺序

建议按以下顺序验收，避免在 workload 已经错误时讨论性能：

1. 核对 commit、dirty status、SO/map/helper SHA256；
2. 核对 GPU 0–3 空闲、GPU 型号、拓扑和 driver；
3. 核对 Native/Huge backend 选择及 Huge 环境变量；
4. 核对每请求 16384 cached + 4096 new；
5. 核对 Req16 的 M=65536 和 Req128 的 4×M=131072；
6. 核对 `cuda graph: False`；
7. 核对每个 backend/case 恰好 25 条 JSONL；
8. 再比较 TTFT、CV、paired wins 和 bootstrap CI；
9. 单独运行正确性脚本，先比较输入 SHA256，再比较 token/logprob；
10. 与 Native 自重复底限作相对精度判定。

## 11. 期望输出示例

性能 summary 中应出现接近以下内容：

```text
Req16 Native median ~= 1028 ms
Req16 Huge   median ~=  679 ms
Req16 speedup        ~= 1.51x

Req128 Native median ~= 8303 ms
Req128 Huge   median ~= 5455 ms
Req128 speedup        ~= 1.52x
```

正确性 summary 中至少应确认：

```text
input_hash_match = 25/25
selected_token_logprob_cosine >= 0.999
relative_accuracy = pass
```

如果 `input_hash_match` 不是满配，任何 token/logprob 误差统计都应作废并重跑。

## 12. 常见失败与定位

| 现象 | 优先检查 |
|---|---|
| Req128 Huge 报 unsupported M | 是否启用当前 capture helper 的 unique suffix；是否真的得到 4×M=131072；radix suffix 是否被合并 |
| Huge 性能接近 Native | `--dsv4-worker-backend` 是否为 `huge_kernel`；三个 Huge env 是否为 1；是否误启用 CUDA Graph 或 overlap |
| Req128 Huge 退化明显 | 是否加载 v70j static map；是否有 `--ep-dispatch-algorithm static`；map SHA 是否一致 |
| Req16 Huge 退化 | 是否错误加载 Req128 static map；FlashInfer workspace 是否串用；GPU 是否存在其他进程 |
| Native 异常变快或 AllReduce 很少 | 确认 server 没有提前结束、丢 wave、少请求或 cache 语义改变；检查 measured marker 和 JSONL 行数 |
| TTFT 首样本极慢 | exact-shape warmup 是否开启；JIT/cache 目录是否改变；是否把启动阶段误计入 |
| DP4 warmup 长时间 GPU 0% | 用进程树检查 Ninja/NVCC/CICC/PTXAS；首次 SM103 FlashInfer specialization 可在 CPU 编译约十分钟，不应计入 TTFT |
| Req128 Huge CV 高 | 查看慢样本是否集中在一个窗口；核对温度、功耗、GPU idle、NCCL/EP 抖动和后台作业 |
| token mismatch 突然升高 | 先比较输入 SHA；再比较 Native self-repeat；检查 map、overlay、seed 和 unique suffix |
| 服务日志打印 temperature=1 | 这是服务端默认配置提示；核对客户端命令显式 `--temperature 0` 和请求 payload，不要仅依据启动日志 |
| 结果目录中 wave 行数多于样本 | warmup 会产生额外 wave；以 measured marker 与 JSONL 数为准 |

只有在无 profiler 的正式复现失败后，才建议追加 Nsys/Ncu 定位。Profiler 运行必须另建目录，不能覆盖正式 JSONL 或将 profiler 时间混入统计。

## 13. 需要归档的复现包

每次复现结束至少保存：

- `manifest.txt`：commit、git status、GPU 拓扑、工件 SHA；
- 全部 Native/Huge `.log` 和 `.jsonl`；
- `samples.csv`、`summary.json`、`summary.md`；
- `gpu_before/after*.csv`；
- `SHA256SUMS`；
- 运行开始/结束时间、主机名和 GPU 编号；
- 若失败，保留完整 traceback 和第一个错误前后的 wave marker。

使用以下命令验证归档未损坏：

```bash
cd "$RUN_DIR"
sha256sum -c SHA256SUMS
```

不要删除或改写参考目录：

```text
/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_stability_25_final_20260810_01
/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_greedy_output_25_final_20260810_03
/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_baseline_repeat5_final_20260811_01
/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_native_dp4_5_final_20260811_01
```

## 14. 本地参考证据

- 性能原始数据与统计：[b300_stability_25_final_20260810_01](D:/work/agent4kernel/reports/b300_stability_25_final_20260810_01)
- Native/Huge 正确性数据：[b300_greedy_output_25_final_20260810_03](D:/work/agent4kernel/reports/b300_greedy_output_25_final_20260810_03)
- Native 自重复数据：[b300_baseline_repeat5_final_20260811_01](D:/work/agent4kernel/reports/b300_baseline_repeat5_final_20260811_01)
- Native attention-DP4 五次数据：[b300_native_dp4_5_final_20260811_01](D:/work/agent4kernel/reports/b300_native_dp4_5_final_20260811_01)
- 25 次稳定性与精度验收报告：[dsv4-native-huge-stability-25-final.md](D:/work/agent4kernel/reports/dsv4-native-huge-stability-25-final.md)
- 全部端到端优化总结：[dsv4-huge-b300-end-to-end-optimization-report.md](D:/work/agent4kernel/reports/dsv4-huge-b300-end-to-end-optimization-report.md)
- 性能复现驱动：[run_dsv4_stability_25.sh](D:/work/agent4kernel/reports/run_dsv4_stability_25.sh)
- 性能统计脚本：[summarize_dsv4_stability_25.py](D:/work/agent4kernel/reports/summarize_dsv4_stability_25.py)
- 正确性复现驱动：[run_dsv4_greedy_output_25.sh](D:/work/agent4kernel/reports/run_dsv4_greedy_output_25.sh)
- Native 自重复驱动：[run_dsv4_baseline_repeat25.sh](D:/work/agent4kernel/reports/run_dsv4_baseline_repeat25.sh)
- Native attention-DP4 五次驱动：[run_dsv4_native_dp4_5.sh](D:/work/agent4kernel/reports/run_dsv4_native_dp4_5.sh)
- Native attention-DP4 汇总脚本：[summarize_dsv4_native_dp4_5.py](D:/work/agent4kernel/reports/summarize_dsv4_native_dp4_5.py)
