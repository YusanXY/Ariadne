# Hardware and build identity

| Item | Frozen value |
|---|---|
| Host alias | `B300-M3` |
| Formal hostname | `gpu-b300sxm288g-10-24-0-47` |
| GPUs | 8 × NVIDIA B300 SXM6 AC |
| Architecture | SM103, 148 SM/GPU |
| Memory | 275040 MiB/GPU |
| Driver | 610.43.02 |
| NVCC | 13.3.73, build `cuda_13.3.r13.3/compiler.38244171_0` |
| Python | 3.12.13 |
| PyTorch | 2.11.0+cu130; torch CUDA 13.0 |
| SGLang worktree | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/glm52_decode_worktree` |
| SGLang branch | `develop_glm52_decode_throughput_yusan` |
| Native trace commit | `1cec0b2df79ddde81160be5d78a4ac6936f2257d` |
| DeepEP overlay | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/glm52_deepep_9af0_sm103_torch211_cu133` |

The accepted static-DP and TopK experiments ran from a dirty optimization worktree. Their immutable Git commits were not recorded in the frozen source reports, so the version manifests do not reuse the Native commit. Candidate artifacts, source snapshots, and profile SHA-256 values are the available identities.
