# 冻结源报告索引

本目录是静态经验库的轻量证据层。文件从现有项目报告和 profiler 分析目录按内容复制，未改写原文；SHA-256用于确认复制内容。报告中的轮数、阈值、候选排序和 profiler 套餐只描述原项目，不是本 Skill 的默认协议。动态搜索状态、当前候选和每轮日志不得写入这里。

复制件为冻结的 provenance，原文中的绝对 Markdown 链接、主机名和 `/mnt`/`D:\work` 路径可能只在原实验环境可用，不属于 Skill 的可执行接口。导航请使用本索引中的相对链接；复用任何外部 artifact 前须按 `evidence-catalog.yaml` 的路径和 SHA 重新确认可访问性。

证据等级：A=严格同语义端点+正确性+matched profile；B=端点或profile较强但缺完整因果对照；C=micro/理论/计划；D=只用于诊断或不可比反例。等级评价的是文件对特定结论的支撑，不表示全文所有主张同等级。

## GLM-5.2 Decode

固定主 workload：8×B300、TP8/DP8/EP8、attention-DP、DeepEP low-latency、Req128、每请求100K input+1K output、每rank M16、Graph16、route `[16]×8`。

| 文件 | SHA-256 | 等级 | 用途与适用边界 |
|---|---|---:|---|
| [glm52-m16-optimization-progress.md](glm52-m16-optimization-progress.md) | `d5f21896f42ba6be248a3d2331142214c5ed619ae6ee1b047e9d05fe19a46c7b` | A/B | Native、Static、TopK N5与迭代总览；Static因果为A，TopK内部负例为B/C。只适用于exact-M16合同。 |
| [glm52-native-m16-nsys-analysis.md](glm52-native-m16-nsys-analysis.md) | `682d41fd08629c2bc87e65289dddb5ae5b7521fbbc4889f5881eac28d0722bff` | A | 8 rank×100 replay Native Graph/kernel/API/Host gap分析；学习sum、union、span和Graph外控制面。 |
| [glm52-native-m16-nsys-repro.sql](glm52-native-m16-nsys-repro.sql) | `146d549e5dd1178fcbb4e26290903524e5856832b9a23c9f79f4521b40f656c4` | A | 从NSys SQLite重放Graph/API统计的SQL；表名可能随NSys版本变化。 |
| [glm52-native-vs-static-nsys.json](glm52-native-vs-static-nsys.json) | `5627bc12cd0cdde447380f2aed7325a28de81d6d344dbd760bfd2b62b0b4df88` | A | Native→Static matched 100-replay差异，证明AllGather/D2H/sync删除，而Graph kernel没有变快。 |
| [glm52-static-vs-topk-nsys.json](glm52-static-vs-topk-nsys.json) | `5436ccb618d313c188e402d8e14a9b5c6434c51ab73309daa9a30451c1084b1e` | A/B | Static→fused TopK matched profile；结构缩短成立，端点未晋级。 |
| [glm52-deepep-profile-analysis.md](glm52-deepep-profile-analysis.md) | `424f9a5081ff01572dfbb4634fa30a30048042d26e8a590c0edfe74e523b5090` | B | Native/Static/TopK DeepEP invocation、rank-tail、overlap和grid128资源上界；只生成D96/D64/D48假设，不证明它们更快。 |
| [glm52-deepep-profile-repro.sql](glm52-deepep-profile-repro.sql) | `bb2f39a484c6b28df9d4f0b764d0c4577de6b9ae6fb895440d3d57c413ab9b3d` | B | DeepEP exact-replay和资源/overlap查询。 |
| [glm52-topk-internal-review.md](glm52-topk-internal-review.md) | `5216a5440b0838165f65c512ad9dfd542f13114f04388c9844c1ab149a2f3451` | B/C | M16/N256/K8 producer内部V1–V3设计、门禁和不应迁移的大TopK策略；后续实测结果见progress报告。 |

## DeepSeek V4 Flash / Attention-DP

主 workload 1：4×B300、TP4/EP4、Eager Prefill、每请求16384 cached+4096 new、Req16/Req128。主 workload 2：相同硬件与token语义，attention-DP4/attention-TP1。

| 文件 | SHA-256 | 等级 | 用途与适用边界 |
|---|---|---:|---|
| [dsv4-e2e-optimization-report.md](dsv4-e2e-optimization-report.md) | `f4e9f077f480ef4fa418ac04f01bc776e06ed5dc8733666228e4d2a0e9728b44` | A/B | 整层接入、v5–v70j里程碑、NSys/NCU正负证据和归因护栏；最终端点强，Native完整matched NSys缺失，因此总体原因不是全A。 |
| [dsv4-attention-dp4-progress.md](dsv4-attention-dp4-progress.md) | `ef8242ab5ddfa7b044e609a4c3cd3c224834d08ef7cf7189d7070aba3a52c0bc` | B | v76最佳和v77b–v77e物理融合/死锁负例；适用于Eager attention-DP4，不可外推Graph。 |
| [dsv4-evidence-manifest.md](dsv4-evidence-manifest.md) | `1c27f1f64735221636d03db3740383152f31bb463cc6ab1eb8d24439c0906bad` | A | 882 MiB外部归档、accepted commit/preset与可比性警告；大文件不随Skill复制。 |
| [dsv4-reproduction-guide.md](dsv4-reproduction-guide.md) | `acd3211cc471d4ea6ddd08e234bf50340df469d860934330bd80b10fec2b3bdc` | A/B | Native/Huge部署、请求语义、计时、正确性与复现流程。环境路径必须由用户重新配置。 |
| [dsv4-stability-25-report.md](dsv4-stability-25-report.md) | `e776a26f6283b734e30c4d5e48ab0025af84a254ab0de5febc45976ffb537a6f` | B | Req16/128 N25稳定性、baseline自重复和token/logprob讨论；输出向量有运行间随机性，不能把token-ID cosine当logits cosine。 |
| [dsv4-stability-25-summary.json](dsv4-stability-25-summary.json) | `a3a10298c67cf2646c1751fc1d5fa65d9f79a2ca8aa0cfb7ea3420068f109354` | B | N25原始汇总、bootstrap和输出token向量统计的机器可读版本。 |
| [dsv4-pro-decode-progress.md](dsv4-pro-decode-progress.md) | `acfeb9023354414868a9478e125c0d4bd99f9f0c880939ef86a3f3216491c4ad` | B/D | Req64 Decode候选与两类重要反例：未完成完整精度/steady profile不得晋级；Graph生命周期与cache污染可使采集无效。 |

## 通用理论与结构

| 文件 | SHA-256 | 等级 | 用途与适用边界 |
|---|---|---:|---|
| [boundary-expansion-ablation-cost-model.md](boundary-expansion-ablation-cost-model.md) | `7b381551c5de8f74aea218b798e9acbf0a606714e3c24d6245b12257ed4cc051` | B/C | 融合边界收益、2×2消融、progress/resource合同；公式是搜索工具，不替代测量。 |
| [fusion-benefit-sol-mfu-theory.md](fusion-benefit-sol-mfu-theory.md) | `97e9bb2b3c066d0ef0c09da5201db5898808d4ca7c2e99290179861926ad2d80` | B/C | 同语义闭合子图、SOL/MFU/有用利用率和incubation budget；含DSV4数值实例。 |
| [sglang-communication-control-example.md](sglang-communication-control-example.md) | `05d3753f3454bc5b2ccb604b092d1b959892cf0ec379469328c190d174d40373` | B/C | Native与Huge通信/控制链的源码级例子；版本特定，迁移前重新定位调用点。 |

## 未复制的大型证据

`.nsys-rep`、`.ncu-rep`和`.sqlite`通常为数十至数百MiB，未复制进Skill。它们的路径、SHA-256、workload和关键指标登记在上一级 `evidence-catalog.yaml` 的 `binary_artifacts`。若外部证据不可访问，不得把本目录中的摘要升级为更高等级；重新采集并更新动态项目证据，而非修改这份静态库以伪造可用性。

## 审计排除规则

已审计 `D:\work\agent4kernel\reports` 中的报告、阶段性summary、脚本、图像和重复run目录。未复制以下内容：大型profiler二进制；逐run日志/JSONL/CSV；可由汇总重建的重复N5 summary；PNG/SVG示意图；冻结/运行脚本；与本Skill正文高度重复的agent playbook；缺少明确workload或证据链的纯推演文档。排除不代表内容错误，只表示它不适合作为轻量、独立、可复用的静态源证据。
