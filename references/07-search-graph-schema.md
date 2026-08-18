# 轻量搜索记录格式

本格式只帮助记录“想试什么、实际改了什么、结果在哪里、得到什么结论”。它不是优化调度器、状态机或晋级策略。候选数量、阶段顺序、正确性门槛、性能轮数、是否采集 profiler，以及版本接受条件均由用户为当前项目定义。

## 初始化

在 Skill 根目录运行：

```text
<python> scripts/init_optimization_workspace.py /path/to/run \
  --project-id glm52-decode \
  --created-at 2026-08-18T12:00:00Z
```

目的目录必须不存在。初始化器先在同级临时目录生成和检查文件，再原子移动到目的目录；不会覆盖已有实验。

```text
<run>/
├── baseline/
│   ├── baseline-config.yaml
│   └── logs/
├── search/
│   ├── search-graph.yaml
│   └── snapshots/
├── candidates/<candidate-id>/
│   ├── candidate-report.md
│   └── profiles/
│       ├── nsys/<capture-id>/
│       └── ncu/<capture-id>/
├── versions/<version-id>/version-manifest.yaml
├── results/<version-id>/
└── experience/<version-id>/experience.md
```

这是一种建议目录布局。初始化器只创建已知的 baseline、search、初始 version/result 文件和轻量根目录；在真实的 candidate、capture 或后续 version 出现前，不生成占位子目录。

`candidates/` 是实验记录和证据索引，不是实现源码副本。可从 `assets/candidate-report.template.md` 开始，在 `candidate-report.md` 中记录 commit、branch、patch、worktree 或 build identity；实际代码仍留在正常开发目录。NSys/NCU 证据放在产生它的 candidate 下，使 report 能直接链接到精确的 capture。

`experience/<version-id>/experience.md` 以被测实现版本为索引。可从 `assets/version-experience.template.md` 开始，列出构成该 version 的 candidate report，并链接对应的 `candidates/<candidate-id>/profiles/nsys/<capture-id>/` 或 `candidates/<candidate-id>/profiles/ncu/<capture-id>/` 证据。动态实验、二进制 profile 和日志放在运行目录中，不写进 Skill 的静态 `references/`。

## 搜索记录

`search/search-graph.yaml` 的模板字段如下：

- `schema_version`、`project_id`、`updated_at`：记录格式和项目标识。
- `baseline`：baseline 配置、版本 manifest、结果和 artifact 的相对路径。
- `stages`：可选的自由标签。模板给出 `boundary-localization` 和 `fused-operator-tuning` 两个例子，但可删除、重命名、重排、重复或扩展，也可以直接从任意阶段开始。
- `rounds`：实验记录列表。可以为空，也可以按项目需要添加任意数量的 round。
- `candidates`：某个 round 下的想法列表。不规定数量；草拟 round 可以为空，单候选或多候选都有效。

候选模板提供以下轻量字段：

- `id`、`title`、`hypothesis`；
- 可选 `report`，指向 `candidates/<candidate-id>/candidate-report.md`；
- 可选 `implementation_order`，用于需要时记录实际实施顺序；
- `changes`；
- `validation_plan`，填写用户为当前实验批准的验证方式；
- 自由文本 `state`；
- `result.metrics`、`result.artifacts` 和 `result.conclusion`；`result.artifacts` 可链接 candidate 子目录内的精确 capture；
- 可选 `result.experience`，指向 `experience/<version-id>/experience.md`；
- `notes`。

这些字段可以扩展。不要求唯一活跃候选、候选评分、时间额度、固定状态枚举、阶段祖先、阶段迁移、profile 证据或接受门槛。Validator 不根据结果替用户接受或拒绝版本。

如果记录了 `implementation_order`，其值需为非负整数且在当前搜索记录中唯一。这样可以复原实际顺序；不需要顺序时直接省略该字段。

## 验证协议由用户定义

Skill 只提供 baseline 和实验结果模板。开始测量前，应向用户确认并写入项目配置：

- 正确性比较对象、输入集、容差和通过条件；
- 性能 workload、warmup、轮数、统计量和噪声处理；
- 是否及何时采集 NSys、NCU 或其他证据；
- 接受、拒绝或继续迭代的判据。

不要把模板中的示例值当作默认要求，也不要让搜索图 Validator 代替这些项目决策。

## 安全 YAML 与基本检查

Validator 只做低成本的记录完整性检查：

- 两空格缩进，禁止 tab；
- 拒绝重复 key、alias、anchor、tag、merge key、block scalar 和多文档标记；
- 检查顶层基本类型；
- 检查 stage、round 和 candidate ID 不重复；
- 检查可选 `sequence`、`implementation_order` 的类型和唯一性；
- 只检查核心模板明确声明的路径位置：`baseline.config`、`baseline.manifest`、`baseline.results`、`baseline.artifacts`、`candidate.report`、`candidate.result.artifacts`、`candidate.result.experience`，以及 artifact mapping 中显式的 `path`；这些值必须是使用 `/` 的安全相对路径，不能包含绝对路径、驱动器号、反斜线或 `..`。

扩展字段完全自由。比如用户自定义的 `validation.results`、`validation.report` 或其他同名字段不会被猜测为文件路径，也不会触发路径或存在性检查。若扩展数据需要路径安全检查，应把路径登记到上述 artifact 位置，或由项目自己的 Validator 处理。

运行基本检查：

```text
<python> scripts/validate_search_graph.py \
  <run>/search/search-graph.yaml \
  --workspace-root <run>
```

只有确实希望同时检查记录中的文件已经存在时才加：

```text
--check-paths-exist
```

`--workspace-root` 本身不会强迫每个计划中的 artifact 已经生成。

## 可选的历史防误删检查

快照和 append-only 检查也是可选工具，不是强制工作流：

```text
<python> scripts/validate_search_graph.py \
  <run>/search/search-graph.yaml \
  --previous <run>/search/snapshots/previous.yaml
```

该模式只检查旧 round/candidate ID 没有被删除，以及显式 `history` 列表仍以前一版为前缀。其他字段允许修订；它不检查状态迁移、阶段顺序、候选选择或晋级策略。

## 建议的最小记录动作

实现一次实验时，保留候选 ID、源码指纹、对应版本、用户定义的验证结果、精确 profile 路径以及一句结论即可。将可复用结论写入对应 version 的 experience 文档，并反链 candidate report 和 capture。正收益和负收益都可按相同格式记录。是否继续、何时 profile、何时切换候选，由 Agent 结合用户协议和当前证据判断，而不是由此 schema 限制。
