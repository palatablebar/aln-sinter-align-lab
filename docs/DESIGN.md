# 架构设计文档 (`aln_sinter_align`)

## 1. 工程背景与核心挑战

氮化铝（AlN）陶瓷热压烧结通常在 1800°C–1920°C 氮气保护与 20–45 MPa 单轴石墨压头载荷下进行。炉腔内石墨模具沿轴向堆叠多层坯体与氮化硼涂层垫片（spacer），工业采集链路存在五类典型数值与一致性风险：

1. **高基线温度相消风险**：测温样本集中在 `1850.0 ± 0.2°C` 或更高偏置传感器刻度上，直接展开平方和相减会损失大量有效数字并产生负方差。
2. **批切分与分片顺序漂移**：同一炉次采样按逐条流式、固定微批、全量合批、网络乱序到达或按多采集通道分片归约时，常规浮点累加顺序不同导致均值、方差与加压更新步长出现显著偏差。
3. **空层垫片与故障偶污染**：模具垫片层、断偶通道及哨兵值（如 `-999.0`、`9999.9`、`NaN`）若混入分母或均值累加，会直接扭曲真实轴向温差。
4. **未来窗口泄漏与迟到分片修订**：时钟抖动带来的未来温区采样若提前进入当前保温窗统计，会造成非因果泄漏；迟到分片撤回若直接覆盖而非可逆冲销，会破坏历史检查点一致性。
5. **极端漂移分值溢出与跨版本串扰**：异常晶粒长大引发局部热失控分值达到 `±1e3` 量级时，未平移指数归一会出现溢出或 `0/0`；曲线版本回滚时若未清空旧版本梯度累积缓冲，会产生跨版本状态污染。

## 2. 严格 DAG 模块分层

系统采用 7 个物理独立子包，所有跨模块调用仅经由各子包公开门面（`__init__.py`、`dto.py`、`facade.py`），禁止循环依赖：

```text
ram_stack_ingest
       │
       ▼
axial_delta_norm
       │
       ▼
sinter_tier_fold
       │
       ▼
furnace_ver_wal ──────────────┐
       │                      │
       ▼                      ▼
press_curve_step      grain_drift_fence
       │                      │
       └──────────┬───────────┘
                  ▼
         sinter_parity_bench
                  │
                  ▼
       coordinator -> (cli, http_api)
```

### 跨版本状态传播路径

`furnace_ver_wal` 维护权威 `SinterCurveVersion`（含目标保温温度、基准压力、步长系数、梯度裁剪范数、衰减率、温漂缩放温度与离群阈值），通过显式契约向三个下游模块传播：

- `press_curve_step`：读取激活版本的步长、范数上限与衰减系数，并在版本切换或回滚时触发累积器纪元重置。
- `grain_drift_fence`：读取激活版本的指数缩放温度与离群 Z 阈值，切换温层隔离判定标准与基线纪元。
- `sinter_parity_bench`：在故障重放中校验跨版本切换与回滚后的全链路数值一致性。

## 3. 关键数值与状态一致性机制

### 3.1 双组件高精度补偿算术与锚点平移

在 `axial_delta_norm` 与 `sinter_tier_fold` 中，对每层维护固定基线或动态重锚的偏移残差一阶和与二阶和，并以高位+低位双组件浮点对表示（有效精度超过 100 位二进制尾数）：

- 合并两个分片时，将双方平移至统一锚点 `min(anchor_a, anchor_b)` 后执行高精度残差合并，保证结合律与交换律。
- 撤回已提交分片时，在相同锚点坐标系下执行精确减法冲销，并在有效计数归零时恢复空桶初始态。
- 对空桶或零方差层（二阶中心矩小于数值容差），返回 `variance = 0.0`、`z_score = 0.0` 与退化标记，不触发除零异常或产生 `NaN`。

### 3.2 步长边界统一微批梯度更新

`press_curve_step` 将微批拆解为两阶段：
- `accumulate_micro_batch`：仅对有效非掩码层片执行高精度加权梯度累加与有效样本计数累计，不在微批内部执行均值除法或范数截断。
- `apply_accumulated_step`：在步长提交边界统一除以累计有效样本数、执行 L2 范数限幅与指数衰减调度并清空缓冲，从而保证任意微批切分与单次合批得到完全等价的压力设定值更新。

### 3.3 最大值平移稳定权重与离群隔离

`grain_drift_fence` 在计算各层异常晶粒长大风险权重时，先在有效层集合内提取最大原始得分 `s_max`，对每层计算 `exp((s_i - s_max) / scale_temp)` 并以补偿求和归一化，同时记录平移后的对数配分漂移指数。掩码层或空层恒得 `0.0` 权重；Z 偏差超过激活曲线阈值的层片被纳入 `isolated_tiers`，与常规压头反馈路径解耦。

### 3.4 SQLite WAL 事务乐观锁与幂等账本

`furnace_ver_wal` 启用 `PRAGMA journal_mode=WAL`，所有写操作均在 `BEGIN IMMEDIATE` 事务中完成：
- `sinter_versions` 维护激活标记与单调递增 `lock_rev`，任何切版或回滚必须提供匹配 `expected_lock_rev`。
- `ram_commits` 以 `commit_key` 为主键记录摘要与分片增量 JSON；相同键同摘要重放直接返回幂等命中，相同键不同摘要抛出冲突异常。
- `tier_checkpoints` 仅保存按 `(version_id, tier_id)` 聚合后的 O(T) 固定大小状态，不缓存 O(N^2) 历史明细，保障流式处理内存线性可控。

## 4. 第二阶段演进接口规划

当前 v1 版本全部测试与验收指标保持稳定，同时在数据结构与协调层预留以下三项第二阶段演进挂载点：

1. **动态异构微批打包对齐（Mixed Micro-Batch Packing，已落地）**：以 `ram_stack_ingest.dto.CellCoordinate=(furnace_id, segment_id)` 为隔离坐标，`AxialProbeSample.segment_id` 接受 `segment_id/segment_tag/sinter_segment/stage` 别名；`sinter_tier_fold` 新增 `CellFoldRegistry`（每 cell 一个 `AxialFoldEngine`）、带 `cell_key/furnace_id/segment_id` 的 `ShardFoldDelta` 与 `CellBundleDelta` 信封；`press_curve_step` 新增 `CellPressRegistry` 与可持久化的 `PressEpochState`，并提供 `apply_epoch_from_accumulators` 在步长边界按最终 cell 折叠状态与最终漂移判定一次性定压。`ram_stack_ingest.facade.AdaptivePackPlanner` 依据块大小、cell 数与近期 P95 时延在 `single_cell/mixed_pack/split_by_cell` 间决策：cell 键隔离保证混批数值安全（快路径单事务单 bundle），仅在护栏/反馈触发时按确定性派生 `commit_key` 分 cell 拆批。WAL 新增 `cell_checkpoints`、`cell_press_state` 两表与 `commit_cell_bundle/retract_cell_commit/load_cell_*` 方法，中断重启后从检查点重建全部 cell 折叠态与压力纪元。验收驱动见 `aln_sinter_align/mixed_scenario.py` 与 `tests/test_multi_furnace_alignment.py`。
2. **双版本影子回滚与灰度观测（Canary Dual-Version Shadow Rollback）**：在 `furnace_ver_wal` 的 `SinterCurveVersion` 与 `coordinator.py` 中预留 `parent_version_id` 与独立纪元检查点隔离能力，后续可扩展为线上激活版本与候选曲线版本并行对拍、按差异阈值自动回滚。
3. **自适应离群分片降权与增量对账快照（Adaptive Outlier Shard Downweighting）**：在 `grain_drift_fence` 的 `DriftFenceReport` 与 `tier_checkpoints` 之间预留分片级置信权重与增量快照摘要，后续可对高频抖动热电偶通道实施平滑降权并输出周期性增量对账报告。
