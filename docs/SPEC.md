# 接口与数值规约 (`aln_sinter_align`)

## 1. 数据模型与校验契约

### 1.1 轴向测温采样 (`AxialProbeSample`)

| 字段 | 类型 | 约束说明 |
| --- | --- | --- |
| `sample_id` | `str` | 非空采样唯一标识，参与规范排序主键 |
| `furnace_id` | `str` | 烧结炉编号（如 `HPF-01`） |
| `shard_id` | `str` | 采集分片或通道编号（如 `S0`..`S3`） |
| `tier_id` | `str` | 轴向模具层位编号（如 `T01`..`T08`） |
| `event_ts_ms` | `int` | 采样事件毫秒时间戳，用于因果水位过滤 |
| `temp_c` | `float` | 实测轴向温度（摄氏度或高偏置量测刻度） |
| `ref_temp_c` | `float` | 该层参考设定温度 |
| `ram_mpa` | `float` | 对应采样时刻石墨压头实测压力（MPa） |
| `density_ratio` | `float` | 实时致密度估算值（0.0–1.0） |
| `is_spacer_pad` | `bool` | 是否为空层垫片或填充占位记录 |
| `probe_status` | `str` | `OK` 为有效采样；`PAD`/`OPEN_TC`/`FAULT` 视为掩码屏蔽 |

### 1.2 掩码与因果水位规约

- 满足以下任一条件即标记 `active_mask = 0`（零贡献隔离）：`is_spacer_pad=True`、`probe_status != "OK"`、`temp_c` 非有限数（`NaN`/`Inf`）、`temp_c <= -273.15` 或 `temp_c >= 1e13`、`temp_c` 命中哨兵值 `9999.0` / `-999.0`。
- 因果水位拦截：凡 `event_ts_ms > watermark_ms` 的记录进入 `future_quarantined`，严禁参与当前批次均值、方差、梯度或漂移权重计算。
- 规范主键顺序：`(tier_id, event_ts_ms, sample_id, shard_id)`。

## 2. 数值不变量与容差门槛

| 验证项 | 验收门槛 |
| --- | --- |
| 逐条 / 微批 / 合批 / 乱序 / 多分片五态均值差 | `max_delta < 1e-12` |
| 五态层内方差与轴向温差偏差 | `max_delta < 1e-12` |
| 注入 30% 空层垫片与故障偶前后的统计偏差 | `max_delta == 0.0`（或 `< 1e-12`） |
| 高基线偏移（如 `1e9 + delta`）方差相对误差 | `< 1e-10` 且无负方差/`NaN` |
| 极端漂移分值（`[-1200, +1200]`）权重归一化 | 无溢出、`sum(weights) == 1.0 ± 1e-12` |
| 迟到分片撤回后的状态等价性 | 与从未接入该分片偏差 `< 1e-12` |
| 步长边界微批梯度更新 vs 合批更新 | 压力设定值偏差 `< 1e-12` |
| 流式内存复杂度 | 规模翻倍时峰值内存增长保持线性有界 |

## 3. SQLite WAL 持久化表结构

1. `sinter_versions`：存储烧结曲线版本参数、激活标志 `is_active`、单调乐观锁 `lock_rev` 与 `parent_version_id`。
2. `ram_commits`：存储 `commit_key` 幂等主键、`version_id`、`shard_id`、`watermark_ms`、`status`（`COMMITTED`/`RETRACTED`）、`payload_digest` 与可逆 `delta_json`。
3. `tier_checkpoints`：存储按 `(version_id, tier_id)` 维度的聚合检查点与压缩状态 JSON。

## 4. CLI 与 HTTP 契约

### CLI 子命令

- `python3 -m aln_sinter_align.cli demo`
- `python3 -m aln_sinter_align.cli bench --items 600 --batches 12`
- `python3 -m aln_sinter_align.cli fault-replay`（别名 `fuzz`）
- `python3 -m aln_sinter_align.cli serve --host 0.0.0.0 --port 8000`

### HTTP 响应码约定

- `200 OK`：正常查询或业务提交/回滚成功
- `400 Bad Request`：JSON 解析失败或缺少必填字段
- `404 Not Found`：未知路径或不存在的版本/提交键
- `409 Conflict`：乐观锁版本冲突或相同 `commit_key` 携带不同载荷摘要

## 5. 第二阶段演进契约预留

- **混合微批段标识**：`IngestPolicy.segment_isolation_mode` 与 `ShardFoldDelta.segment_tag` 预留给后续多炉段混排微批隔离。
- **双版本影子回滚接口**：`SinterCurveVersion.parent_version_id` 与 `RollbackRequest.shadow_compare` 预留给灰度版本并行验证。
- **离群分片权重回写**：`DriftFenceReport.tier_weights` 与 `TierCheckpointRow.state_json` 预留给后续增量对账快照与分片平滑降权。
