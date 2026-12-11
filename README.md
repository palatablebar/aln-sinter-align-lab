> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 氮化铝热压烧结炉轴向温差微批分片聚合与批不变对齐 (`aln_sinter_align`)

面向氮化铝（AlN）热压烧结炉石墨模具叠层测温与加压控制场景的纯 Python 3.11 标准库后端服务。系统将石墨压头与堆叠坯体各轴向层片的高温采样批转化为批不变的轴向温差聚合状态与液压曲线更新指令，确保逐条流式、微批、合批、乱序以及多分片归约产生严格一致的数值结果（最大偏差 `< 1e-12`）。

## 本地纯 Python 运行与测试

项目仅依赖 Python 3.11+ 标准库，无需安装任何第三方包即可直接运行全量单元测试与命令行验证：

```bash
# 运行标准库全量单元测试（通常在 0.5s 内完成）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本地已安装 pytest，也可直接执行
pytest -q

# 运行合成 AlN 热压烧结炉演示流水线（输出结构化 JSON 诊断报告）
PYTHONPATH=src python3 -m aln_sinter_align.cli demo

# 多炉多段混批对齐验收：五态对拍之外，验证 (炉×烧结段×层) 隔离、垫片/断偶/超期零贡献、
# 并发乱序中断重启续跑一致、自适应拆批与时延/峰值内存基线（输出结构化 JSON 报告）
PYTHONPATH=src python3 -m aln_sinter_align.cli run
# 等价别名：mixed-align / mixed；可调节炉数、段数、每 cell 样本数、并发块数与线程数
PYTHONPATH=src python3 -m aln_sinter_align.cli mixed-align --furnaces 3 --segments 2 --per-cell 48 --chunks 12 --workers 6

# 运行吞吐、P95 延迟与 tracemalloc 线性内存基线评测
PYTHONPATH=src python3 -m aln_sinter_align.cli bench --items 600 --batches 12

# 运行五态批不变对拍、垫片掩码、迟到撤回与版本回滚故障重放
PYTHONPATH=src python3 -m aln_sinter_align.cli fault-replay

# 启动本地 HTTP 服务（默认 127.0.0.1:8000）
PYTHONPATH=src python3 -m aln_sinter_align.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与核心模块

全系统按严格有向无环依赖组织为 7 个独立领域子包，每个子包通过 `dto.py`（不可变数据结构与异常契约）与 `facade.py`（对外领域服务接口）暴露边界，由顶层 `coordinator.py` 编排：

1. `ram_stack_ingest`：石墨压头与叠层坯体轴向测温采样接入、因果时间戳水位截断（拦截未来窗口泄漏）、空层垫片与故障热电偶零贡献掩码及规范主键排序。
2. `axial_delta_norm`：高基线高温区（如 1850°C 以上或高偏移量测刻度）的锚点偏移中心化统计、双精度补偿残差计算、零方差与空层桶安全防护。
3. `sinter_tier_fold`：多层石墨模具区段的规范主键成对补偿折算，支持逐条、微批、合批、乱序、多分片五态精确等价，以及迟到炉批分片的可逆撤回。
4. `furnace_ver_wal`：基于 SQLite WAL 模式的烧结曲线版本与检查点存储（`sinter_versions`、`ram_commits`、`tier_checkpoints`），采用 `BEGIN IMMEDIATE` 事务乐观锁、提交键幂等重放、分片撤回与版本回滚隔离。
5. `press_curve_step`：热压加压曲线的微批梯度累积、跨微批步长边界统一范数限幅与指数衰减调度，并在曲线版本切换或回滚时隔离旧版本未提交梯度缓冲。
6. `grain_drift_fence`：异常晶粒长大与致密度漂移监测，采用最大值平移指数稳定化权重防止极端温漂分值的上下溢，并将超限离群温层隔离出全局加压反馈。
7. `sinter_parity_bench`：五态批不变对拍验证器、故障重放套件与基于 `tracemalloc` 的 O(N) 流式内存与吞吐基准评测器。

详细设计权衡、数据结构与第二阶段演进接口见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 多炉多段混批隔离与重启续跑

测温接口常把多台热压炉、不同烧结段（`HEAT`/`RAMP`/`SOAK`/`COOL` 或自定义 `segment_id`）的采样混在同一并发流中；同编号层（如 `T01`）在各炉各段都独立存在。v2 对齐内核以隔离单元坐标 `CellCoordinate = (furnace_id, segment_id)` 为界：

- **单元内沿用 v1 高精度补偿折叠**：`CellFoldRegistry` 为每个 cell 持有独立 `AxialFoldEngine`（仅 O(层) 固定大小补偿状态），`CellPressRegistry` 为每个 cell 持有独立 `PressCurveController`（独立步数、设定压力、soak trim 与未提交梯度缓冲）。混批一个 bundle 提交内包含每 cell 一个 `ShardFoldDelta`，结合律/交换律/可逆撤回与五态等价性不变。
- **整批一致性**：`run` 验收对每个 cell 做“混收一次提交 vs 该 cell 全部样本单独整批”的逐层均值/方差/轴向温差/均值压力/密度与压力设定对拍，门槛 `< 1e-12`（合成场景实测最大偏差 `0.0`）。并发乱序分块 + 中断后以同一 SQLite 文件重启续跑，与未中断并发运行逐字段一致（实测 `0.0`）；幂等 `commit_key` 重放不改变状态。
- **零贡献污染**：垫片 `is_spacer_pad`、`PAD/OPEN_TC/FAULT`、非有限值、温阈/哨兵仍按 v1 掩码；`IngestPolicy(exclude_late=True)`（`AlnSinterCoordinator` 默认开启）把超过 `max_lateness_ms` 窗口的超期到达标记为 `late_overdue` 零贡献掩码，任何污染注入前后温差与压力逐位相等。
- **自适应拆批**：`AdaptivePackPlanner` 对每个到达块输出 `single_cell` / `mixed_pack` / `split_by_cell` 决策——默认在 `pack_max_items`/`pack_max_cells` 护栏内走单次提交的混批快路径（cell 键已保证不串炉）；块过大、cell 过多或近期 P95 时延超过 `latency_budget_ms` 反馈阈值时按 cell 确定性派生 `commit_key` 拆分。`run` 报告同时给出自适应混批与强制分炉拆分的吞吐/P95/tracemalloc 峰值及 2× 规模内存增长比（≤2.6）。
- **持久化与恢复**：WAL 新增 `cell_checkpoints`（主键 `(version_id, cell_key, tier_id)`）与 `cell_press_state`（主键 `(version_id, cell_key)`，含补偿梯度对），`ram_commits.delta_json` 以 `cell_bundle_v1` 信封保存整包可逆 delta；重启时协调器从两类检查点重建折叠注册表与全部压力纪元。

## HTTP API 接口说明

服务基于 `http.server.ThreadingHTTPServer` 提供轻量化 JSON API，统一采用 `/api/v1/sinter/` 业务前缀：

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 服务存活检查，返回当前激活的烧结曲线版本与锁修订号 |
| `GET /routes` | 列出所有已注册路由与方法说明 |
| `POST /api/v1/sinter/stacks` | 提交轴向测温微批/分片采样（支持每条样本带 `segment_id`/`segment_tag`），执行水位过滤、`(furnace_id, segment_id, tier_id)` 单元隔离折算、WAL 幂等落盘与加压步进；默认 `auto_pack=true`，由 `AdaptivePackPlanner` 决定单 cell/混批打包/按 cell 拆分 |
| `GET /api/v1/sinter/state` | 查询当前激活烧结曲线版本、各层片聚合检查点、压头压力设定值与离群温层列表（多炉多段时含 `cells` 单元视图） |
| `GET /api/v1/sinter/cells` | 按 `(furnace_id, segment_id)` 返回每个隔离单元的逐层温差、方差、漂移隔离与独立压力纪元 |
| `POST /api/v1/sinter/flush` | 在微批/并发收样边界，按各 cell 最终折叠状态与最终漂移判定统一提交压力步（等价于该 cell 整批一次更新） |
| `GET /api/v1/sinter/audit` | 返回五态对拍审计结果、WAL 提交/撤回账本摘要、水位统计与自适应打包决策计数 |
| `POST /api/v1/sinter/rollback` | 执行带乐观锁校验的曲线版本切换/回滚（`action="rollback"`）或指定炉批分片撤回（`action="retract"`） |

## 可选容器化部署

如需在隔离容器环境中运行 HTTP 服务（宿主机端口 `18464` 映射至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18464/healthz
```
