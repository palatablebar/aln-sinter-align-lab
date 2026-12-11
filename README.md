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

## HTTP API 接口说明

服务基于 `http.server.ThreadingHTTPServer` 提供轻量化 JSON API，统一采用 `/api/v1/sinter/` 业务前缀：

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 服务存活检查，返回当前激活的烧结曲线版本与锁修订号 |
| `GET /routes` | 列出所有已注册路由与方法说明 |
| `POST /api/v1/sinter/stacks` | 提交轴向测温微批/分片采样，执行水位过滤、规范折算、WAL 幂等落盘与加压步进 |
| `GET /api/v1/sinter/state` | 查询当前激活烧结曲线版本、各层片聚合检查点、压头压力设定值与离群温层列表 |
| `GET /api/v1/sinter/audit` | 返回五态对拍审计结果、WAL 提交/撤回账本摘要与水位统计 |
| `POST /api/v1/sinter/rollback` | 执行带乐观锁校验的曲线版本切换/回滚（`action="rollback"`）或指定炉批分片撤回（`action="retract"`） |

## 可选容器化部署

如需在隔离容器环境中运行 HTTP 服务（宿主机端口 `18464` 映射至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18464/healthz
```
