# Cascade · 实时级联推荐服务

**多路召回 → 模型排序 → 多样性重排**，带在线实验分流、反馈闭环、降级与可解释轨迹。
单进程可跑（FastAPI + SQLite），但每个模块都按「会被拆成独立服务」的边界设计。

> 一次推荐请求不是一次排序调用，而是一条有预算、有降级、可归因、可复盘的链路。
> 本项目把这条链路的每一段都显式化：谁贡献了候选、哪一层扣了分、为什么这次是 partial、
> 这个用户进了哪个实验组——都能在响应里查到，也能在控制台里点开看。

![实时推荐控制台](docs/console-recommend.png)

---

## 1. 它解决什么问题

推荐系统最容易被做成「一个排序函数 + 一个接口」。真上生产后，问题会从四个方向涌来：

| 问题 | 本项目的回答 |
| --- | --- |
| 新用户没行为、新物品没曝光 | 四路召回并行：协同（i2i）、画像（标签/类目）、热度、探索配额；冷启动不靠运气 |
| 排序只优化单点收益，结果同类目刷屏 | 重排层做类目打散 + 近重复抑制 + 业务加权/屏蔽 + 新物品保底曝光 |
| 模型换了、效果反而差，说不清为什么 | 特征定义哈希随模型版本固化；不兼容自动降级到启发式并写明原因；离线 AUC 与在线 CTR 都在面板上 |
| 实验「跑了但没数据」 | 归因以**服务端写入的曝光**为准，变体串按实验 ID 解析；分层正交，互不污染 |
| 尾延迟失控、某个阶段挂掉整个请求 500 | 时间预算 + 阶段级隔离：任一阶段失败只降级自身，响应如实标注 `partial` / `degraded` |

## 2. 能力清单

**召回（4 路，可配权重）**
- `i2i`：同用户点击序列共现 → 时间衰减 × 位置惩罚 × 两端度数余弦归一化
- `profile`：画像标签（idf 衰减倒排）+ 类目偏好
- `trending`：24h 半衰期的加权热度（曝光 0.2 / 详情 1.0 / 点击 2.5）
- `explore`：7 天内新物品的保底曝光配额，按已曝光量饱和

**排序**
- 11 维全归一化特征 + 线性 LR（sigmoid），权重可手改、可解释
- 模型缺失 / 特征定义变更 → 自动退回启发式打分，并透出 `degraded`

**重排**
- 带类目惩罚的贪心选择：`(1-λ)^该类目已选数`
- i2i 相似度 ≥ 阈值判为近重复，分值 ×0.25
- 业务规则 `item:` / `category:` / `tag:` / `*` 的 boost 与 block（block 优先）
- 探索配额强制替换尾部成熟物品

**实验体系**
- 三层（`recall` / `rank` / `rerank`），层内互斥、层间正交
- 无状态分流：`blake2b(salt:user_id) % 10000`，可事后回放
- 变体配置**真的注入链路**（通道权重、多样性系数、探索比例、排序模式）
- 护栏止损：变体 CTR 相对对照下滑超阈值且样本足够 → 自动停实验
- 报告：曝光/点击/CTR/相对提升/样本充足性，归因按服务端曝光回连点击

**可靠性 / 安全**
- 幂等摄入：`(impression_id, type)` 唯一索引，重传/重试不翻倍
- 时间预算 `budget_ms`：召回后、重排前各检查一次，超时带部分结果返回
- 阶段级降级：画像失败仍有热度兜底；重排失败退回排序原序
- 异步任务队列：租约 + 心跳 + 指数退避 + 死信重放 + 去重键
- API Key 只存 `sha256(secret)`，8 个作用域，读/写双令牌桶
- 防篡改审计哈希链（`prev_hash|ts|actor|action|target|detail`），一键校验
- 自实现 Prometheus 文本指标（标签基数受控，不用 `user_id` 做标签）

## 3. 架构分层

```mermaid
flowchart TB
    subgraph 接入层
        A1[FastAPI 路由<br/>参数校验 / 错误映射]
        A2[鉴权 + 限流<br/>8 scopes / 读写双桶]
        A3[单页控制台<br/>原生 JS]
    end
    subgraph 编排层
        B1[Recommender<br/>预算 / 降级 / 轨迹]
    end
    subgraph 领域服务
        C1[RecallService<br/>4 路召回]
        C2[RankService<br/>LR / 启发式]
        C3[RerankService<br/>多样性 / 规则 / 探索]
        C4[ExperimentService<br/>分层分流 / 护栏]
        C5[FeedbackService<br/>幂等摄入 / 画像 / 统计]
        C6[ModelStore<br/>版本 / 特征哈希 / PIT 训练]
        C7[CatalogService<br/>物品与用户目录]
    end
    subgraph 索引与存储
        D1[IndexStore<br/>不可变快照 + 原子换血]
        D2[(SQLite WAL<br/>10 张表)]
    end
    subgraph 后台
        E1[Worker<br/>index.refresh / model.retrain<br/>experiment.guardrail]
        E2[AuditLog 哈希链]
    end
    A1 --> A2 --> B1
    B1 --> C4 --> B1
    B1 --> C5
    B1 --> C1 --> D1
    B1 --> C2 --> C6
    B1 --> C3 --> D1
    C5 --> D2
    C6 --> D2
    C7 --> D2
    D1 --> D2
    E1 --> D2
    A1 --> E2 --> D2
```

```
src/cascade/
├── api.py          # 路由、装配、生命周期、错误翻译（业务代码不 import fastapi）
├── pipeline.py     # 级联编排：预算 / 降级 / 轨迹 / 解释
├── recall.py       # 四路召回 + 通道内归一化 + 多路合并
├── rank.py         # 打分入口（模型 or 启发式）
├── model.py        # 特征定义、线性 LR、PIT 训练集回放、AUC/logloss
├── rerank.py       # 类目打散、近重复抑制、业务规则、探索配额
├── experiment.py   # 分层实验、无状态分流、报告、护栏
├── feedback.py     # 幂等摄入、小时桶 + 累计表、画像、去重
├── index.py        # 快照索引：标签倒排 / 类目倒排 / i2i / 热度 / 新品
├── catalog.py      # 物品与用户目录（只回答「有什么」）
├── jobs.py         # 租约队列 + worker + 死信
├── security.py     # API Key、作用域、令牌桶、审计哈希链
├── metrics.py      # 自实现 Prometheus 文本格式
├── config.py       # CASCADE_* 环境变量
├── seed.py         # 跑真实链路造流量（不是随机灌数）
└── static/index.html  # 六面板控制台
```

### 一次请求的生命周期

```
POST /api/v1/recommend
  ├─ 鉴权（sha256 摘要比对）→ 令牌桶（读桶）
  ├─ 取索引快照（不可变，请求内一致）
  ├─ 实验分流：3 层各算一次桶 → 合并成一份有效配置
  ├─ [profile] 画像 + 近期点击 + 近期曝光 + 累计计数   ← 失败只降级
  ├─ [recall]  四路召回 → 通道内归一化 × 权重 → 合并去重 → 截断 800
  ├─ 预算检查 #1（超时则 partial，跳过排序）
  ├─ [rank]    11 维特征 → LR/启发式 → 取前 200
  ├─ 预算检查 #2（超时则 partial，跳过重排）
  ├─ [rerank]  规则过滤 → 贪心打散 → 近重复抑制 → 探索配额 → 取前 n
  └─ 组装：items + partial/degraded + experiments + trace(耗时/召回分布/特征)
```

## 4. 关键设计取舍

| 取舍 | 选择 | 为什么 | 代价 |
| --- | --- | --- | --- |
| 索引一致性 | **不可变快照 + 原子换血** | 一次请求要读 4 类倒排，原地改写会让同一响应出现自相矛盾的候选（下架物品仍被召回） | 索引有秒级延迟，靠写入触发 `index.refresh` 任务 + 可选定时重建收敛 |
| 排序模型 | **线性 LR + 全归一化特征** | 权重可解释、可手改、可灰度；训练秒级完成，无需在线标准化 | 无特征交叉，表达力弱于 GBDT（规模上去后换模型只需替换 `RankService` 的打分器） |
| 训练集构造 | **按事件时间回放（PIT）** | 直接扫全表算 CTR 会让 `item_ctr` 偷看未来，离线指标虚高 | 训练需顺序扫事件，O(n)；用 `max_samples` 封顶 |
| 曝光归因 | **服务端写入** | 客户端可伪造 variant；服务端记录才能保证报告与回放一致 | 每请求写 n 条事件（n=12），写放大明显；用批量事务与 WAL 消化 |
| 实验分流 | **无状态哈希桶** | 不落表即可回放；层间不同 salt，正交 | 流量调整会导致桶重排（因此 `traffic_pct` 只在实验创建时确定） |
| 存储 | **SQLite（WAL）+ 线程局部连接** | 单机零依赖、事务简单、演示/压测一致 | 写锁串行 + GIL，单进程约 280–300 QPS 饱和（见 §8） |
| 失败处理 | **阶段级隔离 + 预算** | 推荐是「尽力而为」接口，宁可返回次优也不 500 | 调用方必须处理 `partial` / `degraded`（响应里给出原因） |
| 业务规则 | **配置驱动（boost/block）** | 风控下架不该改代码发版 | 规则表达能力有限，复杂策略应交给规则引擎 |

## 5. 数据与持久化设计

| 表 | 作用 | 关键约束 |
| --- | --- | --- |
| `items` | 物品目录 | `status` ∈ active/hidden/archived；索引只读 active |
| `users` | 用户与分层 | 存在性缓存避免每请求开写事务 |
| `events` | 曝光/点击/详情/不喜欢 | **唯一索引 `(impression_id, type)`** —— 幂等的根 |
| `item_buckets` | 小时级曝光/点击桶 | 与 `item_totals` 同事务更新，可回溯趋势 |
| `item_totals` | 累计曝光/点击 | 在线打分只读这张表 |
| `experiments` | 实验与变体 | 层内唯一运行（应用层 + 校验自检双保险） |
| `model_versions` | 模型版本 | 部分唯一索引保证单活 `active`；`spec_hash` 固化特征定义 |
| `jobs` | 异步任务 | 租约 + `visible_at` 退避；去重键仅在未完成时唯一 |
| `api_keys` | 密钥 | 只存 `sha256(secret)`；吊销即失效 |
| `audit_log` | 审计 | `prev_hash` 串成哈希链，校验只对落库字符串求哈希 |

## 6. 快速开始

### 本地（Python 3.11+）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

# 1) 造演示数据：跑真实链路产生 6 轮曝光/点击，并训练排序模型
python -m cascade.cli seed --items 600 --users 200 --rounds 6

# 2) 启动服务（令牌同时写入 data/cascade.db.token）
python -m cascade.cli serve --port 8080

# 3) 打开控制台，粘贴上一步打印的 ck_... 令牌
#    http://127.0.0.1:8080/
```

自检（审计链 / 模型特征哈希 / 统计一致性 / 事件幂等 / 实验层互斥 / 索引）：

```bash
python -m cascade.cli verify      # ok=true 才算通过，退出码 0/1
```

### Docker

```bash
docker compose up --build -d
docker compose exec cascade python -m cascade.cli seed --items 600 --users 200
docker compose exec cascade python -m cascade.cli verify
# 控制台：http://127.0.0.1:8080/  令牌在容器内 /data/cascade.db.token
```

> 说明：本机开发环境没有 Docker，`Dockerfile` / `compose` 只做了结构与
> `pip install --target`（等价于镜像内的非可编辑安装，含 `static/` 包数据）验证，
> 未在容器里实跑。README 不声称容器已跑通。

## 7. API 一览

所有 `/api/v1/*` 接口都需要 `X-API-Key`；权限为「或」语义，命中任一即可。
完整参数、示例与错误码见 **[docs/api.md](docs/api.md)**。

| 方法 | 路径 | 作用域 | 说明 |
| --- | --- | --- | --- |
| GET | `/health` | 公开 | 存活、索引版本、模型版本、worker 状态 |
| POST | `/api/v1/recommend` | `recommend:read` | 级联推荐（支持 `budget_ms` / `debug`） |
| GET | `/api/v1/explain` | `recommend:read` | 画像、各通道候选数、Top10、单物品特征拆解 |
| POST | `/api/v1/feedback` | `feedback:write` | 批量曝光/点击摄入（幂等） |
| GET | `/api/v1/items` | `catalog:read` | 目录分页查询 |
| POST | `/api/v1/items` | `catalog:write` | 新建/更新物品（自动排队刷新索引） |
| PATCH | `/api/v1/items/{id}/status` | `catalog:write` | 上下架 |
| GET | `/api/v1/items/{id}/similar` | `catalog:read` | i2i 近邻 |
| POST | `/api/v1/experiments` | `experiment:admin` | 创建实验 |
| POST | `/api/v1/experiments/{id}/start` \| `/stop` | `experiment:admin` | 启停（层内互斥） |
| GET | `/api/v1/experiments/{id}/report` | `metrics:read` \| `experiment:admin` | 曝光/点击/CTR/提升 |
| POST | `/api/v1/experiments/guardrails` | `experiment:admin` | 手动触发护栏巡检 |
| POST | `/api/v1/models/train` | `model:admin` | PIT 回放训练 + 注册/激活 |
| POST | `/api/v1/models/{v}/activate` | `model:admin` | 激活指定版本（校验特征哈希） |
| POST | `/api/v1/index/refresh` | `catalog:write` \| `model:admin` | 排队重建索引 |
| GET | `/api/v1/jobs` · POST `/api/v1/jobs/{id}/replay` | `metrics:read` / `model:admin` | 任务与死信重放 |
| GET | `/api/v1/audit` · `/api/v1/audit/verify` | `metrics:read` \| `keys:admin` | 审计尾链与校验 |
| POST | `/api/v1/keys` · DELETE `/api/v1/keys/{id}` | `keys:admin` | 签发/吊销 |
| GET | `/metrics` | `metrics:read` | Prometheus 文本指标 |

推荐响应（节选）：

```json
{
  "request_id": "rq17c8f3a1b2049f",
  "items": [{"position": 1, "item_id": "i0145", "score": 0.1868, "adjusted_score": 0.1868,
             "recall": {"score": 0.9293, "sources": ["profile"]},
             "features": {"recall_score": 0.9293, "item_ctr": 0.05, "cat_affinity": 0.667, "...": 0}}],
  "partial": false,
  "partial_reasons": [],
  "degraded": [],
  "experiments": {"recall": {"layer": "recall", "experiment_id": "exp_i2i_boost", "variant": "control"}},
  "trace": {"index_version": 5, "model_version": 1, "rank_mode": "model",
            "recall": {"candidates": 163, "channels": {"i2i": 48, "profile": 100, "trending": 117, "explore": 76}},
            "timings_ms": {"profile": 0.9, "recall": 0.4, "rank": 0.6, "rerank": 0.2, "total": 2.8}},
  "took_ms": 2.81
}
```

`debug=true` 时 `trace` 额外返回有效配置、用户上下文与召回原始分。

## 8. 测试与验证

### 单元 / 集成测试

```bash
python -m pytest tests -q      # 199 passed
python -m pyflakes src scripts tests   # 干净
```

覆盖重点：召回通道归一化与多路合并、重排打散与规则优先级、PIT 训练集无泄漏、
模型版本与特征哈希不兼容降级、幂等摄入与并发重复投递、实验分流稳定性与层内互斥、
报告复合变体解析、护栏止损、任务队列退避/死信/重放、令牌桶、审计链篡改检测。

### HTTP 端到端演练（13 项，全部对应真实故障模式）

```bash
python scripts/scenarios.py --base http://127.0.0.1:8080 --token ck_xxx
```

```
[PASS] 幂等摄入：重复批次不重复计数 · accepted=2 dup=2
[PASS] 未曝光点击不计入实验/CTR 归因 · attributed=0
[PASS] 并发重复投递只被接受一次 · accepted_sum=1
[PASS] 100% 流量下入组且同一用户分流稳定 · {"rank": {...}}
[PASS] 多层实验：复合 variant 归因正确 · recall=40 rerank=40 diverse=40/10
[PASS] 同层实验互斥（409）
[PASS] 变体配置真实影响召回通道 · channels={'trending': 145, 'explore': 114}
[PASS] 护栏：劣化变体被自动止损
[PASS] 下架物品从索引与推荐中消失
[PASS] 24 并发 × 5 次请求全部成功 · errors=0
[PASS] 索引重建任务被 worker 执行完成
[PASS] 审计哈希链自校验通过 · checked=41
[PASS] 极小预算下仍返回 200（可能 partial）
13/13 项通过
```

### 压测（Windows 11 / Python 3.12 / 单 uvicorn 进程 / 600 物品 / 14400 曝光）

| 并发 | 请求数 | QPS | p50 | p95 | p99 | 错误 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 40 | 256.6 | 3.82 ms | 4.31 ms | 4.49 ms | 0 |
| 4 | 160 | 297.8 | 12.98 ms | 17.49 ms | 24.19 ms | 0 |
| 8 | 320 | 291.2 | 27.06 ms | 35.54 ms | 45.82 ms | 0 |
| 16 | 640 | 278.1 | 56.00 ms | 74.70 ms | 86.68 ms | 0 |

- 反馈摄入：批 200 × 10 轮 = **27,047 事件/s**
- 索引重建：600 物品 / 2536 条 i2i 边 = **2.9 ms**
- 单进程在 4 并发即饱和，继续加并发只增延迟不增吞吐 —— 这是 **GIL + 单进程运行时上限**，
  不是锁竞争（阶段耗时里 `recall` 仅 0.4 ms）。多进程部署时索引与模型缓存按进程各持一份。

复现：`python scripts/bench.py --base http://127.0.0.1:8080 --token ck_xxx --per-thread 40`
（原始结果见 [docs/bench.json](docs/bench.json)）

## 9. 控制台

单文件原生 JS，无构建步骤，支持 `?token=...#panel/xxx` 深链：

| 面板 | 内容 |
| --- | --- |
| 实时推荐 | 卡片流：pCTR、召回来源、标记（diversity/boosted/explore_quota）、第一名特征拆解、实验命中 |
| 链路诊断 | 画像权重、各通道候选数与最高原始分、Top10、单物品「召回→排序」追踪 |
| 实验分流 | 创建/启停实验、查看报告（曝光/点击/CTR/相对提升/样本充足性） |
| 排序模型 | 版本表、AUC/logloss、特征数、一键重训 |
| 物品目录 | 按类目分页浏览 |
| 索引 / 任务 / 审计 | 索引版本与构建统计、任务队列、审计尾链与一键校验 |

链路诊断（为什么是这个结果）：

![链路诊断](docs/console-explain.png)

实验报告（曝光/点击/CTR/相对提升，归因来自服务端曝光）：

![实验分流](docs/console-experiments.png)

## 10. 踩过的坑（真实缺陷，已修 + 有回归用例）

| 缺陷 | 表现 | 根因 | 修复 |
| --- | --- | --- | --- |
| 变体串被截断 | 第二层实验的报告曝光数恒为 0 | `variant` 列写入时截断到 32 字符，复合串 `exp_a=x,exp_b=y` 被切掉后半段 | 放宽到 256，并新增「多层复合归因」演练与单测 |
| 演示数据无归因 | seed 出来的实验报告全是 0 | ① 归因串写了层名（`recall=control`）而不是实验 ID；② 实验在造完流量之后才创建 | 用 `experiment_id` 拼接；实验先建、流量后跑 |
| 阶段耗时翻倍 | `timings_ms` 各段之和 > `total` | 计时器既在 `measure` 里累加，又用「距上次标记」再记一遍 | 只保留 `measure` 累加，新增「阶段和 ≤ 总耗时」回归用例 |
| 每请求一次写事务 | 并发升高时 p99 明显抬高 | `recommend` 每次都 `ensure_user`，等于每个读请求抢一次进程级写锁 | 用户存在性缓存（单调增长、有上限回收），缓存命中直接返回 |
| 审计链追加变慢 | 审计条目越多，写请求越慢 | 每次 append 都 `COUNT(*)` 全表扫 | 用 `lastrowid`（= `seq`）设置 gauge |
| 死信指标丢标签 | 死信任务全记成 `kind="unknown"` | `fail()` 只查了 attempts，没查 kind | 同一条 SELECT 取回 kind |
| 压测吞吐假象 | 并发 1 时 31 QPS，但 p50 只有 3.2 ms | 计时窗口包含了线程创建、建连、客户端销毁 | 预热 2 次 + 只统计「所有线程都在发请求」的窗口 |

## 11. 已知限制

- **单进程**：索引与模型缓存是进程内状态，多副本时各自重建；横向扩展需要把快照外置（对象存储 + 版本号）或做一致性哈希分片。
- **SQLite 写串行**：写路径靠进程级锁 + `BEGIN IMMEDIATE` 排队，写入吞吐上限在千级/秒；事件量再上一个量级应换 Kafka + ClickHouse/列存。
- **模型表达力**：线性 LR 无特征交叉，AUC 0.80 已接近该特征集的瓶颈；换 GBDT/DNN 只需替换 `RankService` 的打分器与 `ModelStore` 的序列化。
- **流量调整不重排桶**：`traffic_pct` 在建实验时固定，改动会改变入组集合（避免「同一用户中途换组」），需要新流量比例时应新建实验。
- **Docker 未实跑**：见 §6 说明。

## 12. 许可

MIT
