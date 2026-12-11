# 架构说明

本文解释 Cascade 的分层、每个关键决策的推导过程、以及失败时会发生什么。
代码里的注释写「怎么做的」，这里写「为什么这么做、代价是什么」。

---

## 1. 分层与依赖方向

```
接入层    api.py ──────────────► 领域服务（单向依赖，业务代码不 import fastapi）
            │                        ▲
            │ 错误翻译 / 鉴权 / 限流   │
编排层    pipeline.py ─────────────────┘
            │
            ├─► recall.py   ─► index.py（快照）
            ├─► rank.py     ─► model.py（版本 + 特征）
            ├─► rerank.py   ─► index.py（i2i 用于近重复）
            ├─► experiment.py（配置注入）
            └─► feedback.py（画像 / 统计）
存储层    db.py（SQLite WAL + 线程局部连接 + 进程写锁）
后台      jobs.py（worker）→ index.refresh / model.retrain / experiment.guardrail
```

依赖是单向的：`api.py` 依赖所有领域服务；领域服务之间只依赖 `db`、`config`、`util`、`errors`。
`pipeline` 是唯一知道「阶段顺序」的地方，因此调整链路（比如加一路粗排）只改这一处。

**为什么业务层不 import fastapi**：领域逻辑要能被 CLI、worker、测试直接调用（`scripts/scenarios.py`
与 `tests/` 都是这么用的）。一旦领域层依赖框架，任何 HTTP 语义变化都会渗进业务代码。

---

## 2. 一次请求的时序（含降级点）

```
客户端
  │  POST /api/v1/recommend {user_id, n, budget_ms, debug}
  ▼
[鉴权]  sha256(secret) 比对 → Principal(scopes)
  │     失败：401（missing/format/unknown/digest 四种原因分别计数）
  ▼
[限流]  读桶 or 写桶（按 Key 的权限集合判定）→ 429 + retry_after_seconds
  ▼
[快照]  IndexStore.snapshot()  ← 无锁读；未构建时才加锁构建
  ▼
[分流]  ExperimentService.effective_config(user_id)
  │     每层 blake2b(salt:user_id) % 10000 < traffic_pct*100 才入组
  │     变体配置与层默认配置深合并（channel_weights/business 按 key 合并）
  ▼
[画像]  ── 失败 → degraded{stage:profile}，用空画像继续
  │     读 events(最近 30 天, 400 行) → 类目/标签权重、点击/详情计数
  │     读近期点击（30 天，最多 30 条，用于 i2i 种子与去重）
  │     读近期曝光（24h，最多 500，去重用）
  ▼
[召回]  四路 → 每路取 top300 → 通道内 min-max × 权重 → 合并
  │     合并规则：max(s1,s2) + 0.05·min(s1,s2)，来源取并集
  │     过滤：已点击、24h 内已曝光、调用方 exclude
  ▼
[预算①] now > deadline → partial_reasons += budget_exhausted_after_recall，跳过排序
  ▼
[排序]  11 维特征 → LR(sigmoid) 或启发式
  │     模型缺失 / spec_hash 不匹配 → degraded{stage:rank, reason:model_unavailable|spec_mismatch}
  ▼
[预算②] now > deadline → partial_reasons += budget_exhausted_before_rerank，按排序原序返回
  ▼
[重排]  ── 异常 → degraded{stage:rerank}，退回排序原序
  │     block 规则过滤 → boost 加权 → 贪心打散 → 近重复抑制 → 探索配额
  ▼
[组装]  items（含 impression_id、position、分数、特征、flags）
        + partial/partial_reasons + degraded + experiments + trace
```

**降级的原则**：每个阶段的失败面被限制在自身，且必须**如实上报**。
宁可返回 8 条次优结果 + `partial=true`，也不要 500 —— 推荐接口的上游（首页/信息流）
通常没有 fallback 逻辑，一个 500 会直接变成空白页。

---

## 3. 召回：为什么是四路

| 通道 | 解决 | 数据来源 | 失效场景 |
| --- | --- | --- | --- |
| `i2i` | 相似兴趣延伸 | 同用户点击序列共现 | 新用户无点击 |
| `profile` | 老用户偏好 | 画像标签/类目 → 倒排 | 无历史行为 |
| `trending` | 全局兜底 | 近 7 天曝光/详情/点击加权 | 长尾兴趣 |
| `explore` | 冷启动 / 反马太 | 7 天内新物品 | 新品质量差 |

**通道内归一化是必须的**：热度分是 `[0,1]`，i2i 是余弦相似度，画像分是 `posting_weight × share × 3`，
量纲完全不同。直接加权等于让数值大的通道独占结果。因此每路先除以本路最大值，再乘通道权重。

**权重表即开关**：配置里始终给出四个通道，权重 0 表示关闭。演练里就是靠把 `i2i` 置 0
验证「变体配置真的影响链路」（trace 的 `channels` 里不再出现 i2i）。

**i2i 的构造**（`index.py::_build_i2i`）：

```
对每个用户的点击序列（按时间排序，最多 50 条）：
  对每个位置 i，向后看最多 10 个位置 j：
    weight = 0.5^(Δt / 72h) / (j - i)      # 时间衰减 × 位置惩罚
    双向累加权重与两端度数
最后：score(a,b) = w(a,b) / sqrt(deg(a)·deg(b))   # 余弦归一化，压住热门物品
每物品保留 top60 邻居
```

不做余弦归一化的话，「什么都会被点」的爆款会连到所有物品上，协同通道退化成热度通道。

**探索通道的饱和**：`novelty = 1 - min(1, impressions / 40)`，
`score = 0.35 + 0.65 · novelty · freshness(7d 半衰)`。曝光到 40 次后新品自动让位，
避免「保底曝光」变成「长期霸屏」。

---

## 4. 排序：特征、模型、离在线一致性

### 4.1 特征（11 维，全部归一化到 [0,1]）

| 特征 | 定义 | 作用 |
| --- | --- | --- |
| `recall_score` | 召回分（通道内归一化后的合并值） | 多路共识 |
| `from_i2i` / `from_profile` / `from_trending` / `from_explore` | 来源 one-hot | 让模型学到「哪路召回更准」 |
| `item_ctr` | `(clicks + 0.05·20) / (impressions + 20)` | 贝叶斯平滑 CTR，冷物品回落到先验 |
| `item_impr` | `log1p(impressions) / log1p(5000)` | 曝光量级（置信度代理） |
| `freshness` | `0.5^(age / 14d)` | 新鲜度 |
| `cat_affinity` | 该类目权重 / 画像总权重 | 类目偏好 |
| `tag_affinity` | 命中标签权重 / 总权重 × 2（截断 1） | 标签偏好 |
| `user_activity` | `log1p(用户点击数) / log1p(50)` | 用户活跃度（校准 pCTR 量级） |

全部有界 → 线性模型无需在线标准化，这是选 LR 的前提之一。

### 4.2 离在线一致性

`extract_features(ctx)` 是**唯一特征入口**，训练与在线打分都调它。
特征名列表的 SHA-256 写进模型版本的 `spec_hash`：

- 激活模型时校验 `spec_hash`，不匹配直接 422（拒绝激活）；
- 在线取模型时也校验，不匹配则降级到启发式并记 `degraded{reason:spec_mismatch}`。

这条约束的价值：改特征定义后，旧模型**不可能**被静默使用（否则特征错位，线上分数全乱但不报错）。

### 4.3 训练集：按事件时间回放（PIT）

朴素做法是「扫全表算每个物品的 CTR，再拿去当特征」——这会让样本偷看未来
（8 月 1 日的曝光用了 8 月 30 日才产生的点击率）。Cascade 的做法：

```
按 ts, id 升序扫描 events（impression/click/detail）
维护滚动状态：item_impr、item_clicks、user_clicks、user_cats、user_tags
遇到 impression：用**当前**状态构造特征（此刻之后的事件尚未进入状态）→ 打标签
遇到 click/detail：更新状态（点击权重 3.0，详情 1.5）
```

标签来自 `click`，按 `impression_id` 回连；曝光与点击的时间先后由数据保证
（`attributed_clicks` 会统计「点击早于曝光」的异常并拒绝归因）。

训练用 12 轮 SGD + L2，按 holdout logloss 选最优轮次；指标含 AUC、logloss、
样本量、正样本数、默认填充数（`recall_score` 缺失时按 0.5 填充并计数，便于发现数据质量问题）。

### 4.4 为什么是线性模型

- 权重可手改（运营可以直接调「新鲜度」的权重）；
- 秒级训练，实验迭代快；
- 无特征交叉的代价在这个特征集上可接受：demo 数据 AUC 0.8064（holdout 同值）。

升级路径明确：`RankService.rank` 里 `ranker.score(features)` 是一个可替换的打分器，
换 GBDT 只需实现同样的 `score(dict)->float` 与 `ModelStore` 的反序列化。

---

## 5. 重排：从「单点最优」到「列表最优」

排序层只看单点 pCTR，直接取 topN 会得到同一类目刷屏。重排做四件事：

1. **业务过滤**：`block` 规则（`item:` / `category:` / `tag:` / `*`）直接剔除。block 优先于 boost —— 风控下架压过运营加权。
2. **业务加权**：`boost` 命中取最大系数（同一物品命中多条取最强的那条）。
3. **类目打散**：贪心选择，每选一个就把同 `category` 的候选乘 `(1-λ)^load`。
   `λ=0.35` 时第 2 个同类目降 35%，第 3 个降 58%。这是 O(n·m) 的贪心（n=输出长度，m=候选池），
   在本项目规模（m≤200, n≤50）下耗时 < 1ms。
4. **近重复抑制**：与已选物品的 i2i 相似度 ≥ `similar_block`（默认 0.8）判为近重复，分值 ×0.25。
5. **探索配额**：`ceil(n · explore_ratio)` 个位置必须留给 7 天内新品，从尾部替换最弱的成熟物品，
   被替换的标记 `explore_quota`。

每个被影响的物品都带 `flags`（`diversity` / `boosted` / `demoted` / `near_duplicate` / `explore_quota`），
控制台直接展示 —— 「为什么这条排第 5」不需要靠猜。

---

## 6. 实验体系

### 6.1 三层正交

| 层 | 典型实验 | 变体配置键 |
| --- | --- | --- |
| `recall` | 通道权重、召回池大小 | `channel_weights` |
| `rank` | 排序模式（model/heuristic） | `rank_mode` |
| `rerank` | 多样性系数、探索比例、业务规则 | `diversity_lambda` / `explore_ratio` / `business` |

**层内互斥**：同一层只允许一个 `running` 实验（`start` 时用写事务检查 + 409）。
理由：同一用户同时进两个召回策略组，效果无法归因。

**层间正交**：每层用自己的 `salt` 算桶，用户在各层的桶相互独立，
因此「召回层 A/B」与「重排层 A/B」可以同时进行。

### 6.2 无状态分流

```
入组：  bucket = blake2b(f"{salt}:{user_id}") % 10000
        bucket < traffic_pct * 100  → 入组
变体：  point = blake2b(f"{salt}|variant:{user_id}") % 10000 / 10000 * Σweights
        按权重区间落桶
```

两个要点：
- 变体用**不同的 salt**，否则「桶号小的用户总被分到第一个变体」；
- 不落表 → 任何一次历史曝光都能事后回放：只要知道当时的实验配置，就能算出同一个人会进哪组。

### 6.3 归因与报告

曝光记录里的 `variant` 是**复合串**（`exp_a=control,exp_b=diverse`），因为一个用户可能同时在多层实验里。
报告按实验 ID 解析自己那一段，点击通过 `impression_id` 回连曝光：

```sql
SELECT i.variant, COUNT(i.impression_id), COUNT(DISTINCT c.impression_id)
FROM events i LEFT JOIN events c
  ON c.impression_id = i.impression_id AND c.type='click'
WHERE i.type='impression' AND i.variant LIKE '%exp_id=%'
GROUP BY i.variant
```

然后在应用层把「同一变体的不同复合串」相加。这样：
- 客户端不回传 variant 也不影响归因（防伪造）；
- 多层并行时每个实验都能算对（早期版本按前缀截断，导致第二层实验曝光恒为 0，见 README §10）。

### 6.4 护栏止损

`evaluate_guardrails(max_drop, min_sample)`：对每个运行中的实验，
若某变体样本量足够且 `ctr < control_ctr · (1 - max_drop)`，直接停止实验并写审计。

触发点有两个：worker 空闲巡检（≥30s 一次）与 `POST /experiments/guardrails`（手动/演练）。
自动停止而非仅告警，是因为「坏策略继续吃流量」的代价远大于「实验被误停」。

---

## 7. 索引：不可变快照

```
IndexBuilder.build(version)
  ├─ items         : status='active' 的物品视图
  ├─ tag_postings  : tag → ((item_id, 1/(1+log(1+df))), ...)   # idf 衰减
  ├─ cat_postings  : category → (item_id, ...)
  ├─ i2i           : item → {neighbor: cosine}                  # 见 §3
  ├─ trending      : ((item_id, score), ...)                    # 7 天窗口，24h 半衰
  └─ new_items     : 7 天内创建，按时间倒序，最多 2000
```

`IndexStore` 持有当前快照，`rebuild()` 构建完成后**一次性替换引用**：

- 读侧无锁：`snapshot()` 先读 `self._snapshot`，非空直接返回；
- 构建期间旧快照继续服务，新请求不会看到「一半新一半旧」的索引；
- 版本号单调递增，响应里带 `trace.index_version`，便于对照。

**刷新时机**：物品写操作会排队 `index.refresh` 任务（去重键按 5 秒窗口），
worker 执行；也可用 `CASCADE_INDEX_REFRESH_SECONDS` 开定时重建。
默认不定时，是为了让「写入 → 索引」的因果链清晰（演示里能看到 refresh 任务）。

**已知代价**：重建是 O(物品数 + 事件数) 的全量扫描。600 物品 + 14400 事件约 2.9ms；
到百万级物品时应改为增量段合并（类似 LSM），这是本项目刻意没做的部分。

---

## 8. 并发与存储模型

### 8.1 SQLite 的三条硬规则

1. `journal_mode=WAL` **只在初始化时设一次**（每次连接都设会触发元数据写，扇出型接口慢 3 倍）。
2. `synchronous=NORMAL` **必须逐连接设置**（per-connection，漏了就是每个 commit 一次 fsync）。
3. 写操作走**进程级重入锁 + `BEGIN IMMEDIATE`**，把 SQLite 的 busy 退避换成排队。

第 3 条的价值：busy handler 的指数退避会把写 p99 拉到几百毫秒（历史项目实测 993ms），
而排队只是让写请求等，延迟可预测。读走 WAL 快照，不被写阻塞。

### 8.2 线程模型

| 线程 | 职责 |
| --- | --- |
| uvicorn 工作线程（同步路由，线程池） | 处理 HTTP，读快照 + 读库 + 少量写（反馈/审计） |
| worker（单线程） | 认领任务（索引重建/重训/护栏）+ 空闲巡检 |

worker 单线程是刻意的：任务本身是重活（全量重建），并发执行只会与在线写路径抢锁。

**空轮询不能进写事务**：`claim()` 先做一次只读检查（`_has_due`），确认有到期任务才升级为写事务。
否则 200ms 轮询 = 每秒 5 次空 `BEGIN IMMEDIATE`，在压测里表现为在线写请求排队。

### 8.3 幂等与去重

| 场景 | 机制 |
| --- | --- |
| 反馈重传 | 唯一索引 `(impression_id, type)` + `INSERT OR IGNORE` + `rowcount` 判定 |
| 索引刷新风暴 | 任务去重键 `index.refresh:{秒/5}`，仅在未完成时唯一 |
| 并发重复投递 | 同一写事务内插入，唯一索引兜底（演练 8 线程只接受 1 次） |
| 模型单活 | 部分唯一索引 `ON model_versions(status) WHERE status='active'` |

---

## 9. 失败矩阵

| 故障 | 检测方式 | 系统行为 | 调用方看到 |
| --- | --- | --- | --- |
| 画像查询异常 | `try/except` 包住画像阶段 | 空画像继续，热度/探索兜底 | `degraded[{stage:profile}]` |
| 无可用模型 | `ModelStore.active()` 返回 None | 启发式打分 | `trace.rank_mode=heuristic` + `degraded` |
| 特征定义变更 | `spec_hash` 比对 | 拒绝使用旧模型 | `degraded{reason:spec_mismatch}` |
| 重排异常 | `try/except` | 退回排序原序 | `degraded[{stage:rerank}]` |
| 超出时间预算 | 两次 deadline 检查 | 带当前结果返回 | `partial=true` + `partial_reasons` |
| 索引为空 | `snapshot.items` 为空 | 直接返回空列表 | `partial=true`，`degraded[{stage:index}]` |
| 任务执行失败 | worker 捕获异常 | 指数退避重试，达上限进死信 | `/jobs` 可见，可 replay |
| 任务租约过期 | `lease_until < now` | 重新可被认领（至少一次语义） | 可能重复执行（任务需幂等） |
| 密钥吊销 | 每次请求查库比对 | 401 | `unauthorized` |
| 审计链被篡改 | `verify()` 重算哈希 | 返回 `ok=false` + `broken_at` | 自检失败，退出码 1 |

---

## 10. 性能分析（为什么是 300 QPS）

单进程 4 并发饱和（297 QPS），16 并发 278 QPS、p50 56ms。定位过程：

1. 服务端自报阶段耗时：`recall` 0.4ms、`rank` 0.6ms、`rerank` 0.2ms、`profile` 0.9ms，总计 ~2.8ms；
2. 单并发 p50 3.82ms → 单线程理论上限 ~260 QPS，实测 256 QPS，吻合；
3. 加并发吞吐不再上升、延迟线性上升 → 典型的 **GIL 下 CPU 密集 + 同步 IO 混合**饱和，
   不是锁竞争（若是锁竞争，p50 会随并发爆炸式上升且阶段耗时会集中在某一阶段）。

结论：这是**运行时上限**而非架构上限。横向扩展的路径是把快照与统计外置，
让每个进程只读本地缓存（当前实现里快照已经是进程内不可变对象，天然适配多进程）。

---

## 11. 如果要继续演进

| 方向 | 具体动作 | 触发条件 |
| --- | --- | --- |
| 召回扩容 | 向量召回（embedding + ANN）作为第五路，与 i2i 并列 | 物品数 > 10 万，标签召回覆盖率下降 |
| 模型升级 | 换 GBDT/DNN，保留 `extract_features` 与 `spec_hash` 机制 | 线性模型 AUC 触顶（当前 0.80） |
| 存储分离 | 事件流 Kafka + 列存（曝光/点击明细），SQLite 只留元数据 | 事件 > 1000/s |
| 索引分片 | 按类目/哈希分片，多进程各持一片，网关扇出合并 | 物品 > 100 万，重建时间 > 10s |
| 实时特征 | 曝光/点击的流式聚合（当前是小时桶 + 累计表） | 需要秒级反馈闭环 |
| 实验平台化 | 指标不止 CTR（停留、转化、多样性），支持分层采样与序贯检验 | 实验数量 > 10 并行 |
