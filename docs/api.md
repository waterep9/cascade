# API 文档

- Base URL：`http://127.0.0.1:8080`
- 所有 `/api/v1/*` 接口需要请求头 `X-API-Key: ck_<key_id>.<secret>`
- 请求/响应均为 `application/json; charset=utf-8`（`/metrics` 为 Prometheus 文本）
- 时间戳统一为**毫秒** Unix 时间

## 鉴权与权限

签发：

```bash
python -m cascade.cli token --name console --scopes recommend:read,feedback:write
# 或 seed 时自动签发全权限 Key，令牌写入 data/cascade.db.token
```

| 作用域 | 允许的操作 |
| --- | --- |
| `recommend:read` | `POST /recommend`、`GET /explain` |
| `feedback:write` | `POST /feedback` |
| `catalog:read` | `GET /items`、`GET /items/{id}`、`GET /items/{id}/similar` |
| `catalog:write` | `POST /items`、`PATCH /items/{id}/status`、`POST /index/refresh` |
| `experiment:admin` | 实验创建/启停/护栏 |
| `model:admin` | 训练/激活模型、`POST /index/refresh`、`POST /jobs/{id}/replay` |
| `metrics:read` | `/metrics`、`/overview`、实验报告、任务列表、审计读取 |
| `keys:admin` | 签发/吊销 Key、审计读取与校验 |

多权限路由为「或」语义：命中任一即放行。限流按 Key 的权限集合选择读桶或写桶
（同时具备写权限与 `recommend:read` 的 Key 走读桶）。

## 错误格式

```json
{"error": {"code": "conflict", "message": "同层已有实验在运行（层内互斥）",
           "detail": {"layer": "recall", "running": "exp_i2i_boost"}}}
```

| HTTP | code | 触发 |
| --- | --- | --- |
| 401 | `unauthorized` | 缺少/格式非法/未知/摘要不匹配 |
| 403 | `forbidden` | 作用域不足 |
| 404 | `not_found` | 物品/实验/模型/任务不存在 |
| 409 | `conflict` | 实验层冲突、`experiment_id` 重复 |
| 422 | `validation_failed` | 参数非法、样本不足、特征不兼容 |
| 429 | `rate_limited` | 令牌桶耗尽（`detail.retry_after_seconds`） |
| 503 | `unavailable` / `model_unavailable` | 无可用模型（需 `require_active` 的接口） |

---

## 推荐

### POST /api/v1/recommend

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `user_id` | string(1..64) | 必填 | 用户标识，不存在会自动创建 |
| `n` | int(1..50) | 12 | 返回条数 |
| `surface` | string(≤32) | `home` | 场景标识（仅透传与统计） |
| `budget_ms` | int(10..5000) | 400 | 时间预算，超时返回部分结果 |
| `exclude` | string[] | `[]` | 额外排除的物品 |
| `debug` | bool | false | 返回完整 trace（配置、用户上下文、原始召回分） |

```bash
curl -s -X POST http://127.0.0.1:8080/api/v1/recommend \
  -H "X-API-Key: $TOKEN" -H 'Content-Type: application/json' \
  -d '{"user_id":"u0000","n":3,"debug":true}' | jq .
```

```json
{
  "request_id": "rq17c8f3a1b2049f",
  "user_id": "u0000",
  "surface": "home",
  "items": [
    {
      "impression_id": "rq17c8f3a1b2049f:i0145",
      "position": 1,
      "item_id": "i0145",
      "title": "棉麻家·Lite 145",
      "category": "家居",
      "tags": ["棉麻", "落地灯"],
      "price_cents": 25900,
      "age_days": 82.0,
      "score": 0.1868,
      "adjusted_score": 0.1868,
      "recall": {"score": 0.9293, "sources": ["profile"]},
      "features": {"recall_score": 0.9293, "item_ctr": 0.05, "cat_affinity": 0.666667, "...": 0},
      "flags": []
    }
  ],
  "count": 3,
  "partial": false,
  "partial_reasons": [],
  "degraded": [],
  "experiments": {"recall": {"layer": "recall", "experiment_id": "exp_i2i_boost", "variant": "control"}},
  "trace": {
    "index_version": 5,
    "model_version": 1,
    "rank_mode": "model",
    "budget_ms": 400,
    "recall": {"candidates": 163, "channels": {"i2i": 48, "profile": 100, "trending": 117, "explore": 76}, "excluded": 46},
    "rank": {"in": 163, "out": 163},
    "rerank": {"blocked": 0, "boosted": 0, "similar_suppressed": 0, "explore_injected": 1, "diversity_lambda": 0.35},
    "timings_ms": {"profile": 0.9, "recall": 0.4, "rank": 0.6, "rerank": 0.2, "total": 2.81}
  },
  "took_ms": 2.81
}
```

`flags` 取值：`diversity`、`boosted`、`demoted`、`near_duplicate`、`explore_quota`、`rerank_skipped`。

`partial_reasons` 取值：`empty_index`、`budget_exhausted_after_recall`、`budget_exhausted_before_rerank`。

`degraded` 元素：`{"stage": "profile|rank|rerank|index", "reason": "..."}`。

### GET /api/v1/explain

| 参数 | 说明 |
| --- | --- |
| `user_id` | 必填 |
| `item_id` | 可选，给出该物品的「召回 → 排序」追踪 |

返回 `profile`（类目/标签权重、近期物品）、`recall`（各通道候选数与最高原始分、来源分布）、
`rank`（Top10、分数均值、是否降级）、`index`（快照统计），以及可选 `item`。

---

## 反馈

### POST /api/v1/feedback

```json
{"events": [
  {"impression_id": "rq17c8f3a1b2049f:i0145", "type": "impression",
   "user_id": "u0000", "item_id": "i0145", "ts": 1796954895610,
   "request_id": "rq17c8f3a1b2049f", "surface": "home", "position": 1,
   "variant": "exp_i2i_boost=control", "source": "profile",
   "meta": {"recall_score": 0.9293, "sources": ["profile"]}},
  {"impression_id": "rq17c8f3a1b2049f:i0145", "type": "click",
   "user_id": "u0000", "item_id": "i0145", "ts": 1796954897610}
]}
```

| 字段 | 约束 |
| --- | --- |
| `impression_id` | 1..128，与 `type` 组成唯一键（幂等） |
| `type` | `impression` / `click` / `detail` / `dislike` |
| `ts` | 毫秒；不得早于 90 天前，不得晚于当前 + 5 分钟 |
| `variant` | 复合归因串，格式 `exp_id=variant`，多个用逗号分隔（≤256） |
| `meta` | 对象；训练集读取其中的 `recall_score` / `sources` |
| 批量 | 单次 ≤ 1000 条 |

响应：

```json
{"accepted": 2, "duplicates": 0, "invalid": 0, "attributed_clicks": 1,
 "rejected": [], "items_touched": 1}
```

- `duplicates`：被唯一键挡下的重复事件数（重传/重试的正常结果）
- `attributed_clicks`：找到「同 impression_id 且时间不晚于点击」的曝光、可计入实验归因的点击数
- `rejected`：前 20 条非法事件及原因（`type 非法`、`ts 过期` 等）

### GET /api/v1/feedback/series

`item_id`（必填）、`hours`（1..720，默认 24）→ 小时桶序列（曝光/点击）。

---

## 目录

| 接口 | 参数 | 说明 |
| --- | --- | --- |
| `GET /api/v1/items` | `category`、`status`（默认 `active`，传空串表示全部）、`limit`(1..200)、`offset` | 分页列表 + `total` |
| `POST /api/v1/items` | `item_id`、`title`、`category`、`tags`、`price_cents`、`status`、`created_at`(可选，毫秒) | 幂等 upsert；新建时排队刷新索引 |
| `GET /api/v1/items/{item_id}` | — | 物品 + 累计曝光/点击 |
| `GET /api/v1/items/{item_id}/similar` | `k`(1..50) | i2i 近邻（含相似度） |
| `PATCH /api/v1/items/{item_id}/status` | body `{"status": "active\|hidden\|archived"}` | 上下架，排队刷新索引 |

`status` 语义：`active` 进索引可被推荐；`hidden` 下架；`archived` 归档（保留数据）。

---

## 实验

### POST /api/v1/experiments

```json
{
  "name": "协同召回加权",
  "layer": "recall",
  "traffic_pct": 60,
  "experiment_id": "exp_i2i_boost",
  "variants": [
    {"name": "control", "weight": 50, "config": {}},
    {"name": "i2i_strong", "weight": 50, "config": {"channel_weights": {"i2i": 1.8, "trending": 0.6}}}
  ],
  "config": {}
}
```

约束：`layer ∈ {recall, rank, rerank}`；`traffic_pct ∈ (0, 100]`；`variants` 1..4 个、名称唯一、权重为正；
`config` 支持 `channel_weights` / `diversity_lambda` / `explore_ratio` / `similar_block` / `rank_mode` / `business`。
创建后状态为 `draft`，需要 `start` 才生效。

### POST /api/v1/experiments/{id}/start · /stop

- `start`：层内已有运行中实验 → **409**
- `stop`：`?reason=xxx` 记录停止原因；非运行中 → 409

### GET /api/v1/experiments/{id}/report?min_sample=50

```json
{
  "experiment_id": "exp_i2i_boost",
  "control_ctr": 0.059,
  "total_impressions": 8424,
  "total_clicks": 521,
  "variants": [
    {"name": "control", "impressions": 4608, "clicks": 272, "ctr": 0.059, "uplift": 0.0, "is_control": true, "enough_sample": true},
    {"name": "i2i_strong", "impressions": 3816, "clicks": 249, "ctr": 0.0653, "uplift": 0.1054, "is_control": false, "enough_sample": true}
  ]
}
```

第一个变体为对照；`uplift = (ctr - control_ctr) / control_ctr`。

### POST /api/v1/experiments/guardrails?max_drop=0.3&min_sample=100

对运行中实验做一次护栏巡检，返回被停止的实验列表。

---

## 模型

| 接口 | 说明 |
| --- | --- |
| `GET /api/v1/models` | 特征名 + `spec_hash` + 全部版本（权重、指标、训练行数、状态） |
| `POST /api/v1/models/train` | body `{"activate": true, "holdout_ratio": 0.2}`；按事件时间回放构造训练集并训练 |
| `POST /api/v1/models/{version}/activate` | 校验 `spec_hash`，不兼容 → 422 |

样本少于 20 条曝光时返回 422（`样本不足，无法训练`）。

---

## 索引 / 任务

| 接口 | 说明 |
| --- | --- |
| `GET /api/v1/index/status` | 版本、构建时间、物品/标签/类目/i2i/热度/新品数量、构建统计 |
| `POST /api/v1/index/refresh` | 排队重建（去重键 5 秒窗口）→ `{"queued": true, "job_id": 4}` |
| `GET /api/v1/jobs` | `status` 可选，`limit`(1..200)；含 `depth` |
| `POST /api/v1/jobs/{job_id}/replay` | 死信重放：重置尝试次数并立即可见 |

任务状态：`pending` → `running` → `done` / `dead`。失败按 `base·2^(n-1)` 退避，超过 `max_attempts` 进死信。

---

## 审计 / 密钥 / 运维

| 接口 | 说明 |
| --- | --- |
| `GET /api/v1/audit?limit=50` | 审计尾链（`seq`、`actor`、`action`、`target`、`detail`、`hash`） |
| `GET /api/v1/audit/verify` | `{"ok": true, "checked": 41, "head": "..."}`；被篡改返回 `ok=false` + `broken_at` |
| `GET /api/v1/scopes` | 全部作用域及说明 |
| `POST /api/v1/keys` | body `{"name": "...", "scopes": [...]}` → 返回明文 `token`（仅此一次） |
| `DELETE /api/v1/keys/{key_id}` | 吊销（立即生效） |
| `GET /api/v1/overview` | 目录/索引/反馈/实验/模型/任务/特征规格总览 |
| `GET /metrics` | Prometheus 文本指标 |
| `GET /health` | 公开：`status`、`items`、`index_version`、`model_version`、`worker` |

---

## 命令行

```bash
python -m cascade.cli [--data-dir DIR | --db PATH] <command>
```

| 命令 | 说明 |
| --- | --- |
| `seed [--items N] [--users N] [--rounds N]` | 跑真实链路造曝光/点击 → 训练模型 → 建演示实验 → 签发全权限 Key |
| `refresh` | 重建索引并打印统计 |
| `train [--no-activate]` | 用历史事件训练并（默认）激活 |
| `token [--scopes a,b] [--name X]` | 签发 Key，令牌写入 `<db>.token` |
| `verify` | 六项自检：审计链、模型特征哈希、统计一致性、事件幂等、实验层互斥、索引加载 |
| `serve [--host] [--port]` | 启动 HTTP 服务 |

> 全局参数（`--data-dir` / `--db`）必须写在子命令**前面**。

## 环境变量

全部以 `CASCADE_` 为前缀，未设置时用默认值：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DATA_DIR` / `DB_PATH` | `data` / `data/cascade.db` | 数据目录与库路径 |
| `RECOMMEND_BUDGET_MS` | 400 | 默认时间预算 |
| `RECALL_LIMIT_PER_CHANNEL` | 300 | 每路召回上限 |
| `RECALL_POOL` | 800 | 合并后候选池上限 |
| `RANK_POOL` | 200 | 进入重排的候选数 |
| `MAX_N` | 50 | 单次返回上限 |
| `IMPRESSION_DEDUP_MS` | 24h | 同一物品的曝光去重窗口 |
| `PROFILE_WINDOW_MS` | 30d | 画像回看窗口 |
| `STATS_CACHE_TTL_MS` | 3000 | 物品统计缓存 TTL |
| `INDEX_REFRESH_SECONDS` | 0 | >0 时后台定时重建索引 |
| `READ_RPS` / `READ_BURST` | 200 / 400 | 读桶 |
| `WRITE_RPS` / `WRITE_BURST` | 100 / 200 | 写桶 |
| `WORKER_ENABLED` | true | 是否启动后台 worker |
| `WORKER_POLL_MS` | 200 | 轮询间隔 |
| `JOB_LEASE_MS` / `JOB_MAX_ATTEMPTS` / `JOB_BACKOFF_BASE_MS` | 30000 / 5 / 1000 | 队列参数 |
| `SEED_ITEMS` / `SEED_USERS` | 600 / 200 | seed 默认规模 |
