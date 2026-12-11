"""演示数据生成：不是随机灌数据，而是**跑真实的推荐链路制造流量**。

只有这样才能得到有学习价值的样本：
* 曝光事件来自 ``Recommender`` 的真实输出，因此 meta 里带着 ``recall_score``
  与召回来源，训练集用的是同一套线上特征；
* 点击由「潜在偏好 + 位置衰减」的概率模型决定，模型才有可学的信号（AUC 才能
  显著高于 0.5）；
* 事件时间横跨数天，训练集回放才能体现出时间衰减与 PIT 语义。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .api import Services
from .config import Settings
from .model import train_and_register
from .pipeline import RecommendRequest
from .util import MS_PER_DAY, now_ms

CATEGORY_TAGS: dict[str, list[str]] = {
    "数码": ["降噪", "无线", "机械键盘", "高刷", "便携", "长续航", "直播", "拍照"],
    "家居": ["北欧", "收纳", "棉麻", "厨房", "香薰", "落地灯", "小户型", "实木"],
    "服饰": ["通勤", "oversize", "纯棉", "复古", "户外", "真丝", "秋冬", "运动"],
    "图书": ["架构", "历史", "心理学", "商业", "科幻", "散文", "编程", "经济学"],
    "运动": ["跑步", "瑜伽", "力量训练", "骑行", "徒步", "游泳", "球类", "护具"],
    "美妆": ["保湿", "持妆", "敏感肌", "防晒", "口红", "精华", "卸妆", "香氛"],
    "食品": ["咖啡", "低卡", "坚果", "茶饮", "烘焙", "速食", "有机", "礼盒"],
    "母婴": ["纸尿裤", "辅食", "安全座椅", "绘本", "推车", "洗护", "玩具", "喂养"],
}
SUFFIXES = ["Pro", "Air", "Lite", "Max", "青春版", "经典款", "旗舰版", "2 代"]


@dataclass
class LatentPreference:
    categories: set[str]
    tags: set[str]
    activity: float


def generate_items(count: int, rng: random.Random, now: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    categories = list(CATEGORY_TAGS)
    for index in range(count):
        category = categories[index % len(categories)]
        pool = CATEGORY_TAGS[category]
        tags = rng.sample(pool, k=rng.choice([1, 2, 2, 3]))
        title = f"{tags[0]}{category[:-1] if len(category) > 1 else category}·{rng.choice(SUFFIXES)} {index:03d}"
        # 15% 的物品是「近期新品」，用于探索/冷启动演示
        age_days = rng.randint(0, 2) if rng.random() < 0.15 else rng.randint(3, 90)
        items.append({
            "item_id": f"i{index:04d}",
            "title": title,
            "category": category,
            "tags": tags,
            "price_cents": rng.choice([1990, 2990, 4990, 9900, 15900, 25900, 49900, 89900]),
            "status": "active",
            "created_at": now - age_days * MS_PER_DAY,
        })
    return items


def generate_users(count: int, rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, LatentPreference]]:
    users: list[dict[str, Any]] = []
    prefs: dict[str, LatentPreference] = {}
    categories = list(CATEGORY_TAGS)
    for index in range(count):
        user_id = f"u{index:04d}"
        segment = rng.choice(["new", "active", "active", "active", "dormant"])
        users.append({"user_id": user_id, "segment": segment})
        main = rng.sample(categories, k=rng.choice([1, 1, 2]))
        tags: set[str] = set()
        for category in main:
            tags |= set(rng.sample(CATEGORY_TAGS[category], k=rng.randint(1, 3)))
        prefs[user_id] = LatentPreference(
            categories=set(main),
            tags=tags,
            activity=0.25 if segment == "new" else (0.6 if segment == "dormant" else 1.0),
        )
    return users, prefs


def click_probability(pref: LatentPreference, item: dict[str, Any], position: int) -> float:
    base = 0.02
    if item["category"] in pref.categories:
        base += 0.30
    base += 0.09 * len(set(item["tags"]) & pref.tags)
    base *= 1.0 / (1.0 + 0.06 * position)
    return min(0.8, base * pref.activity)


def seed(settings: Settings, *, items: int | None = None, users: int | None = None,
         rounds: int = 6, seed_value: int = 20261211, retrain: bool = True,
         verbose: bool = True) -> dict[str, Any]:
    rng = random.Random(seed_value)
    moment = now_ms()
    settings.ensure_dirs()
    services = Services.build(settings)
    # 灌数据时关闭曝光去重，让同一用户可以被反复服务，快速积累样本
    demo_settings = replace(settings, impression_dedup_ms=0, stats_cache_ttl_ms=0)
    recommender = services.recommender.__class__(
        services.db, demo_settings, services.index, services.feedback,
        services.experiments, services.models,
    )

    item_count = items or settings.seed_items
    user_count = users or settings.seed_users
    payload_items = generate_items(item_count, rng, moment)
    payload_users, prefs = generate_users(user_count, rng)

    services.catalog.bulk_upsert(payload_items)
    for user in payload_users:
        services.catalog.ensure_user(user["user_id"], segment=user["segment"])
    if verbose:
        print(f"[seed] 目录：{item_count} 物品 / {user_count} 用户")

    index_map = {item["item_id"]: item for item in payload_items}
    services.index.rebuild(now=moment)

    span = 4 * MS_PER_DAY
    impressions = 0
    clicks = 0
    started = now_ms()
    for round_index in range(rounds):
        round_ts = moment - span + int(span * (round_index + 0.5) / rounds)
        for user in payload_users:
            pref = prefs[user["user_id"]]
            outcome = recommender.recommend(RecommendRequest(user_id=user["user_id"], n=12,
                                                             surface="home", debug=False))
            if not outcome["items"]:
                continue
            events: list[dict[str, Any]] = []
            for entry in outcome["items"]:
                view = index_map.get(entry["item_id"], {})
                events.append({
                    "impression_id": entry["impression_id"],
                    "type": "impression",
                    "user_id": user["user_id"],
                    "item_id": entry["item_id"],
                    "ts": round_ts,
                    "request_id": outcome["request_id"],
                    "surface": "home",
                    "position": entry["position"],
                    # 归因串必须用**实验 ID**而不是层名：报告是按 exp_id 解析复合串的，
                    # 写成 "recall=control" 会让所有实验的曝光数恒为 0。
                    "variant": ",".join(f"{v['experiment_id']}={v['variant']}"
                                        for v in outcome["experiments"].values()),
                    "source": ",".join(entry["recall"]["sources"]),
                    "meta": {"recall_score": entry["recall"]["score"],
                             "sources": entry["recall"]["sources"]},
                })
                if rng.random() < click_probability(pref, view or {"category": "", "tags": []},
                                                    entry["position"]):
                    events.append({
                        "impression_id": entry["impression_id"],
                        "type": "click",
                        "user_id": user["user_id"],
                        "item_id": entry["item_id"],
                        "ts": round_ts + rng.randint(1, 40) * 1000,
                        "request_id": outcome["request_id"],
                        "surface": "home",
                        "position": entry["position"],
                        "source": "home",
                        "meta": {},
                    })
                    clicks += 1
            result = services.feedback.ingest(events)
            impressions += sum(1 for event in events if event["type"] == "impression")
            _ = result
        if verbose:
            print(f"[seed] 第 {round_index + 1}/{rounds} 轮：累计曝光 {impressions}，点击 {clicks}")

    services.feedback.invalidate()
    services.index.rebuild()
    summary: dict[str, Any] = {
        "items": item_count,
        "users": user_count,
        "impressions": impressions,
        "clicks": clicks,
        "ctr": round(clicks / impressions, 4) if impressions else 0.0,
        "elapsed_ms": now_ms() - started,
    }
    if retrain:
        record = train_and_register(services.db, settings, services.models,
                                    services.index.snapshot().items, activate=True, audit=services.audit)
        summary["model"] = {"version": record["version"], "metrics": record["metrics"]}
        if verbose:
            print(f"[seed] 训练完成：v{record['version']} AUC={record['metrics'].get('auc')}")
    return summary


def seed_experiments(services: Services) -> dict[str, Any]:
    """预置两个实验：一个已运行（召回权重），一个草稿（重排多样性）。"""
    existing = {exp["experiment_id"] for exp in services.experiments.list()}
    created: list[str] = []
    if "exp_i2i_boost" not in existing:
        services.experiments.create({
            "experiment_id": "exp_i2i_boost",
            "name": "协同召回加权",
            "layer": "recall",
            "traffic_pct": 60.0,
            "variants": [
                {"name": "control", "weight": 50, "config": {}},
                {"name": "i2i_strong", "weight": 50,
                 "config": {"channel_weights": {"i2i": 1.8, "trending": 0.6}}},
            ],
        })
        services.experiments.start("exp_i2i_boost", actor="seed")
        created.append("exp_i2i_boost")
    if "exp_div_diversity" not in existing:
        services.experiments.create({
            "experiment_id": "exp_div_diversity",
            "name": "重排多样性加强",
            "layer": "rerank",
            "traffic_pct": 40.0,
            "variants": [
                {"name": "control", "weight": 50, "config": {"diversity_lambda": 0.35}},
                {"name": "diverse", "weight": 50, "config": {"diversity_lambda": 0.65, "explore_ratio": 0.2}},
            ],
        })
        created.append("exp_div_diversity")
    return {"created": created}


def write_token(settings: Settings, token: str) -> Path:
    path = Path(str(settings.db_path) + ".token")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(token, encoding="utf-8")
    return path


def seed_all(settings: Settings, *, items: int | None = None, users: int | None = None,
             rounds: int = 6) -> dict[str, Any]:
    # 实验必须先于流量创建：曝光记录里的变体归因是「服务端写入」的，
    # 若实验在造完数据之后才建，演示库里所有实验报告都会是 0 曝光。
    services = Services.build(settings)
    experiments = seed_experiments(services)
    summary = seed(settings, items=items, users=users, rounds=rounds)
    services = Services.build(settings)
    summary["experiments"] = experiments
    summary["jobs"] = services.jobs.list(limit=5)
    return summary
