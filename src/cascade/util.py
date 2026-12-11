"""通用工具：时间、规范化 JSON、哈希与数值辅助。

所有「落库即哈希」的地方都必须使用 :func:`canonical`，保证审计链校验不因
字典键序或浮点表示漂移而失败（历史项目踩过的真实坑）。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from typing import Any, Iterable

MS_PER_DAY = 86_400_000


def now_ms() -> int:
    return int(time.time() * 1000)


def ms_to_iso(ms: int | None) -> str:
    if not ms:
        return ""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_to_ms(value: str) -> int:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def canonical(obj: Any) -> str:
    """确定性 JSON：键排序、无多余空格、非 ASCII 不转义。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def blake2b_hex(text: str, size: int = 8) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=size).hexdigest()


def bucket_of(salt: str, key: str, mod: int = 10_000) -> int:
    """把任意 key 稳定映射到 [0, mod) —— 实验分流与分片的唯一来源。"""
    digest = hashlib.blake2b(f"{salt}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % mod


def clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    a = {x for x in left if x}
    b = {x for x in right if x}
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def decay(age_ms: float, half_life_ms: float) -> float:
    if age_ms <= 0:
        return 1.0
    if half_life_ms <= 0:
        return 0.0
    return 0.5 ** (age_ms / half_life_ms)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def percent(numer: float, denom: float) -> float:
    if not denom:
        return 0.0
    return numer / denom


def chunks(seq: list[Any], size: int) -> list[list[Any]]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]
