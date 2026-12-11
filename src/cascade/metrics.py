"""自实现的 Prometheus 文本指标。

不引入 prometheus_client —— 只需要 counter/gauge/直方图三类，自己实现能让
标签基数完全受控（推荐系统最容易被 user_id 之类的标签打爆）。
"""

from __future__ import annotations

import threading
from typing import Iterable

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


def _labels(key: tuple[tuple[str, str], ...]) -> str:
    if not key:
        return ""
    body = ",".join(f'{k}="{v}"' for k, v in key)
    return "{" + body + "}"


class Counter:
    def __init__(self, name: str, help_text: str, labels: Iterable[str] = ()) -> None:
        self.name = name
        self.help = help_text
        self.label_names = tuple(labels)
        self._values: dict[tuple[tuple[str, str], ...], float] = {}
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = tuple((name, labels[name]) for name in self.label_names)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def value(self, **labels: str) -> float:
        key = tuple((name, labels[name]) for name in self.label_names)
        with self._lock:
            return self._values.get(key, 0.0)

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} counter"]
        with self._lock:
            snapshot = dict(self._values)
        if not snapshot:
            lines.append(f"{self.name} 0")
        for key, value in sorted(snapshot.items()):
            lines.append(f"{self.name}{_labels(key)} {value:g}")
        return lines


class Gauge:
    def __init__(self, name: str, help_text: str, labels: Iterable[str] = ()) -> None:
        self.name = name
        self.help = help_text
        self.label_names = tuple(labels)
        self._values: dict[tuple[tuple[str, str], ...], float] = {}
        self._lock = threading.Lock()

    def set(self, value: float, **labels: str) -> None:
        key = tuple((name, labels[name]) for name in self.label_names)
        with self._lock:
            self._values[key] = float(value)

    def get(self, **labels: str) -> float:
        key = tuple((name, labels[name]) for name in self.label_names)
        with self._lock:
            return self._values.get(key, 0.0)

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} gauge"]
        with self._lock:
            snapshot = dict(self._values)
        for key, value in sorted(snapshot.items()):
            lines.append(f"{self.name}{_labels(key)} {value:g}")
        return lines


class Histogram:
    def __init__(self, name: str, help_text: str, labels: Iterable[str] = ()) -> None:
        self.name = name
        self.help = help_text
        self.label_names = tuple(labels)
        self._counts: dict[tuple[tuple[str, str], ...], list[int]] = {}
        self._sums: dict[tuple[tuple[str, str], ...], float] = {}
        self._totals: dict[tuple[tuple[str, str], ...], int] = {}
        self._lock = threading.Lock()

    def observe(self, value: float, **labels: str) -> None:
        key = tuple((name, labels[name]) for name in self.label_names)
        with self._lock:
            counts = self._counts.setdefault(key, [0] * len(BUCKETS))
            for index, bound in enumerate(BUCKETS):
                if value <= bound:
                    counts[index] += 1
                    break
            self._sums[key] = self._sums.get(key, 0.0) + value
            self._totals[key] = self._totals.get(key, 0) + 1

    def snapshot(self, **labels: str) -> dict[str, float]:
        key = tuple((name, labels[name]) for name in self.label_names)
        with self._lock:
            counts = list(self._counts.get(key, [0] * len(BUCKETS)))
            total = self._totals.get(key, 0)
            total_sum = self._sums.get(key, 0.0)
        return {
            "count": float(total),
            "sum": total_sum,
            "buckets": counts,  # type: ignore[dict-item]
        }

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        with self._lock:
            keys = list(self._counts.keys())
        for key in keys:
            counts = self._counts.get(key, [])
            cumulative = 0
            for index, bound in enumerate(BUCKETS):
                cumulative += counts[index] if index < len(counts) else 0
                lines.append(f"{self.name}_bucket{_labels(key + (('le', f'{bound:g}'),))} {cumulative}")
            total = self._totals.get(key, 0)
            lines.append(f"{self.name}_bucket{_labels(key + (('le', '+Inf'),))} {total}")
            lines.append(f"{self.name}_sum{_labels(key)} {self._sums.get(key, 0.0):g}")
            lines.append(f"{self.name}_count{_labels(key)} {total}")
        return lines


class Metrics:
    def __init__(self) -> None:
        self.recommend_total = Counter("cascade_recommend_total", "推荐请求数", ("status",))
        self.recommend_latency = Histogram("cascade_recommend_seconds", "推荐端到端耗时")
        self.recall_hits = Counter("cascade_recall_hits_total", "各召回通道产出候选数", ("channel",))
        self.stage_latency = Histogram("cascade_stage_seconds", "级联各阶段耗时", ("stage",))
        self.feedback_total = Counter("cascade_feedback_total", "反馈事件摄入数", ("type", "result"))
        self.degraded = Counter("cascade_degraded_total", "降级触发次数", ("stage", "reason"))
        self.partial = Counter("cascade_partial_total", "返回部分结果的请求数", ("reason",))
        self.auth_failures = Counter("cascade_auth_failures_total", "鉴权失败次数", ("reason",))
        self.ratelimited = Counter("cascade_ratelimited_total", "被限流的请求数", ("bucket",))
        self.jobs = Counter("cascade_jobs_total", "任务状态变化", ("kind", "status"))
        self.audit_entries = Gauge("cascade_audit_entries", "审计链条目数")
        self.index_version = Gauge("cascade_index_version", "当前索引版本")
        self.index_items = Gauge("cascade_index_items", "索引内物品数")
        self.model_version = Gauge("cascade_model_version", "在线排序模型版本")
        self.model_auc = Gauge("cascade_model_auc", "在线排序模型离线 AUC")
        self.catalog_items = Gauge("cascade_catalog_items", "目录内活跃物品数")
        self.queue_depth = Gauge("cascade_queue_depth", "待执行任务数", ("kind",))

    def render(self) -> str:
        lines: list[str] = []
        for attr in dir(self):
            if attr.startswith("_"):
                continue
            metric = getattr(self, attr)
            if isinstance(metric, (Counter, Gauge, Histogram)):
                lines.extend(metric.render())
        return "\n".join(lines) + "\n"


METRICS = Metrics()
