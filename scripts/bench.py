"""压测：推荐吞吐 / 延迟分位、反馈摄入吞吐、索引重建耗时。

用法：python scripts/bench.py --base http://127.0.0.1:8080 --token ck_xxx
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
import uuid
from typing import Any

import httpx


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(len(ordered) * ratio) - 1))
    return ordered[index]


def run_load(base: str, token: str, concurrency: int, per_thread: int, n: int) -> dict[str, Any]:
    user_pool = [f"bench{index:03d}" for index in range(24)]
    latencies: list[float] = []
    errors: list[int] = []
    windows: list[tuple[float, float]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(concurrency)

    def worker(worker_index: int) -> None:
        client = httpx.Client(base_url=base, timeout=60.0, headers={"X-API-Key": token})
        local: list[float] = []
        local_errors: list[int] = []
        try:
            barrier.wait()
            # 预热：首请求要付建连 + 服务端线程唤醒的固定成本，不预热会让均值被
            # 单个 600ms 的冷启动样本拉高（p95 却仍然很低，看起来像自相矛盾）。
            for warm in range(2):
                client.post("/api/v1/recommend",
                            json={"user_id": user_pool[(worker_index + warm) % len(user_pool)], "n": n})
            began = time.perf_counter()
            for step in range(per_thread):
                user = user_pool[(worker_index + step) % len(user_pool)]
                started = time.perf_counter()
                response = client.post("/api/v1/recommend", json={"user_id": user, "n": n})
                local.append((time.perf_counter() - started) * 1000)
                if response.status_code != 200:
                    local_errors.append(response.status_code)
            ended = time.perf_counter()
        finally:
            client.close()
            with lock:
                latencies.extend(local)
                errors.extend(local_errors)
                windows.append((began, ended))

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # 吞吐只按「所有线程都在发请求」的窗口算：线程创建、建连、关闭都排除在外，
    # 否则并发 1 时会被固定开销压成 30 qps，与 3ms 的 p50 自相矛盾。
    started = min(window[0] for window in windows) if windows else 0.0
    ended = max(window[1] for window in windows) if windows else 0.0
    elapsed = max(ended - started, 1e-9)
    total = len(latencies)
    return {
        "concurrency": concurrency,
        "requests": total,
        "errors": len(errors),
        "qps": round(total / elapsed, 1) if elapsed else 0.0,
        "p50_ms": round(percentile(latencies, 0.5), 2),
        "p95_ms": round(percentile(latencies, 0.95), 2),
        "p99_ms": round(percentile(latencies, 0.99), 2),
        "mean_ms": round(statistics.fmean(latencies), 2) if latencies else 0.0,
    }


def bench_feedback(base: str, token: str, batch: int, rounds: int) -> dict[str, Any]:
    client = httpx.Client(base_url=base, timeout=60.0, headers={"X-API-Key": token})
    try:
        items = client.get("/api/v1/items", params={"limit": 50}).json()["items"]
        if not items:
            return {"skipped": "目录为空"}
        events_per_round = []
        now = int(time.time() * 1000)
        for round_index in range(rounds):
            events = []
            for index in range(batch):
                item = items[index % len(items)]["item_id"]
                events.append({
                    "impression_id": f"bench-{uuid.uuid4().hex}",
                    "type": "impression",
                    "user_id": f"bfeed{index % 40}",
                    "item_id": item,
                    "ts": now - round_index * 1000,
                    "meta": {"recall_score": 0.5, "sources": ["bench"]},
                })
            events_per_round.append(events)
        started = time.perf_counter()
        accepted = 0
        for events in events_per_round:
            response = client.post("/api/v1/feedback", json={"events": events})
            if response.status_code == 200:
                accepted += response.json()["accepted"]
        elapsed = time.perf_counter() - started
        return {
            "batch": batch,
            "rounds": rounds,
            "accepted": accepted,
            "events_per_second": round(accepted / elapsed, 1) if elapsed else 0.0,
            "elapsed_ms": round(elapsed * 1000, 1),
        }
    finally:
        client.close()


def bench_index(base: str, token: str) -> dict[str, Any]:
    client = httpx.Client(base_url=base, timeout=60.0, headers={"X-API-Key": token})
    try:
        before = client.get("/api/v1/index/status").json()
        started = time.perf_counter()
        client.post("/api/v1/index/refresh")
        deadline = time.time() + 60
        while time.time() < deadline:
            jobs = client.get("/api/v1/jobs", params={"limit": 5}).json()["jobs"]
            if any(job["kind"] == "index.refresh" and job["status"] == "done" for job in jobs):
                break
            time.sleep(0.05)
        elapsed = (time.perf_counter() - started) * 1000
        after = client.get("/api/v1/index/status").json()
        return {
            "items": after.get("items", 0),
            "i2i_edges": after.get("i2i_edges", 0),
            "version_before": before.get("version"),
            "version_after": after.get("version"),
            "rebuild_ms": round(elapsed, 1),
        }
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cascade 压测")
    parser.add_argument("--base", default=os.environ.get("CASCADE_BASE", "http://127.0.0.1:8080"))
    parser.add_argument("--token", default=os.environ.get("CASCADE_TOKEN"))
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--per-thread", type=int, default=25)
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args(argv)
    if not args.token:
        print("需要 --token", file=sys.stderr)
        return 2

    report: dict[str, Any] = {"recommend": [], "feedback": None, "index": None}
    for concurrency in (1, 4, 8, 16):
        result = run_load(args.base, args.token, concurrency, args.per_thread, args.n)
        report["recommend"].append(result)
        print(f"推荐 c={result['concurrency']:>2} · {result['requests']:>4} 次 · {result['qps']:>7} qps · "
              f"p50 {result['p50_ms']:>7}ms · p95 {result['p95_ms']:>7}ms · p99 {result['p99_ms']:>7}ms · "
              f"错误 {result['errors']}")
    report["feedback"] = bench_feedback(args.base, args.token, args.batch, args.rounds)
    print(f"反馈摄入 · 批 {args.batch} × {args.rounds} · {report['feedback'].get('events_per_second')} 事件/s")
    report["index"] = bench_index(args.base, args.token)
    print(f"索引重建 · {report['index'].get('items')} 物品 / {report['index'].get('i2i_edges')} 条 i2i · "
          f"{report['index'].get('rebuild_ms')}ms")

    output = os.environ.get("CASCADE_BENCH_OUT")
    if output:
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(f"结果已写入 {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
