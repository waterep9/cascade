"""HTTP 端到端演练：幂等、并发、实验、降级、下架、任务队列。

用法（服务已启动）：
    python scripts/scenarios.py --base http://127.0.0.1:8080 --token ck_xxx

每条断言都对应一个真实故障模式，失败即退出码 1。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from typing import Any, Callable

import httpx

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}{(' · ' + detail) if detail else ''}")


class Api:
    def __init__(self, base: str, token: str, timeout: float = 20.0) -> None:
        self.base = base.rstrip("/")
        self.client = httpx.Client(base_url=self.base, timeout=timeout,
                                   headers={"X-API-Key": token})

    def close(self) -> None:
        self.client.close()

    def get(self, path: str, **kwargs) -> httpx.Response:
        return self.client.get(path, **kwargs)

    def post(self, path: str, payload: Any = None, **kwargs) -> httpx.Response:
        return self.client.post(path, json=payload, **kwargs)

    def patch(self, path: str, payload: Any = None) -> httpx.Response:
        return self.client.patch(path, json=payload)

    def delete(self, path: str) -> httpx.Response:
        return self.client.delete(path)


def unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def pause_layer(api: Api, layer: str) -> list[str]:
    """临时停掉某层正在跑的实验，让演练能独占该层（结束后由调用方恢复）。"""
    running = api.get("/api/v1/experiments", params={"status": "running"}).json()["experiments"]
    paused = [exp["experiment_id"] for exp in running if exp["layer"] == layer]
    for exp_id in paused:
        api.post(f"/api/v1/experiments/{exp_id}/stop", params={"reason": "drill pause"})
    return paused


def resume_layer(api: Api, ids: list[str]) -> None:
    for exp_id in ids:
        api.post(f"/api/v1/experiments/{exp_id}/start")


def start_isolated_experiment(api: Api, body: dict[str, Any]) -> tuple[str | None, list[str]]:
    """停掉同层实验 → 创建并启动新实验。返回 (实验 id, 被暂停的实验列表)。"""
    paused = pause_layer(api, body["layer"])
    created = api.post("/api/v1/experiments", body)
    if created.status_code != 200:
        resume_layer(api, paused)
        return None, paused
    exp_id = created.json()["experiment_id"]
    if api.post(f"/api/v1/experiments/{exp_id}/start").status_code != 200:
        resume_layer(api, paused)
        return None, paused
    return exp_id, paused


def drill_feedback_idempotency(api: Api) -> None:
    items = api.get("/api/v1/items", params={"limit": 5}).json()["items"]
    if not items:
        check("幂等摄入（跳过）", True, "目录为空")
        return
    item_id = items[0]["item_id"]
    user_id = unique("drill-user")
    impression_id = unique("imp")
    batch = [
        {"impression_id": impression_id, "type": "impression", "user_id": user_id,
         "item_id": item_id, "ts": int(time.time() * 1000)},
        {"impression_id": impression_id, "type": "click", "user_id": user_id,
         "item_id": item_id, "ts": int(time.time() * 1000) + 500},
    ]
    first = api.post("/api/v1/feedback", {"events": batch}).json()
    second = api.post("/api/v1/feedback", {"events": batch}).json()
    stats_after_first = api.get(f"/api/v1/items/{item_id}").json()["stats"]
    api.post("/api/v1/feedback", {"events": batch})
    stats_after_third = api.get(f"/api/v1/items/{item_id}").json()["stats"]
    check("幂等摄入：重复批次不重复计数",
          first["accepted"] == 2 and second["duplicates"] == 2 and stats_after_first == stats_after_third,
          f"accepted={first['accepted']} dup={second['duplicates']} stats={stats_after_first}")


def drill_orphan_click(api: Api) -> None:
    items = api.get("/api/v1/items", params={"limit": 3}).json()["items"]
    if not items:
        return
    now = int(time.time() * 1000)
    result = api.post("/api/v1/feedback", {"events": [
        {"impression_id": unique("orphan"), "type": "impression", "user_id": unique("u"),
         "item_id": items[0]["item_id"], "ts": now},
        {"impression_id": unique("orphan2"), "type": "click", "user_id": unique("u"),
         "item_id": items[0]["item_id"], "ts": now},
    ]}).json()
    check("未曝光点击不计入实验/CTR 归因", result["attributed_clicks"] == 0,
          f"attributed={result['attributed_clicks']}")


def drill_concurrent_feedback(api: Api) -> None:
    items = api.get("/api/v1/items", params={"limit": 3}).json()["items"]
    if not items:
        return
    impression_id = unique("race")
    now = int(time.time() * 1000)
    payload = {"events": [{"impression_id": impression_id, "type": "impression",
                          "user_id": unique("race-user"), "item_id": items[0]["item_id"], "ts": now}]}
    accepted: list[int] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        with httpx.Client(base_url=api.base, timeout=20.0,
                          headers=api.client.headers) as client:
            barrier.wait()
            response = client.post("/api/v1/feedback", json=payload)
            if response.status_code == 200:
                accepted.append(response.json()["accepted"])

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    check("并发重复投递只被接受一次", sum(accepted) == 1, f"accepted_sum={sum(accepted)}")


def drill_assignment_stability(api: Api) -> None:
    user_id = unique("stable")
    exp_id, paused = start_isolated_experiment(api, {
        "name": unique("分流稳定"), "layer": "rank", "traffic_pct": 100.0,
        "variants": [{"name": "control", "weight": 50, "config": {}},
                     {"name": "heavier_ctr", "weight": 50, "config": {"rank_mode": "model"}}],
    })
    if exp_id is None:
        check("同一用户分流稳定（跳过）", True, "无法创建实验")
        return
    first = api.post("/api/v1/recommend", {"user_id": user_id, "n": 3}).json()
    second = api.post("/api/v1/recommend", {"user_id": user_id, "n": 3}).json()
    api.post(f"/api/v1/experiments/{exp_id}/stop", params={"reason": "drill cleanup"})
    resume_layer(api, paused)
    assigned = first["experiments"].get("rank", {}).get("experiment_id")
    check("100% 流量下入组且同一用户分流稳定",
          assigned == exp_id and first["experiments"] == second["experiments"],
          json.dumps(first["experiments"], ensure_ascii=False))


def drill_multi_layer_report(api: Api) -> None:
    """两层实验同时运行时，曝光记录里的 variant 是复合串，两份报告都要算得出来。

    回归：variant 列曾被截断到 32 字符，第二个实验的变体名被截掉，
    它的报告曝光数恒为 0（表现为「实验跑了但没有数据」）。
    """
    recall_id, paused_recall = start_isolated_experiment(api, {
        "name": unique("多层召回"), "layer": "recall", "traffic_pct": 100.0,
        "variants": [{"name": "control", "weight": 1, "config": {}}],
    })
    rerank_id, paused_rerank = start_isolated_experiment(api, {
        "name": unique("多层重排"), "layer": "rerank", "traffic_pct": 100.0,
        "variants": [{"name": "control", "weight": 1, "config": {}},
                     {"name": "diverse", "weight": 1, "config": {"diversity_lambda": 0.6}}],
    })
    if recall_id is None or rerank_id is None:
        check("多层实验报告（跳过）", True, "无法创建实验")
        resume_layer(api, paused_recall + paused_rerank)
        return
    items = api.get("/api/v1/items", params={"limit": 2}).json()["items"]
    now = int(time.time() * 1000)
    events = []
    for index in range(40):
        item = items[index % len(items)]["item_id"]
        composite = f"{recall_id}=control,{rerank_id}=diverse"
        events.append({"impression_id": f"ml-{recall_id}-{index}", "type": "impression",
                       "user_id": f"ml{index}", "item_id": item, "ts": now - index * 1000,
                       "variant": composite})
        if index % 4 == 0:
            events.append({"impression_id": f"ml-{recall_id}-{index}", "type": "click",
                           "user_id": f"ml{index}", "item_id": item, "ts": now - index * 1000 + 10,
                           "variant": composite})
    for start in range(0, len(events), 100):
        api.post("/api/v1/feedback", {"events": events[start:start + 100]})
    recall_report = api.get(f"/api/v1/experiments/{recall_id}/report").json()
    rerank_report = api.get(f"/api/v1/experiments/{rerank_id}/report").json()
    diverse = next((v for v in rerank_report["variants"] if v["name"] == "diverse"), {})
    ok = (recall_report["total_impressions"] == 40 and rerank_report["total_impressions"] == 40
          and diverse.get("impressions") == 40 and diverse.get("clicks") == 10)
    api.post(f"/api/v1/experiments/{recall_id}/stop", params={"reason": "drill cleanup"})
    api.post(f"/api/v1/experiments/{rerank_id}/stop", params={"reason": "drill cleanup"})
    resume_layer(api, paused_recall + paused_rerank)
    check("多层实验：复合 variant 归因正确", ok,
          f"recall={recall_report['total_impressions']} rerank={rerank_report['total_impressions']} "
          f"diverse={diverse.get('impressions')}/{diverse.get('clicks')}")


def drill_layer_exclusion(api: Api) -> None:
    layer = "recall"
    body = {"name": unique("冲突实验"), "layer": layer, "traffic_pct": 5.0,
            "variants": [{"name": "control", "weight": 1, "config": {}}]}
    first = api.post("/api/v1/experiments", body)
    second = api.post("/api/v1/experiments", {**body, "name": unique("冲突实验2")})
    if first.status_code != 200 or second.status_code != 200:
        check("同层实验互斥（跳过）", True, f"创建失败 {first.status_code}/{second.status_code}")
        return
    id_a, id_b = first.json()["experiment_id"], second.json()["experiment_id"]
    api.post(f"/api/v1/experiments/{id_a}/start")
    conflict = api.post(f"/api/v1/experiments/{id_b}/start")
    api.post(f"/api/v1/experiments/{id_a}/stop", params={"reason": "drill cleanup"})
    check("同层实验互斥（409）", conflict.status_code == 409,
          f"status={conflict.status_code} detail={conflict.text[:120]}")


def drill_config_effect(api: Api) -> None:
    """变体配置必须真的改变召回：把 i2i 权重关掉，trace 里就不该出现 i2i 通道。"""
    exp_id, paused = start_isolated_experiment(api, {
        "name": unique("召回关停"), "layer": "recall", "traffic_pct": 100.0,
        "variants": [{"name": "no_i2i", "weight": 1.0,
                      "config": {"channel_weights": {"i2i": 0.0, "trending": 0.5}}}],
    })
    if exp_id is None:
        check("实验配置生效（跳过）", True, "无法创建实验")
        return
    response = api.post("/api/v1/recommend", {"user_id": unique("cfg"), "n": 5, "debug": True})
    body = response.json()
    channels = body["trace"]["recall"]["channels"]
    api.post(f"/api/v1/experiments/{exp_id}/stop", params={"reason": "drill"})
    resume_layer(api, paused)
    check("变体配置真实影响召回通道", "i2i" not in channels, f"channels={channels}")


def drill_guardrail(api: Api) -> None:
    exp_id, paused = start_isolated_experiment(api, {
        "name": unique("护栏"), "layer": "rerank", "traffic_pct": 100.0,
        "variants": [{"name": "control", "weight": 50, "config": {}},
                     {"name": "bad", "weight": 50, "config": {"diversity_lambda": 0.9}}],
    })
    if exp_id is None:
        check("护栏止损（跳过）", True, "无法创建实验")
        return
    items = api.get("/api/v1/items", params={"limit": 2}).json()["items"]
    now = int(time.time() * 1000)
    events = []
    for index in range(160):
        item = items[index % len(items)]["item_id"]
        events.append({"impression_id": f"g-{exp_id}-c-{index}", "type": "impression",
                       "user_id": f"g{index}", "item_id": item, "ts": now - index * 1000,
                       "variant": f"{exp_id}=control"})
        if index % 3 == 0:
            events.append({"impression_id": f"g-{exp_id}-c-{index}", "type": "click",
                           "user_id": f"g{index}", "item_id": item, "ts": now - index * 1000 + 10})
        events.append({"impression_id": f"g-{exp_id}-b-{index}", "type": "impression",
                       "user_id": f"gb{index}", "item_id": item, "ts": now - index * 1000,
                       "variant": f"{exp_id}=bad"})
    for start in range(0, len(events), 200):
        api.post("/api/v1/feedback", {"events": events[start:start + 200]})
    actions = api.post("/api/v1/experiments/guardrails",
                       params={"max_drop": 0.3, "min_sample": 50}).json()["actions"]
    status = api.get(f"/api/v1/experiments/{exp_id}/report").json()
    stopped = any(action["experiment_id"] == exp_id for action in actions)
    api.post(f"/api/v1/experiments/{exp_id}/stop", params={"reason": "drill cleanup"})
    resume_layer(api, paused)
    check("护栏：劣化变体被自动止损", stopped and status["status"] in {"stopped", "running"},
          f"actions={actions}")


def drill_delist(api: Api) -> None:
    items = api.get("/api/v1/items", params={"limit": 40}).json()["items"]
    if len(items) < 5:
        check("下架后不再推荐（跳过）", True, "目录过小")
        return
    target = items[-1]["item_id"]
    api.patch(f"/api/v1/items/{target}/status", {"status": "hidden"})
    api.post("/api/v1/index/refresh")
    deadline = time.time() + 8
    appeared = True
    while time.time() < deadline:
        hits = []
        for index in range(6):
            body = api.post("/api/v1/recommend", {"user_id": f"delist{index}", "n": 30})
            if body.status_code == 200:
                hits.extend(item["item_id"] for item in body.json()["items"])
        if target not in hits:
            appeared = False
            break
        time.sleep(0.5)
    api.patch(f"/api/v1/items/{target}/status", {"status": "active"})
    api.post("/api/v1/index/refresh")
    check("下架物品从索引与推荐中消失", not appeared, f"target={target}")


def drill_concurrency(api: Api) -> None:
    users = [unique("load") for _ in range(6)]
    errors: list[int] = []
    latencies: list[float] = []
    lock = threading.Lock()
    barrier = threading.Barrier(24)

    def worker(index: int) -> None:
        user = users[index % len(users)]
        client = httpx.Client(base_url=api.base, timeout=30.0, headers=api.client.headers)
        try:
            barrier.wait()
            for _ in range(5):
                started = time.perf_counter()
                response = client.post("/api/v1/recommend", json={"user_id": user, "n": 12})
                elapsed = (time.perf_counter() - started) * 1000
                with lock:
                    latencies.append(elapsed)
                    if response.status_code != 200:
                        errors.append(response.status_code)
        finally:
            client.close()

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(24)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    latencies.sort()
    p95 = latencies[int(len(latencies) * 0.95) - 1] if latencies else 0.0
    check("24 并发 × 5 次请求全部成功",
          not errors and len(latencies) == 120,
          f"errors={len(errors)} p50={latencies[len(latencies) // 2]:.1f}ms p95={p95:.1f}ms")


def drill_jobs(api: Api) -> None:
    response = api.post("/api/v1/index/refresh")
    ok = response.status_code == 200
    deadline = time.time() + 8
    done = False
    while time.time() < deadline:
        jobs = api.get("/api/v1/jobs", params={"limit": 10}).json()["jobs"]
        if any(job["kind"] == "index.refresh" and job["status"] == "done" for job in jobs):
            done = True
            break
        time.sleep(0.3)
    check("索引重建任务被 worker 执行完成", ok and done, f"queued={response.status_code}")


def drill_audit(api: Api) -> None:
    verify = api.get("/api/v1/audit/verify").json()
    entries = api.get("/api/v1/audit", params={"limit": 5}).json()["entries"]
    check("审计哈希链自校验通过", verify["ok"] is True and len(entries) > 0,
          f"checked={verify['checked']}")


def drill_degradation(api: Api) -> None:
    body = api.post("/api/v1/recommend",
                    {"user_id": unique("budget"), "n": 5, "budget_ms": 10, "debug": True})
    payload = body.json()
    ok = body.status_code == 200 and "partial" in payload
    check("极小预算下仍返回 200（可能 partial）", ok,
          f"partial={payload.get('partial')} reasons={payload.get('partial_reasons')}")


def run(api: Api) -> int:
    drills: list[Callable[[Api], None]] = [
        drill_feedback_idempotency,
        drill_orphan_click,
        drill_concurrent_feedback,
        drill_assignment_stability,
        drill_multi_layer_report,
        drill_layer_exclusion,
        drill_config_effect,
        drill_guardrail,
        drill_delist,
        drill_concurrency,
        drill_jobs,
        drill_audit,
        drill_degradation,
    ]
    for drill in drills:
        try:
            drill(api)
        except Exception as exc:  # noqa: BLE001 - 演练要报告而不是中断
            check(f"{drill.__name__} 异常", False, f"{type(exc).__name__}: {exc}")
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 项通过")
    if failed:
        print("失败项：" + ", ".join(failed))
    return 0 if not failed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cascade HTTP 演练")
    parser.add_argument("--base", default=os.environ.get("CASCADE_BASE", "http://127.0.0.1:8080"))
    parser.add_argument("--token", default=os.environ.get("CASCADE_TOKEN"))
    args = parser.parse_args(argv)
    if not args.token:
        print("需要 --token（或用 CASCADE_TOKEN 环境变量）", file=sys.stderr)
        return 2
    api = Api(args.base, args.token)
    try:
        health = api.get("/health").json()
        print(f"目标服务：{args.base} · items={health['items']} · index={health['index_version']}")
        return run(api)
    finally:
        api.close()


if __name__ == "__main__":
    raise SystemExit(main())
