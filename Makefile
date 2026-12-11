PY ?= python
PORT ?= 8080
BASE ?= http://127.0.0.1:$(PORT)
TOKEN ?= $(shell cat data/cascade.db.token 2>/dev/null)

.PHONY: help install test lint seed run verify scenarios bench docker-build docker-up docker-down

help:
	@echo "install      安装（可编辑 + dev 依赖）"
	@echo "test         跑全部单元/集成测试"
	@echo "lint         pyflakes 静态检查"
	@echo "seed         造演示数据（真实链路流量 + 训练模型 + 演示实验）"
	@echo "run          启动服务（默认 :$(PORT)）"
	@echo "verify       六项自检（审计链/模型/统计/幂等/实验/索引）"
	@echo "scenarios    HTTP 端到端演练（需服务已启动，TOKEN=...）"
	@echo "bench        压测（需服务已启动，TOKEN=...）"
	@echo "docker-build / docker-up / docker-down"

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m pyflakes src scripts tests

seed:
	$(PY) -m cascade.cli seed --items 600 --users 200 --rounds 6

run:
	$(PY) -m cascade.cli serve --port $(PORT)

verify:
	$(PY) -m cascade.cli verify

scenarios:
	$(PY) scripts/scenarios.py --base $(BASE) --token "$(TOKEN)"

bench:
	$(PY) scripts/bench.py --base $(BASE) --token "$(TOKEN)" --per-thread 40

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down
