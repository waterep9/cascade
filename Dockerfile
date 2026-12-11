# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CASCADE_DATA_DIR=/data

WORKDIR /app

# 先装依赖再拷源码：改业务代码不会击穿依赖层缓存
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# 非 root 运行；/data 作为卷挂载点
RUN useradd --create-home --uid 10001 cascade \
    && mkdir -p /data \
    && chown -R cascade:cascade /data /app
USER cascade

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).status == 200 else 1)"

# create_app 是工厂函数，必须带 --factory
CMD ["uvicorn", "cascade.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
