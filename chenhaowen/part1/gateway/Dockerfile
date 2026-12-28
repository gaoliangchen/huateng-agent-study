FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

WORKDIR /app

# 依赖单独安装，充分利用镜像层缓存
COPY pyproject.toml ./
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" httpx pydantic pyyaml

COPY app ./app
# 没有挂载 gateway.yaml 时用示例配置启动
COPY gateway.example.yaml ./

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
