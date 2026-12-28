# LLM Gateway

面向多厂商大模型的最小可用网关：统一 OpenAI 兼容接口，内置协议适配、模型路由与备用链、Agent 循环、结构化输出校验纠错、超时降级回放与 Token 用量统计。

## 功能特性

- **多厂商适配**：OpenAI / Azure OpenAI / Anthropic / Gemini / Ollama，以及 DeepSeek、通义千问、智谱、Kimi、火山方舟等 OpenAI 兼容厂商
- **统一接口**：`POST /v1/chat/completions`，请求与响应格式对齐 OpenAI；默认 SSE 流式
- **模型路由**：对外模型名 → 厂商 + 上游模型 ID，支持主模型 + 备用链故障切换
- **Agent 循环**：多轮工具调用，`max_steps` 限制轮数
- **结构化输出**：统一的 `AGENT_OUTPUT_SCHEMA`，自动转成各厂商原生约束；校验失败回填错误让模型修复
- **失败处理**：超时/限流指数退避重试，权限不足立即返回 403，知识库不可用可停止/切换/转人工
- **降级回放**：模型不可用时回退到同一问题近期成功生成的只读答案（校验任务键、协议版本、有效期）
- **用量统计**：按模型累计 Token 消耗，`GET /v1/usage` 查询

## 项目结构

```
gateway/
├── app/
│   ├── main.py                  # FastAPI 入口：应用工厂、lifespan、异常处理
│   ├── config.py                # 配置模型与加载（读 gateway.yaml，支持 ${ENV}）
│   ├── schemas.py               # 对外请求模型，转换为内部 ChatRequest
│   ├── api/
│   │   └── routes.py            # HTTP 路由：chat completions / usage / health
│   ├── adapters/
│   │   ├── __init__.py          # 适配器注册表与 create_adapter 工厂
│   │   ├── base.py              # BaseAdapter、统一数据结构、SSE 解析、错误映射
│   │   ├── openai.py            # OpenAI 协议实现（兼容厂商的公共基类）
│   │   ├── openai_compatible.py # DeepSeek/Qwen/Zhipu/Moonshot/Ark/Azure
│   │   ├── anthropic.py         # Claude Messages 协议
│   │   ├── gemini.py            # Google Gemini generateContent 协议
│   │   └── ollama.py            # 本地 Ollama 原生 /api/chat 协议
│   └── service/
│       ├── gateway.py           # 网关编排：路由切换、SSE 帧编码、用量汇总
│       ├── agent.py             # Agent 主循环：工具调用、校验修复、重试、降级、兜底
│       ├── router.py            # 模型路由：主模型 + 备用链候选
│       ├── structured.py        # 统一输出结构定义与校验函数
│       ├── fallback.py          # 降级答案缓存（任务键/协议版本/有效期）
│       ├── usage.py             # 按模型累计 Token 用量
│       ├── prompts.py           # 内置提示词（代码审核员）
│       └── upstream.py          # 预留（空文件，已被 adapters 取代）
├── tests/
│   └── test_gateway.py          # 健康检查、路由、备用切换、404 集成测试
├── Dockerfile                   # 镜像构建与健康检查
├── docker-compose.yml           # 一键启动，注入厂商密钥
├── gateway.example.yaml         # 配置示例（厂商、模型映射、备用链）
├── pyproject.toml               # 依赖声明
└── README.md
```

## 文件说明

### 应用层

| 文件 | 说明 |
| --- | --- |
| `app/main.py` | `create_app()` 创建 FastAPI 应用；`lifespan` 启动时加载配置、关闭时释放适配器连接；把 `AdapterError` 统一映射成 OpenAI 风格错误体（含 `requires_authorization`） |
| `app/config.py` | `ProviderConfig` / `ModelConfig` / `Settings` 三个 Pydantic 模型；`load_settings()` 优先读 `gateway.yaml`，缺失时回退 `gateway.example.yaml`；`expand_env()` 把 `${ENV_VAR}` 替换为环境变量 |
| `app/schemas.py` | `Message`、`ChatCompletionRequest`（字段与 OpenAI 对齐，`stream` 默认 `True`，新增 `response_schema`）；`to_chat_request()` 转成适配器使用的 `ChatRequest` |

### 接入层

| 文件 | 说明 |
| --- | --- |
| `app/api/routes.py` | `POST /v1/chat/completions`（默认 SSE，`stream=false` 返回 JSON）、`GET /v1/usage`、`GET /health`；流式响应设置 `X-Accel-Buffering: no` 防止中间层缓冲 |
| `app/service/gateway.py` | `Gateway` 负责按模型解析候选、按需创建并复用适配器、把统一增量编码成 OpenAI 兼容 SSE 帧、汇总用量；`sse_stream()` 末尾补 `data: [DONE]`，流内错误以错误帧下发 |

### 适配器层

| 文件 | 说明 |
| --- | --- |
| `adapters/base.py` | `Usage` / `ChatRequest` / `ChatResponse` / `StreamChunk`（均为冻结的 Pydantic 模型）；`BaseAdapter` 统一实现 HTTP 收发、超时与错误映射、SSE 解析框架；`AdapterError` 携带 `code`/`retryable`/`retry_after`/`auth_required` |
| `adapters/openai.py` | Chat Completions 协议：Bearer 鉴权；流式自动加 `stream_options.include_usage`；解析 `reasoning_content` 思维链、工具调用增量、usage-only 末块 |
| `adapters/openai_compatible.py` | 通过覆盖默认地址复用 OpenAI 实现；`json_schema_supported` / `stream_usage_supported` 标记厂商能力差异；Azure 版改 URL 结构与 `api-key` 头 |
| `adapters/anthropic.py` | system 顶层字段、`tool_use`/`tool_result` 内容块、命名 SSE 事件；结构化输出用强制工具实现，流式攒齐参数后一次性输出 JSON |
| `adapters/gemini.py` | 模型名在 URL 路径、`x-goog-api-key` 鉴权、`contents/parts` 结构；`to_gemini_schema()` 把 JSON Schema 转成大写的 `responseSchema` |
| `adapters/ollama.py` | 原生 `/api/chat`，NDJSON 流解析，`options.num_predict` 控制长度，工具调用补齐 id |
| `adapters/__init__.py` | `_ADAPTERS` 注册表 + 别名（`dashscope→qwen`、`google→gemini`、`claude→anthropic` 等）；`create_adapter()`、`register_adapter()`、`available_adapters()` |

### 业务层

| 文件 | 说明 |
| --- | --- |
| `app/service/agent.py` | `AgentLoop`：多步工具循环；`output_validator` 校验失败回填修复指令（`max_repairs`）；`_call` 指数退避重试并尊重 `Retry-After`；模型不可用时先降级回放再兜底；知识库不可用按 `kb_fallback` 停止/切换/转人工；累计 Token 写入 `meter` |
| `app/service/router.py` | `Router.candidates()` 返回主模型与备用链（去重、跳过未登记）；`provider_of()` 取首选厂商 |
| `app/service/structured.py` | `AGENT_OUTPUT_SCHEMA`（action/query/answer 三字段）、对应校验模型 `AgentOutput`、`validate_agent_output()` 检查 JSON 合法性与字段组合冲突 |
| `app/service/fallback.py` | `CachedAnswer`（只读）、`task_key()` 计算问题指纹、`AnswerCache.decide()` 依次校验任务键、协议版本、有效期，不可用返回 `decision=None`；`PROTOCOL_VERSION` 控制整体失效 |
| `app/service/usage.py` | `ModelUsage` 与 `UsageMeter`：按模型累计 prompt/completion tokens 与请求次数，进程级共享 `usage_meter` |
| `app/service/prompts.py` | `CODE_REVIEW_PROMPT`：代码审核员提示词（只审核不改码、命名/注释优先、上下文 90% 时输已审/未审清单后结束） |
| `app/service/upstream.py` | 预留空文件，职责已由 `adapters/` 承担，可删除 |

### 工程配置

| 文件 | 说明 |
| --- | --- |
| `tests/test_gateway.py` | pytest + TestClient：健康检查、路由候选顺序、流式/非流式切换到备用模型、未登记模型 404 |
| `Dockerfile` | Python 3.12 slim 镜像，依赖分层缓存，`HEALTHCHECK` 探测 `/health`，uvicorn 启动 |
| `docker-compose.yml` | 暴露 8000 端口，注入各厂商 API Key，`host.docker.internal` 便于访问宿主机 Ollama |
| `gateway.example.yaml` | `providers`（厂商与适配器映射）、`models`（对外名 → 上游 ID）、`fallbacks`（备用链）、`timeout`、`max_steps` |
| `pyproject.toml` | 依赖：fastapi、uvicorn、httpx、pydantic、pyyaml；要求 Python ≥ 3.11 |

## 请求链路

```
POST /v1/chat/completions
        │
        ▼
routes.chat_completions ──► Gateway.sse_stream / complete
                                │
                                ├─ Router.candidates(model)   主模型 + 备用链
                                │
                                ├─ AgentLoop.run / stream
                                │     ├─ adapter.complete / stream   协议转换
                                │     ├─ 校验失败 → 回填错误修复
                                │     ├─ 超时/限流 → 退避重试
                                │     ├─ 模型不可用 → 降级回放 → 兜底文案
                                │     └─ 工具异常（知识库）→ 停止/切换/转人工
                                │
                                └─ 编码为 SSE 帧 → data: {...} → data: [DONE]
```

## 配置说明

`gateway.example.yaml` 复制为 `gateway.yaml` 后修改，密钥用环境变量注入：

```yaml
providers:
  deepseek:
    adapter: deepseek          # 对应 app/adapters 中注册的适配器名
    api_key: ${DEEPSEEK_API_KEY}

models:
  - name: deepseek-chat        # 对外模型名
    provider: deepseek
    model: deepseek-chat       # 上游真实模型 ID

fallbacks:
  deepseek-chat: [qwen-plus]   # 主模型不可用时按序切换

timeout: 60                    # 单次调用超时（秒）
max_steps: 6                   # Agent 工具循环最大轮数
```

## 运行

```bash
cd chenhaowen/part1/gateway
pip install fastapi "uvicorn[standard]" httpx pydantic pyyaml
export DEEPSEEK_API_KEY=sk-xxx

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

容器方式：

```bash
docker compose up --build
```

调用示例：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-chat","messages":[{"role":"user","content":"你好"}]}'
```

## 测试

```bash
cd chenhaowen/part1/gateway
pip install pytest
PYTHONPATH=. pytest tests -q
```

## 已知限制

- `usage_meter` 与 `answer_cache` 都是进程内存，多 worker 各算各的、重启清零；生产需替换为 Redis/Postgres
- `gateway.yaml` 的 `server.api_keys` 尚未启用，网关本身不校验调用方身份
- `prompts.py` 的审核员提示词、`structured.py` 的校验只在请求带 `response_schema` 且等于 `AGENT_OUTPUT_SCHEMA` 时生效，未接入 `AgentLoop` 默认流程
- `deepseek`/`qwen`/`zhipu`/`moonshot`/`ark` 仅支持 JSON 模式，不校验字段结构，依赖网关侧 `validate_agent_output()` 兜底
