# LLM Gateway 零基础学习指南

> 这是一份**从概念到代码**的入门文档，面向没接触过大模型 API、也刚学 Python 的读者。
> 项目本身的安装与配置速查见 [`../README.md`](../README.md)，本文只讲"为什么这么写、代码在干什么"。

---

## 一、先建立 6 个概念

### 1. 大模型（LLM）与 API

大模型跑在厂商的服务器上，你通过 **HTTP 接口**把问题发过去，它把回答返回来。双方约定好的数据格式叫 **API 协议**。常见三家：

| 厂商 | 协议特点 |
| --- | --- |
| OpenAI | `POST /v1/chat/completions`，`messages` 数组，最通用 |
| Anthropic | `POST /v1/messages`，system 单独一个字段，内容块结构 |
| Google Gemini | `POST /v1beta/models/{model}:generateContent`，模型名写在 URL 里 |

本项目把 OpenAI 的格式当作"普通话"：**对外全部说 OpenAI 话，对内翻译成各家方言**。

### 2. Token

模型不是按"字"计费，而是按 **Token**（词的碎片）。中文大致 1 个字 ≈ 1 个 Token，英文 1 个单词 ≈ 1.3 个 Token。请求里叫 `prompt_tokens`，回答里叫 `completion_tokens`。

### 3. 流式（SSE）

一次性返回要等模型全部写完，体验差。**SSE（Server-Sent Events）** 让服务器一小块一小块地推：

```text
data: {"choices":[{"delta":{"content":"你"}}]}
data: {"choices":[{"delta":{"content":"好"}}]}
data: {"choices":[{"delta":{},"finish_reason":"stop"}]}
data: [DONE]
```

浏览器/客户端每读到一行 `data:` 就更新一次界面。本项目默认走流式。

### 4. 异步（async / await）

等网络返回时，CPU 不该干等。Python 的 `async def` + `await` 让程序在等待时去处理别的请求：

```python
response = await client.post(url, json=payload)   # 等待期间可以让出控制权
```

看到 `async for` 就理解成"一边收一边处理"的循环。

### 5. 适配器模式（Adapter）

不同厂商参数名、返回结构都不一样。**适配器**就是中间翻译官，对外提供同一套方法：

```python
class BaseAdapter:
    async def complete(self, request) -> ChatResponse: ...   # 非流式
    async def stream(self, request) -> AsyncIterator[StreamChunk]: ...  # 流式
```

上层只认 `complete` / `stream`，不关心背后是哪家厂商。

### 6. 网关（Gateway）

一个服务同时对接多家模型，统一入口、统一鉴权、统一计费、自动切换备用模型——这就是 LLM Gateway。本项目的定位就是这样一个小而全的网关。

---

## 二、项目解决什么问题

不用网关时，你会遇到这些麻烦：

| 麻烦 | 网关里的答案 |
| --- | --- |
| 换厂商要重写调用代码 | 适配器统一协议 |
| 某家模型挂了，业务直接报错 | 模型路由 + 备用链自动切换 |
| 模型乱返回格式，下游解析崩溃 | 结构化输出 + 校验修复 |
| 网络抖动、限流导致偶发失败 | 指数退避重试 |
| 上游权限过期，还在傻等重试 | 立即返回 403 + 提示授权 |
| 模型不可用时用户看到空白 | 降级回放旧答案 / 兜底文案 |
| 不知道花了多少 Token | 按模型累计统计 |

---

## 三、跑起来（最小路径）

零基础建议先用本地模型，不花钱、不联网：

```bash
# 1. 安装并启动 Ollama（https://ollama.com）
ollama pull qwen3:8b
ollama serve

# 2. 启动网关
cd chenhaowen/part1/gateway
pip install fastapi "uvicorn[standard]" httpx pydantic pyyaml
uvicorn app.main:app --port 8000

# 3. 另开一个终端，发一个流式请求
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-local","messages":[{"role":"user","content":"你好"}]}'
```

`-N` 很重要：关闭 curl 的输出缓冲，才能看到逐块到达。

要接云端厂商，把 `gateway.example.yaml` 复制成 `gateway.yaml`，填好 `api_key`（或用 `${DEEPSEEK_API_KEY}` 这类环境变量），再重启服务。

---

## 四、代码地图（推荐阅读顺序）

```text
gateway/
├── app/
│   ├── config.py          ① 配置从哪来
│   ├── adapters/
│   │   ├── base.py        ② 统一抽象与数据结构
│   │   ├── openai.py      ③ 一个完整协议的实现
│   │   ├── openai_compatible.py  ④ 复用与差异
│   │   ├── anthropic.py   ⑤ 换协议要改什么
│   │   ├── gemini.py      ⑥ 同上
│   │   ├── ollama.py      ⑦ 本地模型协议
│   │   └── __init__.py    ⑧ 注册表：名字 → 类
│   ├── service/
│   │   ├── agent.py       ⑨ 循环、重试、修复、降级（最核心）
│   │   ├── gateway.py     ⑩ 编排：路由 + 编码 SSE
│   │   ├── router.py      ⑪ 主模型与备用链
│   │   ├── structured.py  ⑫ 结构化输出与校验
│   │   ├── fallback.py    ⑬ 降级答案缓存
│   │   ├── usage.py       ⑭ Token 统计
│   │   └── prompts.py     ⑮ 提示词示例
│   ├── schemas.py         ⑯ 对外请求格式
│   └── api/routes.py      ⑰ HTTP 入口
│       main.py            ⑱ 应用组装与错误处理
└── tests/test_gateway.py  ⑲ 怎么测
```

每站只回答三个问题：**它负责什么？关键代码是什么？读它需要懂什么？**

---

## 五、逐站精读

### ① `config.py`：配置从哪来

```python
class Settings(BaseModel):
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    fallbacks: dict[str, list[str]] = {}
    timeout: float = 60.0
    max_steps: int = 6
```

- **Pydantic 模型**：声明字段类型，实例化时自动校验/转换（`"60"` → `60.0`）。
- `load_settings()` 先找 `gateway.yaml`，没有就用 `gateway.example.yaml`。
- `expand_env()` 把 `${OPENAI_API_KEY}` 替换成环境变量，避免把密钥写进仓库。

新手要注意：**配置缺失时报错点在这里**，看到 `ValidationError` 先怀疑 yaml 写错了字段名或类型。

### ② `adapters/base.py`：全项目的"普通话"

四个数据结构，全部是冻结（`frozen=True`）的 Pydantic 模型，创建后不可修改：

```python
class ChatRequest(BaseModel):   # 统一请求
    model: str
    messages: tuple[dict, ...]
    stream: bool = False
    tools: tuple[dict, ...] = ()
    response_schema: dict | None = None

class StreamChunk(BaseModel):   # 统一流式增量
    kind: Literal["content", "reasoning", "tool_call", "finish", "usage"]
    data: Any = None
```

`Literal` 表示"只能是这几个值"，写错会在构造时直接报错。

`BaseAdapter` 是抽象基类，子类必须实现 `payload()`（请求体）、`parse_response()`（非流式解析），并继承通用的 HTTP 收发、SSE 解析、错误映射。错误统一成：

```python
AdapterError(status_code=429, code="upstream_rate_limited",
             retryable=True, retry_after="3", auth_required=False)
```

- `retryable`：能不能重试（超时、限流、5xx 为 True）
- `retry_after`：上游让你等几秒
- `auth_required`：权限问题，重试没用，要重新授权

### ③ `adapters/openai.py`：解剖一个协议

```python
def payload(self, request):
    body = {"model": request.model, "messages": [...], "stream": request.stream}
    if request.stream:
        body["stream_options"] = {"include_usage": True}   # 流式也要用量
    if request.response_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {...}}
    return body

def parse_response(self, data, request):
    choice = data["choices"][0]
    return ChatResponse(content=choice["message"].get("content"),
                        tool_calls=tuple(choice["message"].get("tool_calls") or ()),
                        finish_reason=choice.get("finish_reason", "stop"),
                        usage=parse_usage(data.get("usage"), "prompt_tokens", "completion_tokens"))
```

读这段能学到：**请求怎么组装、响应怎么拆**。流式部分用 `yield StreamChunk(kind=..., data=...)` 逐块产出。

### ④ `openai_compatible.py`：一处实现，多家复用

DeepSeek、通义、智谱、Kimi、方舟的接口几乎和 OpenAI 一样，差别只有域名和少数字段：

```python
class DeepSeekAdapter(OpenAIAdapter):
    name = "deepseek"
    default_base_url = "https://api.deepseek.com/v1"
    json_schema_supported = False      # 只支持 json_object
    stream_usage_supported = False     # 流式不认 stream_options
```

**能力开关**是重点：不同厂商支持度不同，用布尔标记避免"发过去就 400"。

Azure 版还改了鉴权头（`api-key` 而不是 `Authorization`）和 URL 结构。

### ⑤⑥ `anthropic.py` / `gemini.py`：换协议要改什么

| 差异点 | Anthropic | Gemini |
| --- | --- | --- |
| 地址 | `/v1/messages` | `/models/{model}:generateContent` |
| 鉴权 | `x-api-key` + `anthropic-version` | `x-goog-api-key` |
| system 消息 | 顶层 `system` 字段 | `systemInstruction` |
| 工具调用 | `tool_use` / `tool_result` 内容块 | `functionCall` / `functionResponse` |
| 结构化输出 | 用"强制工具调用"模拟 | `responseSchema`（类型要大写） |
| 流式 | 命名事件 `content_block_delta` | `alt=sse` 的 JSON 流 |

看这两份代码，重点体会：**统一抽象把差异都关在适配器里**，`AgentLoop` 完全不需要知道这些。

### ⑦ `ollama.py`：本地模型的极简协议

`/api/chat` 返回 **NDJSON**（每行一个 JSON，不是 `data:` 前缀），所以流式解析方式不同：逐行 `json.loads` 即可。字段也更简单，`options.num_predict` 相当于 `max_tokens`。

### ⑧ `__init__.py`：注册表

```python
_ADAPTERS = {"openai": OpenAIAdapter, "deepseek": DeepSeekAdapter, ...}
_ALIASES = {"dashscope": "qwen", "claude": "anthropic", "google": "gemini"}

def create_adapter(name, **kwargs) -> BaseAdapter:
    return _ADAPTERS[_ALIASES.get(name, name)](**kwargs)
```

新增厂商 = 写一个类 + 在表里加一行，其他代码零改动。这就是开闭原则的落地。

### ⑨ `agent.py`：全项目最核心的 200 行

它做的事可以概括成一句话：**"让模型想 → 需要工具就执行 → 再让它想"，同时处理各种失败。**

```text
for step in 1..max_steps:
    调模型
    ├─ 有 tool_calls 且配置了 tool_runner → 执行工具 → 把结果塞回消息 → 下一轮
    ├─ 输出为空 → 无响应处理（降级/兜底）
    └─ 有正文 → 校验（可选）→ 通过则返回，不通过则回填错误让模型重写
```

四个必须理解的机制：

1. **兜底文案**：`FALLBACK_MESSAGE = "当前正在思考中，请稍等。。。"`。模型超时/空回复时，用户至少能看到一句有礼貌的话，而不是白屏。
2. **退避重试**：`_backoff()` 算出 `0.5s → 1s → 2s`，有 `Retry-After` 就听上游的。
3. **校验修复**：`output_validator` 返回错误列表，`_repair_message()` 把错误拼成新指令回填，最多 `max_repairs` 次。流式模式下会**先缓存正文、校验通过才下发**，避免把坏 JSON 发给用户。
4. **降级回放**：调用 `cache.decide()` 找同一问题的旧答案，命中就返回 `degraded=True`；没有可用结果才用兜底文案。

另外两个"业务策略"：

- **权限不足** → 不重试、不兜底，直接抛出，由 HTTP 层返回 403
- **知识库不可用** → `kb_fallback` 三选一：`stop` 停止 / `switch` 换备用检索 / `handoff` 转人工

### ⑩ `gateway.py`：编排者

```python
async def stream(self, request):
    targets = self.candidates(request.model)          # 主模型 + 备用链
    for index, (adapter, upstream) in enumerate(targets):
        is_last = index == len(targets) - 1
        emitted = False
        try:
            async for chunk in self.loop(adapter, request, fallback_enabled=is_last).stream(...):
                emitted = True
                yield chunk
            return
        except AdapterError as exc:
            if emitted or is_last or not exc.retryable:
                raise                                  # 已经吐过内容就不能换模型了
```

`fallback_enabled=is_last` 是个巧妙设计：**前面几个候选模型失败时抛错换下一个，只有最后一个才启用兜底**，避免用户看到"正在思考"其实后台还有模型可用。

它还把 `StreamChunk` 编码成 OpenAI 兼容的 SSE 帧，最后补 `data: [DONE]`。

### ⑪ `router.py`：选模型的逻辑

```python
def candidates(self, model):
    primary = self.settings.models.get(model)   # 未登记 → 404
    result = [primary]
    for name in self.settings.fallbacks.get(model, []):
        ...                                     # 去重后追加
    return result
```

### ⑫ `structured.py`：让模型"按格式说话"

```python
AGENT_OUTPUT_SCHEMA = {
  "type": "object",
  "properties": {
    "action": {"type": "string", "enum": ["search_docs", "finish"]},
    "query": {"type": ["string", "null"]},
    "answer": {"type": ["string", "null"]},
  },
  "required": ["action", "query", "answer"],
  "additionalProperties": False,
}
```

`validate_agent_output()` 做两层检查：

1. **结构层**：能不能解析 JSON、字段全不全、类型对不对、有没有多余字段
2. **业务层**：`action=search_docs` 时 `query` 必须有值、`answer` 必须为 null；`action=finish` 反之

这就是"字段缺失 / 类型错误 / 组合冲突"三类错误的判定入口。

### ⑬ `fallback.py`：降级为什么不能乱用

缓存旧答案有风险：可能是过期的、格式变了的、甚至不是同一个问题。所以 `decide()` 严格按顺序检查：

```text
任务键一致？  → 不同：(decision=None, "未命中任务键")
协议版本一致？→ 不同：(decision=None, "协议版本不一致")
还在有效期？  → 过期：(decision=None, "缓存答案已过期")
三项都过   → 返回只读答案
```

`task_key()` 是消息序列的 sha256，保证"同一问题"稳定命中；`CachedAnswer` 是 `frozen=True`，下游改不了缓存内容。

### ⑭ `usage.py`：Token 怎么统计

```python
class UsageMeter:
    def add(self, model, usage):   # 累加 prompt/completion/requests
    def snapshot(self):            # 给 /v1/usage 用的整体快照
```

`AgentLoop` 每次调用后都会 `_record()`，即使客户端中途断开（`finally` 里）也不漏记。

### ⑮ `prompts.py`：提示词也是代码

`CODE_REVIEW_PROMPT` 示范了一个角色提示词怎么写：目标 → 审核顺序 → 输出格式 → 终止条件 → 禁止事项。其中"上下文 90% 时列出已审/未审类名然后结束"是典型的**让模型自我约束**写法。

诚实提醒：模型无法精确测量上下文百分比，真要硬截断得靠代码按 token 计数。

### ⑯⑰⑱ 对外入口三件套

```python
# schemas.py：客户端传进来的格式
class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = True
    response_schema: dict | None = None

# routes.py：三个接口
POST /v1/chat/completions   # 流式或 JSON
GET  /v1/usage              # 累计用量
GET  /health                # 存活探针

# main.py：把 AdapterError 翻译成 OpenAI 风格错误体
{"error": {"message": "...", "type": "...", "code": "...", "requires_authorization": false}}
```

`StreamingResponse(..., media_type="text/event-stream")` + `X-Accel-Buffering: no` 是流式的两个必备设置，后者防止 Nginx 之类把内容攒起来一次性发。

### ⑲ `tests/test_gateway.py`：怎么验证

用 `FakeAdapter` 假装上游，不花一分钱就能测：健康检查、路由顺序、主模型挂了切备用、不存在的模型返回 404。

```python
class FakeAdapter(BaseAdapter):
    async def complete(self, request):
        if self.fail:
            raise AdapterError(503, "upstream_unavailable", "不可用", retryable=True)
        return ChatResponse(content="回答")
```

---

## 六、一次请求的完整生命周期

以 `{"model":"deepseek-chat","stream":true}` 为例：

```text
1. routes.chat_completions        校验请求体 → ChatRequest
2. Gateway.candidates             deepseek-chat → [deepseek-chat, qwen-plus]
3. Gateway.stream                 取第一个候选，创建 AgentLoop
4. AgentLoop.stream               调 adapter.stream()
5. DeepSeekAdapter                payload() 组装请求 → httpx 发出
6. 上游返回 SSE                     base.py 逐行解析 → StreamChunk
7. AgentLoop                       content 直接 yield；finish 暂存；usage 累计
8. Gateway.sse_stream             编码成 OpenAI 帧 → 浏览器逐块渲染
9. 收尾                            finish 帧 → usage 帧 → data: [DONE]
```

失败分支：

```text
超时/限流  → AgentLoop 内部退避重试（默认 1 次）
仍失败     → fallback_enabled=False（不是最后一个模型）→ 抛错 → 换备用模型
最后一个也失败 → 查缓存 → 命中回放旧答案 / 未命中发兜底文案
权限不足   → 立刻抛 403，错误体带 requires_authorization=true
输出不合规 → 回填校验错误让模型重写（最多 2 次）→ 仍失败则 422（或降级）
```

---

## 七、动手练习（由易到难）

1. **加一个模型别名**：在 `gateway.example.yaml` 的 `models` 里把 `qwen3-local` 指向别的 Ollama 模型名，重启后用 curl 验证。
2. **观察流式**：把 `"stream": false` 去掉/加上，对比响应是一整段 JSON 还是一帧帧 SSE。
3. **制造 403**：把某个厂商的 `api_key` 清空再请求，观察返回的 `requires_authorization`。
4. **触发降级**：先成功问一次，然后把 Ollama 关掉再问同一句，观察是否回放了上一次答案（`degraded` 逻辑）。
5. **触发修复**：请求里带上 `response_schema`，并在提示词里要求模型返回普通文本，观察它被要求重写几次。
6. **写一个假适配器**：复制 `ollama.py`，把 `default_base_url` 指向一个不存在的端口，看错误如何被包装成 `AdapterError`。
7. **加一个接口**：在 `routes.py` 加 `GET /v1/models`，返回 `settings.models` 的键列表。

---

## 八、常见问题排查

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 403 `permission_denied` | 密钥没设置或已失效 | 导出环境变量，或复制 `gateway.yaml` 改配置 |
| 404 `model_not_found` | 请求的 `model` 不在 `models` 里 | 检查 yaml 的 `models` 名称 |
| curl 一次性输出全部内容 | 输出缓冲 / 反向代理缓冲 | 加 `-N`；确认 `X-Accel-Buffering: no` |
| `ValidationError` 启动失败 | yaml 字段名/类型写错 | 对照 `gateway.example.yaml` |
| 连不上 Ollama | 本机服务没起或端口不对 | `ollama serve`；容器里用 `host.docker.internal:11434` |
| 端口占用 | 8000 已被使用 | `uvicorn app.main:app --port 8001` |
| 改了代码没生效 | uvicorn 未开热重载 | 加 `--reload`，或重启进程 |

---

## 九、术语小词典

| 术语 | 一句话解释 |
| --- | --- |
| Adapter 适配器 | 把不同厂商接口翻译成统一方法的类 |
| SSE | 服务器持续向客户端推送文本片段的技术 |
| Token | 模型的计费/长度单位 |
| Tool Call 工具调用 | 模型输出"我要调用某函数+参数"，由你的程序执行后把结果还给它 |
| Structured Output | 强制模型按给定 JSON 结构输出 |
| Fallback 降级 | 主方案失败时退到次优方案（这里指回放旧答案） |
| Retry-After | 上游告诉你"过几秒再试" |
| Backoff 退避 | 每次重试间隔逐渐变长，避免打垮上游 |
| Degraded 降级响应 | 返回的是旧答案而非实时生成，需区别于正常结果 |
| Protocol Version | 输出协议的版本号，变更后旧缓存全部失效 |

---

## 十、接下来可以学什么

- 把 `usage_meter` 和 `answer_cache` 换成 Redis，理解多实例部署下的状态共享
- 给网关加调用方鉴权（API Key → 租户 → 配额）
- 研究 `iter_stream()` 的 SSE 解析细节：为什么要按 `\n\n` 切事件、`[DONE]` 何时出现
- 把 `CODE_REVIEW_PROMPT` 接进 `AgentLoop` 的 system 消息，做一个真正的代码审核 Agent

读代码遇到不确定的地方，最快的办法是**加一行 print 或断点跑一次**：网关每个环节都有明确的结构化数据，观察一次真实请求比读十遍文档更有效。
