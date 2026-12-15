# 多模型流式问答

FastAPI 单轮问答页面，支持 OpenAI、通义千问（阿里云百炼）和 DeepSeek；通过 EventSource 实时显示回答及服务商返回的输入、输出、总 Token 消耗。

## 启动

需要 Python 3.14+ 和 [uv](https://docs.astral.sh/uv/)。在启动服务的终端设置至少一个服务商的密钥（变量名见 `.env.example`；该文件仅供参考，不会被自动加载）：

```bash
export OPENAI_API_KEY='...'
export DASHSCOPE_API_KEY='...'
export DEEPSEEK_API_KEY='...'
uv sync
uv run uvicorn main:app --host 127.0.0.1 --port 8000
```

访问 http://127.0.0.1:8000/ 。模型列表在 `chat.py` 中的 `PROVIDERS` 配置：OpenAI `gpt-4o-mini`、`gpt-4.1-mini`；通义千问 `qwen-plus`、`qwen-turbo`；DeepSeek `deepseek-chat`、`deepseek-reasoner`。所选模型须已在对应账号开通；可修改配置以适配账号权限。通义千问使用阿里云百炼中国内地兼容接口地址。

浏览器先 `POST /api/questions` 获取一次性 ID，再通过 `GET /api/questions/{id}/stream` 接收 `delta`、`usage`、`done` / `error` SSE 事件。浏览器关闭连接即可停止生成。用量取决于上游是否在流中返回；缺失时显示“暂无数据”，不估算。密钥只在服务端使用。任务仅在当前进程内保存 60 秒且只能消费一次；请使用单进程（不要设置多个 uvicorn worker），多实例部署需要共享任务存储。

运行测试：`uv run python -m pytest -q`。
