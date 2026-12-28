# AI 聊天助手 - 基于本地 Ollama 模型

## 项目简介
这是一个基于本地 Ollama 模型的 AI 聊天工具，提供 Web 界面和 REST API，支持多用户会话管理和实时对话。

## 技术架构
- **后端**: FastAPI (Python)
- **前端**: Streamlit
- **AI 模型**: Ollama (本地部署)
- **会话管理**: 内存存储 (可扩展为 Redis)

## 项目结构
```
test01/
├── api_server.py      # 后端 API 服务
├── chat_ui.py         # 前端聊天界面
├── demo01.py          # 命令行聊天示例
├── requirements.txt    # Python 依赖
├── start.sh          # 启动脚本
└── README.md        # 项目文档
```

## 功能特性
- ✅ 支持多用户会话管理
- ✅ 实时对话流式响应
- ✅ 模型选择和切换
- ✅ 会话历史记录
- ✅ REST API 接口
- ✅ Web 聊天界面
- ✅ 健康检查和监控

## 安装步骤

### 1. 安装 Ollama
```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Windows
# 从 https://ollama.ai/download 下载安装
```

### 2. 下载模型
```bash
# 下载千问模型
ollama pull qwen3-vl:8b

# 或其他模型
ollama pull llama2
```

### 3. 安装 Python 依赖
```bash
# 使用 Python 3.9+
pip3 install fastapi uvicorn requests streamlit pydantic

# 或使用 requirements.txt
pip3 install -r requirements.txt
```

## 使用方法

### 方法一：使用启动脚本
```bash
chmod +x start.sh
./start.sh
```

### 方法二：手动启动

#### 启动 Ollama 服务
```bash
ollama serve
```

#### 启动后端 API
```bash
python3 api_server.py
```
API 将在 http://localhost:8000 运行

#### 启动前端界面
```bash
streamlit run chat_ui.py
```
界面将在 http://localhost:8501 运行

### 方法三：命令行聊天
```bash
python3 demo01.py
```

## API 接口文档

### 健康检查
```bash
GET /health
```

### 获取模型列表
```bash
GET /models
```

### 发送聊天消息
```bash
POST /chat
Content-Type: application/json

{
  "message": "你好",
  "session_id": "optional-session-id",
  "model": "qwen3-vl:8b"
}
```

### 获取会话历史
```bash
GET /sessions/{session_id}
```

### 删除会话
```bash
DELETE /sessions/{session_id}
```

### 列出所有会话
```bash
GET /sessions
```

## 配置说明

### 修改 Ollama API 地址
编辑 `api_server.py` 中的 `OLLAMA_API_URL`:
```python
OLLAMA_API_URL = "http://localhost:11434/api/generate"
```

### 修改 API 端口
编辑 `api_server.py` 最后一行:
```python
uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 修改前端 API 地址
编辑 `chat_ui.py` 中的 `API_BASE_URL`:
```python
API_BASE_URL = "http://localhost:8000"
```

## 使用示例

### cURL 示例
```bash
# 健康检查
curl http://localhost:8000/health

# 获取模型列表
curl http://localhost:8000/models

# 发送消息
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "你好，请介绍一下自己"}'
```

### Python 示例
```python
import requests

response = requests.post(
    "http://localhost:8000/chat",
    json={"message": "你好", "model": "qwen3-vl:8b"}
)
print(response.json()["response"])
```

## 故障排查

### Ollama 连接失败
```bash
# 检查 Ollama 是否运行
curl http://localhost:11434/api/tags

# 重启 Ollama
ollama serve
```

### 端口冲突
```bash
# 检查端口占用
lsof -i :8000
lsof -i :8501

# 修改端口
# 编辑 api_server.py 和 chat_ui.py 中的端口配置
```

### 依赖安装失败
```bash
# 升级 pip
pip3 install --upgrade pip

# 使用国内镜像
pip3 install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 性能优化

### 使用更小的模型
```bash
ollama pull qwen3-vl:4b  # 使用 4B 参数版本
```

### 调整并发设置
编辑 `api_server.py`:
```python
uvicorn.run(app, host="0.0.0.0", port=8000, workers=4)
```

### 启用缓存
在 `api_server.py` 中添加缓存逻辑，减少重复请求。

## 安全建议

1. **生产环境部署**:
   - 使用 HTTPS
   - 添加身份验证
   - 限制 CORS 来源
   - 使用数据库存储会话

2. **API 密钥管理**:
   - 使用环境变量存储敏感信息
   - 定期轮换密钥

3. **输入验证**:
   - 验证用户输入
   - 限制消息长度
   - 过滤恶意内容

## 扩展功能

### 添加新模型
```bash
ollama pull <model-name>
```

### 集成向量数据库
使用 Milvus、Pinecone 或 Chroma 实现知识库检索。

### 添加文件上传
在 `chat_ui.py` 中添加文件上传组件，支持文档分析。

### 多语言支持
使用翻译 API 实现多语言对话。

## 许可证
MIT License

## 贡献
欢迎提交 Issue 和 Pull Request！