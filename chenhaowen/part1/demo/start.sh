#!/bin/bash

echo "🚀 启动 AI 聊天助手..."

echo "📦 检查依赖..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 未安装"
    exit 1
fi

if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama 未安装"
    exit 1
fi

echo "🔧 安装 Python 依赖..."
pip3 install -r requirements.txt

echo "🤖 检查 Ollama 服务..."
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "⚠️  Ollama 服务未运行，正在启动..."
    ollama serve &
    sleep 5
fi

echo "🌐 启动后端 API 服务..."
python3 api_server.py &
API_PID=$!
echo "✅ 后端服务已启动 (PID: $API_PID)"

echo "⏳ 等待后端服务启动..."
sleep 3

echo "🎨 启动前端界面..."
streamlit run chat_ui.py --server.port 8501 --server.address 0.0.0.0

echo "🛑 停止服务..."
kill $API_PID 2>/dev/null
echo "✅ 服务已停止"