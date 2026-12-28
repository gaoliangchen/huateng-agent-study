import requests
import json

API_BASE_URL = "http://localhost:8000"

def test_health():
    print("🔍 测试健康检查...")
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        print(f"✅ 健康检查: {response.json()}")
        return True
    except Exception as e:
        print(f"❌ 健康检查失败: {e}")
        return False

def test_models():
    print("\n🔍 测试获取模型列表...")
    try:
        response = requests.get(f"{API_BASE_URL}/models", timeout=10)
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ 可用模型: {models}")
            return models
        else:
            print(f"❌ 获取模型失败: {response.status_code}")
            return []
    except Exception as e:
        print(f"❌ 获取模型失败: {e}")
        return []

def test_chat():
    print("\n🔍 测试聊天功能...")
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json={"message": "你好，请用一句话介绍自己", "model": "qwen3-vl:8b"},
            timeout=60
        )
        if response.status_code == 200:
            result = response.json()
            print(f"✅ AI 回复: {result.get('response', '')}")
            print(f"📝 会话 ID: {result.get('session_id', '')}")
            return result.get('session_id')
        else:
            print(f"❌ 聊天失败: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"❌ 聊天失败: {e}")
        return None

def test_session(session_id):
    print(f"\n🔍 测试获取会话历史 (ID: {session_id})...")
    try:
        response = requests.get(f"{API_BASE_URL}/sessions/{session_id}", timeout=5)
        if response.status_code == 200:
            session = response.json()
            print(f"✅ 会话创建时间: {session.get('created_at', '')}")
            print(f"📊 消息数量: {len(session.get('messages', []))}")
            return True
        else:
            print(f"❌ 获取会话失败: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ 获取会话失败: {e}")
        return False

def test_list_sessions():
    print("\n🔍 测试列出所有会话...")
    try:
        response = requests.get(f"{API_BASE_URL}/sessions", timeout=5)
        if response.status_code == 200:
            sessions = response.json().get("sessions", [])
            print(f"✅ 会话列表: {len(sessions)} 个会话")
            for session in sessions:
                print(f"   - {session['session_id']}: {session['message_count']} 条消息")
            return True
        else:
            print(f"❌ 列出会话失败: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ 列出会话失败: {e}")
        return False

def main():
    print("=" * 50)
    print("🚀 AI 聊天助手 API 测试")
    print("=" * 50)
    
    if not test_health():
        print("\n❌ API 服务未运行，请先启动后端服务")
        print("运行: python3 api_server.py")
        return
    
    models = test_models()
    if not models:
        print("\n⚠️  未找到可用模型，请确保 Ollama 已安装并下载模型")
        print("运行: ollama pull qwen3-vl:8b")
        return
    
    session_id = test_chat()
    if session_id:
        test_session(session_id)
        test_list_sessions()
    
    print("\n" + "=" * 50)
    print("✅ 测试完成")
    print("=" * 50)

if __name__ == "__main__":
    main()