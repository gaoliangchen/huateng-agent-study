import streamlit as st
import requests
import json

st.set_page_config(
    page_title="AI 聊天助手",
    page_icon="🤖",
    layout="wide"
)

API_BASE_URL = "http://localhost:8001"

st.title("🤖 AI 聊天助手")

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_model" not in st.session_state:
    st.session_state.selected_model = "qwen3-vl:8b"

if "session_tokens" not in st.session_state:
    st.session_state.session_tokens = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}

with st.sidebar:
    st.header("⚙️ 设置")
    
    try:
        response = requests.get(f"{API_BASE_URL}/models", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            if models:
                st.session_state.selected_model = st.selectbox(
                    "选择模型",
                    models,
                    index=models.index(st.session_state.selected_model) if st.session_state.selected_model in models else 0
                )
            else:
                st.warning("未找到可用模型")
        else:
            st.error("无法获取模型列表")
    except Exception as e:
        st.error(f"连接错误: {str(e)}")
    
    st.divider()
    
    if st.button("🗑️ 清空对话"):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.session_state.session_tokens = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
        st.rerun()

    if st.button("🔄 新会话"):
        st.session_state.session_id = None
        st.session_state.messages = []
        st.session_state.session_tokens = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
        st.rerun()
    
    st.divider()
    
    st.subheader("📊 系统状态")
    try:
        health_response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if health_response.status_code == 200:
            health_data = health_response.json()
            st.success(f"API 状态: {health_data.get('status', 'unknown')}")
            st.success(f"Ollama: {health_data.get('ollama', 'unknown')}")
        else:
            st.error("API 服务异常")
    except Exception as e:
        st.error(f"无法连接到 API: {str(e)}")

    st.divider()
    st.subheader("💰 Token 消耗")
    # 当前会话累计
    cur = st.session_state.session_tokens
    st.info(
        f"**当前会话**  \n"
        f"输入: {cur['prompt']}  |  生成: {cur['completion']}  \n"
        f"合计: {cur['total']} tokens  |  调用: {cur['calls']} 次"
    )
    # 后端全局统计
    try:
        stats_resp = requests.get(f"{API_BASE_URL}/stats", timeout=5)
        if stats_resp.status_code == 200:
            stats = stats_resp.json()
            st.caption(
                f"全局: {stats['total_tokens']} tokens "
                f"(prompt {stats['total_prompt_tokens']} + "
                f"completion {stats['total_completion_tokens']}), "
                f"{stats['session_count']} 个会话, "
                f"{stats['total_calls']} 次调用"
            )
    except Exception:
        pass

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("请输入您的消息..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("思考中...")

        try:
            chat_request = {
                "message": prompt,
                "session_id": st.session_state.session_id,
                "model": st.session_state.selected_model
            }

            full_response = ""
            with requests.post(
                f"{API_BASE_URL}/chat/stream",
                json=chat_request,
                stream=True,
                timeout=600
            ) as response:
                if response.status_code != 200:
                    message_placeholder.markdown(
                        f"错误: {response.status_code} - {response.text}"
                    )
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"错误: {response.status_code}"
                    })
                else:
                    buffer = ""
                    for raw_line in response.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        # SSE 格式: "data: {json}"
                        if raw_line.startswith("data:"):
                            buffer = raw_line[len("data:"):].strip()
                        try:
                            event = json.loads(buffer)
                        except json.JSONDecodeError:
                            continue

                        if "error" in event:
                            full_response += f"\n⚠️ {event['error']}"
                            break

                        if event.get("session_id"):
                            st.session_state.session_id = event["session_id"]

                        if event.get("content"):
                            full_response += event["content"]
                            message_placeholder.markdown(full_response + "▌")

                        if event.get("done"):
                            # 累加本次 token 消耗
                            usage = event.get("usage") or {}
                            p = usage.get("prompt", 0)
                            c = usage.get("completion", 0)
                            tok = st.session_state.session_tokens
                            tok["prompt"] += p
                            tok["completion"] += c
                            tok["total"] += p + c
                            tok["calls"] += 1
                            break

                    message_placeholder.markdown(full_response or "(空响应)")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response
                    })

        except requests.exceptions.Timeout:
            error_message = "请求超时，请稍后重试"
            message_placeholder.markdown(error_message)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })
        except Exception as e:
            error_message = f"发生错误: {str(e)}"
            message_placeholder.markdown(error_message)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })