from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import requests
import json
import uuid
from typing import Optional, Dict, List
from datetime import datetime

app = FastAPI(title="Ollama Chat API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    model: str = "qwen3-vl:8b"

class ChatResponse(BaseModel):
    response: str
    session_id: str
    timestamp: str

sessions: Dict[str, dict] = {}

OLLAMA_API_URL = "http://localhost:11434/api/generate"

@app.get("/")
async def root():
    return {"message": "Ollama Chat API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            return {"status": "healthy", "ollama": "connected"}
        else:
            return {"status": "unhealthy", "ollama": "disconnected"}
    except Exception as e:
        return {"status": "unhealthy", "ollama": "disconnected", "error": str(e)}

@app.get("/models")
async def get_models():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=10)
        if response.status_code == 200:
            data = response.json()
            models = [model["name"] for model in data.get("models", [])]
            return {"models": models}
        else:
            raise HTTPException(status_code=500, detail="Failed to fetch models")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def _ensure_session(session_id: Optional[str]) -> tuple:
    """确保 session 存在，返回 (session_id, session_dict)。"""
    sid = session_id or str(uuid.uuid4())
    if sid not in sessions:
        sessions[sid] = {
            "context": None,
            "created_at": datetime.now().isoformat(),
            "messages": [],
            "token_usage": {
                "prompt": 0,
                "completion": 0,
                "total": 0,
                "calls": 0
            }
        }
    return sid, sessions[sid]


def _accumulate_usage(session: dict, prompt_tokens: int, completion_tokens: int):
    """累加一次调用的 token 消耗到 session 统计中。"""
    usage = session.setdefault("token_usage", {"prompt": 0, "completion": 0, "total": 0, "calls": 0})
    usage["prompt"] += prompt_tokens
    usage["completion"] += completion_tokens
    usage["total"] += prompt_tokens + completion_tokens
    usage["calls"] += 1


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    session_id, session = _ensure_session(request.session_id)

    try:
        data = {
            "model": request.model,
            "prompt": request.message,
            "context": session["context"],
            "stream": False
        }

        response = requests.post(OLLAMA_API_URL, json=data, timeout=180)

        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail="Ollama API error")

        result = response.json()
        ai_response = result.get("response", "")

        prompt_tokens = result.get("prompt_eval_count", 0) or 0
        completion_tokens = result.get("eval_count", 0) or 0
        _accumulate_usage(session, prompt_tokens, completion_tokens)

        session["context"] = result.get("context")
        session["messages"].append(
            {"role": "user", "content": request.message, "timestamp": datetime.now().isoformat()}
        )
        session["messages"].append(
            {"role": "assistant", "content": ai_response, "timestamp": datetime.now().isoformat()}
        )

        return ChatResponse(
            response=ai_response,
            session_id=session_id,
            timestamp=datetime.now().isoformat()
        )

    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Request timeout")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    session_id, session = _ensure_session(request.session_id)

    data = {
        "model": request.model,
        "prompt": request.message,
        "context": session["context"],
        "stream": True
    }

    def event_generator():
        full_response = ""
        last_context = None
        ollama_prompt_tok = 0
        ollama_comp_tok = 0
        ollama_done_chunk = None
        try:
            with requests.post(OLLAMA_API_URL, json=data, stream=True, timeout=600) as resp:
                if resp.status_code != 200:
                    err_data = json.dumps({"error": f"Ollama API error: {resp.status_code}"})
                    yield f"data: {err_data}\n\n"
                    return

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    # 发送文本增量
                    if chunk.get("response"):
                        full_response += chunk["response"]
                        payload = json.dumps({
                            "content": chunk["response"],
                            "session_id": session_id,
                            "done": False
                        }, ensure_ascii=False)
                        yield f"data: {payload}\n\n"

                    if chunk.get("context"):
                        last_context = chunk["context"]

                    # 遍历每个 chunk 查找 token 统计（兼容不同版本 Ollama 字段位置）
                    pc = chunk.get("prompt_eval_count")
                    ec = chunk.get("eval_count")
                    if isinstance(pc, int) and pc > ollama_prompt_tok:
                        ollama_prompt_tok = pc
                    if isinstance(ec, int) and ec > ollama_comp_tok:
                        ollama_comp_tok = ec

                    if chunk.get("done"):
                        ollama_done_chunk = chunk
                        # 结束事件
                        payload = json.dumps({
                            "content": "",
                            "session_id": session_id,
                            "done": True,
                            "total_duration": chunk.get("total_duration"),
                            "usage": {"prompt": ollama_prompt_tok, "completion": ollama_comp_tok}
                        }, ensure_ascii=False)
                        yield f"data: {payload}\n\n"
                        break

        except requests.exceptions.Timeout:
            payload = json.dumps({"error": "Request timeout", "session_id": session_id}, ensure_ascii=False)
            yield f"data: {payload}\n\n"
        except Exception as e:
            payload = json.dumps({"error": str(e), "session_id": session_id}, ensure_ascii=False)
            yield f"data: {payload}\n\n"
        finally:
            # DEBUG: 打印 Ollama done chunk 完整内容到控制台
            print(f"[DEBUG] Ollama done chunk keys: {list(ollama_done_chunk.keys()) if ollama_done_chunk else 'None'}")
            print(f"[DEBUG] ollama_prompt_tok={ollama_prompt_tok}, ollama_comp_tok={ollama_comp_tok}")
            if ollama_done_chunk:
                print(f"[DEBUG] ollama_done_chunk={json.dumps(ollama_done_chunk, ensure_ascii=False)}")

            # 更新 session
            if full_response:
                session["messages"].append(
                    {"role": "user", "content": request.message, "timestamp": datetime.now().isoformat()}
                )
                session["messages"].append(
                    {"role": "assistant", "content": full_response, "timestamp": datetime.now().isoformat()}
                )
            if last_context is not None:
                session["context"] = last_context
            if ollama_prompt_tok > 0 or ollama_comp_tok > 0:
                _accumulate_usage(session, ollama_prompt_tok, ollama_comp_tok)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )

@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session_id": session_id,
        "created_at": sessions[session_id]["created_at"],
        "messages": sessions[session_id]["messages"]
    }

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    del sessions[session_id]
    return {"message": "Session deleted successfully"}

@app.get("/sessions")
async def list_sessions():
    return {
        "sessions": [
            {
                "session_id": session_id,
                "created_at": session["created_at"],
                "message_count": len(session["messages"])
            }
            for session_id, session in sessions.items()
        ]
    }


@app.get("/stats")
async def get_stats():
    """全局 token 消耗统计（所有 session 累加）。"""
    total_prompt = 0
    total_completion = 0
    total_calls = 0
    session_count = len(sessions)
    per_session = []

    for sid, sess in sessions.items():
        u = sess.get("token_usage", {})
        p = u.get("prompt", 0)
        c = u.get("completion", 0)
        total_prompt += p
        total_completion += c
        total_calls += u.get("calls", 0)
        per_session.append({
            "session_id": sid,
            "prompt_tokens": p,
            "completion_tokens": c,
            "total_tokens": p + c,
            "calls": u.get("calls", 0)
        })

    return {
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "total_calls": total_calls,
        "session_count": session_count,
        "sessions": per_session
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)