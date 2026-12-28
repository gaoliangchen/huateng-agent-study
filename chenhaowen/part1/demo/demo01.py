import requests
import json

class OllamaChat:
    def __init__(self, model="qwen3-vl:8b"):
        self.model = model
        self.context = None
        self.url = "http://localhost:11434/api/generate"
    
    def send_message(self, prompt):
        data = {
            "model": self.model,
            "prompt": prompt,
            "context": self.context,
            "stream": True
        }
        
        response = requests.post(self.url, json=data, stream=True)
        full_response = ""
        
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    part = json.loads(line)
                    if "response" in part:
                        print(part["response"], end="")
                        full_response += part["response"]
                    if part.get("done", False):
                        self.context = part.get("context")
                        break
            print()  # 换行
        else:
            print(f"请求失败: {response.status_code}")
        
        return full_response

# 使用示例
if __name__ == "__main__":
    chat = OllamaChat(model="qwen3-vl:8b")
    
    while True:
        user_input = input("你: ")

        if user_input.lower() in ["exit", "quit", "退出"]:
            break
        chat.send_message(user_input)

        