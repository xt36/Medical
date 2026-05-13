import requests

# === 配置 ===
BASE_URL = "http://localhost:8317/v1"   # 改成你的 CLProxyAPI 地址
API_KEY = "your-api-key-1"                      # 填你的 key
MODEL = "gpt-5.5"
# MODEL = "gpt-5.4-mini"

# === 请求 ===
url = f"{BASE_URL}/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

data = {
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "你是一个有用的AI助手"},
        {"role": "user", "content": "你哪一个版本的模型？"}
    ],
    "temperature": 1.0
}

response = requests.post(url, headers=headers, json=data)

print(response.status_code)
print(response.json())

