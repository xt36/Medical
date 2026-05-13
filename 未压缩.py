import requests
import base64
from pathlib import Path

# ========= 配置 =========
BASE_URL = "http://localhost:8317/v1"
API_KEY = "your-api-key-1"
# MODEL = "gpt-5.4-mini"
MODEL = "gpt-5.5"

# ========= 图片目录 =========
frames_dir = Path("images") / "211-1"
# frames_dir = Path("images") / "21"

# 读取连续帧
image_paths = sorted(frames_dir.glob("*.jpg"))

# 取前4帧
image_paths = image_paths[:4]

# ========= 图片转 base64 =========
def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# ========= 构造 content =========
content = []

# 先加入文本 prompt
content.append({
    "type": "text",
    "text": """
你正在识别 CPR 训练系统中的动作。

下面是一段连续视频帧，请根据人的动作，从以下四个类别中选择最符合的一类：

1. 双手轻轻拍假人肩膀
2. 给假人脱衣服
3. 单手食指和中指并拢检查颈动脉
4. 清理口腔异物，疏通呼吸道
5. 给假人穿衣服
6. 都不是

要求：
- 只能输出一个类别名称
- 不要解释
- 不要描述画面
"""
})

# 再加入多张图片
for img_path in image_paths:
    base64_image = encode_image(img_path)

    content.append({
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{base64_image}"
        }
    })

# ========= 请求 =========
url = f"{BASE_URL}/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

data = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": content
        }
    ],
    "temperature": 0
}

response = requests.post(url, headers=headers, json=data)

print("状态码:", response.status_code)

result = response.json()

print(result)

# 输出模型回复
try:
    print("\n识别结果：")
    print(result["choices"][0]["message"]["content"])
except:
    print("模型返回异常")