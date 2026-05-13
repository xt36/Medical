import requests
import base64
from pathlib import Path
from PIL import Image
from io import BytesIO

# ========= 配置 =========
BASE_URL = "http://localhost:8317/v1"
API_KEY = "your-api-key-1"

MODEL = "gpt-5.4"
# MODEL = "gpt-5.4-mini"

# ========= 图片目录 =========
frames_dir = Path("images") / "211-1"
# frames_dir = Path("images") / "21"

# 读取连续帧
image_paths = sorted(frames_dir.glob("*.jpg"))

# 只取前4帧
image_paths = image_paths[:4]

# ========= 图片压缩 + base64 =========
# def encode_image(image_path, max_size=(512, 512), quality=75):
def encode_image(image_path, max_size=(1280, 720), quality=75):

    # 打开图片
    img = Image.open(image_path).convert("RGB")

    # 等比例缩放
    img.thumbnail(max_size)

    # 保存到内存
    buffer = BytesIO()

    img.save(
        buffer,
        format="JPEG",
        quality=quality,
        optimize=True
    )

    base64_image = base64.b64encode(buffer.getvalue()).decode("utf-8")
    # # 转 base64
    # base64_image = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    return base64_image

# ========= 构造 content =========
content = []

# 文本 prompt
content.append({
    "type": "text",
    "text": """
你正在识别 CPR 训练系统中的动作。

下面是一段连续视频帧，请根据人的动作，从以下六个类别中选择最符合的一类：

1. 双手轻轻拍假人肩膀
2. 给假人脱衣服
3. 单手食指和中指并拢检查颈动脉
4. 清理口腔异物，疏通呼吸道
5. 给假人穿衣服
6. 都不是

要求：
- 只能输出一个类别名称
- 不要编号
- 不要解释
- 不要描述画面
"""
})

# 添加多张图片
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
    "temperature": 0,
    "max_tokens": 20
}

response = requests.post(url, headers=headers, json=data)

print("状态码:", response.status_code)

result = response.json()

# 查看 token 消耗
print("\nToken 使用情况:")
print(result.get("usage"))

# 输出结果
try:
    print("\n识别结果:")
    print(result["choices"][0]["message"]["content"])
except:
    print("模型返回异常")
    print(result)
