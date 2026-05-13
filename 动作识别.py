from pathlib import Path
from ollama import Client

modelName = "qwen3-vl:4b"
framesDir = Path("images") / "215-1"

if not framesDir.exists():
    raise FileNotFoundError(f"文件夹不存在: {framesDir}")

# 读取连续帧，按文件名排序
imagePaths = sorted(framesDir.glob("*.jpg"))

if not imagePaths:
    raise FileNotFoundError(f"文件夹中没有 jpg 图片: {framesDir}")

# 不建议一次送太多帧，先取前 8~16 帧
imagePaths = imagePaths[:1]

client = Client(host="http://127.0.0.1:11434")

prompt = """
你正在识别 CPR 训练系统中的动作。
下面是一段连续视频帧，请根据人的手部动作，从以下四个类别中选择最符合的一类：

1. 拍假人肩膀
2. 给假人脱衣服
3. 食指和中指并拢检查颈动脉
4. 给假人穿衣服

要求：
- 只能输出一个类别名称
- 不要描述画面
- 不要输出解释
- 如果不确定，也必须选择最接近的一类
"""

response = client.chat(
    model=modelName,
    messages=[
        {
            "role": "user",
            "content": prompt,
            "images": [str(p) for p in imagePaths],
        }
    ],
)

print("识别结果：", response.message.content.strip())