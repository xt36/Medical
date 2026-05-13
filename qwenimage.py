import base64
import os
from pathlib import Path
from openai import OpenAI

# ==================== 配置 ====================
# 图片所在目录（假设当前工作目录为项目根目录）
# frames_dir = Path("images") / "211-1"
frames_dir = Path("images") / "21"

# 支持的图片格式
image_extensions = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ==================== 初始化客户端 ====================
client = OpenAI(
    api_key="sk-88c2e1cc7aa8491e9457a979d68df115",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",  # 国内服务端点
)

# ==================== 读取并编码图片 ====================
def load_images_as_base64(directory: Path):
    """按文件名排序读取目录内所有图片，返回 base64 列表"""
    image_paths = sorted([
        p for p in directory.iterdir()
        if p.suffix.lower() in image_extensions
    ])
    if not image_paths:
        raise FileNotFoundError(f"目录 {directory} 中未找到图片文件")

    base64_images = []
    for img_path in image_paths:
        with open(img_path, "rb") as f:
            img_data = base64.b64encode(f.read()).decode("utf-8")
        # 根据后缀确定 MIME 类型
        suffix = img_path.suffix.lower()
        mime_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
        }.get(suffix, "image/jpeg")
        base64_images.append(f"data:{mime_type};base64,{img_data}")
        print(f"已加载：{img_path.name}")
    return base64_images

# 加载图片
images_b64 = load_images_as_base64(frames_dir)
print(f"共加载 {len(images_b64)} 张图片\n")

# ==================== 构造消息 ====================
messages = [
    {
        "role": "system",
        "content": "你是一位专业的视频动作分析专家，请你仔细观察输入的连续帧图像，描述其中发生的动作过程。",
    },
    {
        "role": "user",
        "content": [
            {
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
                        """,
            },
        ]
        + [{"type": "image_url", "image_url": {"url": img}} for img in images_b64],
    },
]

# ==================== 调用模型 ====================
response = client.chat.completions.create(
    model="qwen3.5-122b-a10b",
    # model="qwen3.5-plus",
    messages=messages,
    temperature=0,
    # max_tokens=1024,
)

# ==================== 输出结果 ====================
print("模型分析结果：")
print(response.choices[0].message.content)