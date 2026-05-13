import os
from openai import OpenAI

# 初始化客户端
client = OpenAI(
    # 如果已设置环境变量，此行可省略，SDK 会自动读取
    api_key="sk-88c2e1cc7aa8491e9457a979d68df115",
    # 阿里云百炼 OpenAI 兼容服务端点（国内地域）
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 发起纯文本对话请求
response = client.chat.completions.create(
    model="qwen3.5-122b-a10b",
    messages=[
        {"role": "system", "content": "你是一个乐于助人的AI助手。"},
        {"role": "user", "content": "请用一句话介绍你自己。"},
    ],
    # 可选参数
    # temperature=0.7,        # 控制随机性（0~2），越低越确定
    # max_tokens=1024,        # 最大输出长度
    # top_p=0.9,              # 核采样参数
)

# 输出结果
print(response.choices[0].message.content)