import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载环境变量
load_dotenv()


# 初始化客户端
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

# 调用测试
def test_deepseek():
    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        messages=[
            {"role": "system", "content": "你是一个贴身秘书，我是你的老板"},
            {"role": "user", "content": "请问，我帅吗还有我明天的行程安排是什么"}
        ],
        temperature=0.7
    )
    
    reply = response.choices[0].message.content
    print(f"回复：{reply}")
    print(f"Token使用：{response.usage.total_tokens}")

if __name__ == "__main__":
    test_deepseek()