import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

def test_langchain():
    """测试 LangChain 模型调用"""
    llm = ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        temperature=0.7,
    )

    response = llm.invoke("请用中文介绍一下自己")
    print(response.content)
    return response

if __name__ == "__main__":
    test_langchain()