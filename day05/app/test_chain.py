# day03/test_chain.py
import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise SystemExit("未配置 DEEPSEEK_API_KEY")

base_url = (
    os.getenv("DEEPSEEK_BASE_URL")
    or os.getenv("BASE_URL")
    or "https://api.deepseek.com/v1"
)
model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 1. 模型
llm = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model,
    temperature=0.7,
)

# 2. 提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个私人智能秘书助理，名为大肥鱼。"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

# 3. 解析器
parser = StrOutputParser()

# 4. LCEL 链
chain = prompt | llm | parser

# 5. 历史消息
history = [
    HumanMessage(content="你好，我叫小明"),
    AIMessage(content="你好小明！有什么可以帮您的？"),
]

# 6. 调用
reply = chain.invoke({
    "history": history,
    "question": "我叫什么名字？",
})

print(reply)