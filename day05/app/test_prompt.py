import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

# 加载项目根目录的 .env
load_dotenv()

# ---------- 1. 读取配置 ----------
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise SystemExit("未配置 DEEPSEEK_API_KEY，请检查 .env")

# 兼容 Day02 的 BASE_URL 和 Day03 的 DEEPSEEK_BASE_URL
base_url = (
    os.getenv("DEEPSEEK_BASE_URL")
    or os.getenv("BASE_URL")
    or "https://api.deepseek.com/v1"
)
model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ---------- 2. 创建模型 ----------
llm = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model,
    temperature=0.7,
)

# ---------- 3. 模拟历史消息 ----------
# 注意：MessagesPlaceholder 需要的是 LangChain 消息对象，不是 dict
history = [
    HumanMessage(content="你好，我叫小明"),
    AIMessage(content="你好小明！有什么可以帮您的？"),
]

# ---------- 4. 创建提示模板 ----------
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个私人智能秘书助理，名为大肥鱼。请用友好、专业的语气回答。"),
    MessagesPlaceholder("history"),   # 这里插入历史消息列表
    ("human", "{question}"),          # 当前用户问题
])

# ---------- 5. 生成最终发给模型的消息 ----------
messages = prompt.format_messages(
    history=history,
    question="我叫什么名字？",
)

# ---------- 6. 打印消息结构 ----------
print("=" * 60)
print("1. 最终发给模型的消息：")
for i, msg in enumerate(messages):
    print(f"[{i}] role={msg.type}, content={msg.content}")

# ---------- 7. 调用模型 ----------
print("=" * 60)
print("2. 调用模型：")
response = llm.invoke(messages)
print("回复：", response.content)
print("=" * 60)