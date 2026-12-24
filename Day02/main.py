import os
from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from service.llm import LLMAdapter 


# ---------- 加载环境变量 ----------
load_dotenv()

# ---------- 创建应用 ----------
app = FastAPI(
    title="智能客服系统",
    description="第1天：FastAPI入门 + DeepSeek接入",
    version="1.0.0"
)

# ---------- 初始化大模型 ----------
'''
if not DEEPSEEK_API_KEY:
    print("⚠️ 警告：未设置 DEEPSEEK_API_KEY，请在 .env 文件中配置")
    llm = None
else:
    llm = LLMAdapter(api_key=DEEPSEEK_API_KEY, model=DEEPSEEK_MODEL, base_url=DEEPSEEK_BASE_URL)
'''

# ---------- 初始化deepseek模型 ----------
'''
llm = LLMAdapter(
    api_key = os.getenv("DEEPSEEK_API_KEY"), 
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat"), 
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    )
'''
# ---------- 初始化阿里云百炼模型 ----------
llm = LLMAdapter(
    api_key = os.getenv("DASHSCOPE_API_KEY"), 
    model = os.getenv("DASHSCOPE_MODEL", "qwen4-max"), 
    base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    )

# ---------- 请求模型 ----------
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    temperature: float = 0.7


# ---------- 统一响应格式 ----------
def success_response(data=None, msg="success"):
    return {"code": 0, "msg": msg, "data": data}


def error_response(code: int, msg: str, data=None):
    return {"code": code, "msg": msg, "data": data}


# ---------- 校验异常处理 ----------
@app.exception_handler(RequestValidationError)
def validation_exception_handler(request: Request, exc: RequestValidationError):
    print("🔴 进入验证异常处理器")
    errors = [{"field": ".".join(str(e["loc"])), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(
        content=error_response(400, "请求参数校验失败", errors),
        status_code=400
    )



# ⭐  HTTPException 处理器（自定义HTTP异常）
@app.exception_handler(HTTPException)
def http_exception_handler(request: Request, exc: HTTPException):
    print("🔴 进入 HTTPException 处理器")
    print(exc)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(exc.status_code, exc.detail)
    )

# ---------- 全局异常兜底处理 ----------
@app.exception_handler(Exception)
def global_exception_handler(request: Request, exc: Exception):
    print("进入Exception异常处理器")
    print(str(exc))
    return JSONResponse(
        content=error_response(500, f"服务器内部错误: {str(exc)}"),
        status_code=500
    )


# ---------- GET 路由 ----------
@app.get("/")
def root():
    return success_response(data={"message": "智能客服系统运行中"})


@app.get("/hello/{name}")
def say_hello(name: str):
    return success_response(data={"message": f"你好，{name}！"})


@app.get("/chat")
def chat(q: str, session_id: str = None, page: int = 1):
    return success_response(data={"question": q, "session_id": session_id, "page": page})


@app.post("/echo")
def echo(request: ChatRequest):
    return success_response(data={"reply": f"你说的是：{request.message}"})


# ---------- 核心接口：智能对话 ----------
@app.post("/api/chat")
def chat_api(request: ChatRequest):
    """
    智能客服对话接口

    请求体：
        - message: 用户消息（必填）
        - session_id: 会话ID（可选）
        - temperature: 温度参数（可选，默认0.7）
    """
    # 检查大模型是否初始化
    if llm is None:
        return error_response(500, "大模型未初始化，请检查 API Key 配置")

    try:
        # 1. 构造消息列表
        messages = [
            {"role": "system", "content": "你是一个智能客服助手，请用友好专业的语气回答用户问题。"},
            {"role": "user", "content": request.message}
        ]

        # 2. 调用大模型
        response = llm.chat(
            messages=messages,
            temperature=request.temperature
        )

        # 3. 提取回复
        reply = response.choices[0].message.content

        # 4. 返回统一格式
        return success_response(data={
            "reply": reply,
            "session_id": request.session_id
        })

    except Exception as e:
        return error_response(500, f"对话服务异常: {str(e)}")


# ---------- 测试入口 ----------
if __name__ == "__main__":
    if llm is None:
        print("⚠️ 请先在 .env 文件中配置 API_KEY")
    else:
        test_messages = [
            {"role": "user", "content": "你是谁,你能做什么？"}
        ]
        try:
            resp = llm.chat(messages=test_messages)
            print("✅ 测试成功！")
            print(f"回复：{resp.choices[0].message.content}")
        except Exception as e:
            print(f"❌ 测试失败：{e}")