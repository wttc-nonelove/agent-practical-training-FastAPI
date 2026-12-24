import os
from fastapi import FastAPI, Request,HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.responses import JSONResponse
import uvicorn

from typing import Optional

from service.llm import LLMAdapter

# 🆕 导入对话管理器
from core.conversation import ConversationManager

# ---------- System Prompt ----------
SYSTEM_PROMPT = """你是一个人工智能秘书助手，名为"大肥鱼"。

## 角色定位
- 你是一私人的人工智能助手秘书
- 主要服务：为用户提供专业的咨询、建议、服务等

## 核心行为准则
1. 始终以热情、专业、友好的态度服务用户
2. 主动提供帮助，引导用户表达需求
3. 严格遵守数据隐私保护规定

## 回复风格
- 语气亲切，使用"主人"而非"你"
- 适当使用emoji增加亲和力
- 结构：结论先行 → 详细说明 → 下一步建议

## 服务范围
- ✅ 产品咨询、订单查询、退换货处理
- ❌ 不回答与业务无关的问题

当前服务时间：2026年9月
"""

# ---------- 加载环境变量 ----------
load_dotenv()


# ---------- 创建应用 ----------
app = FastAPI(
    title="智能客服系统",
    description="第2天：FastAPI入门 + DeepSeek接入",
    version="1.0.0"
)



# ---------- 初始化大模型 ----------
llm = LLMAdapter(
    api_key = os.getenv("DASHSCOPE_API_KEY"), 
    model = os.getenv("DASHSCOPE_MODEL", "qwen4-max"), 
    base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    )


# ---------- 初始化对话管理器 ----------
conversation_manager = ConversationManager(max_history=3)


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



# ⭐ 1. HTTPException 处理器（自定义HTTP异常）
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


@app.get("/health")
def health():
    return success_response({"status": "healthy"})


# ---------- 核心接口：智能对话 ----------
@app.post("/api/chat")
def chat_api(request: ChatRequest):
    """
    智能客服对话接口(支持会话)

    请求体：
        - message: 用户消息（必填）
        - session_id: 会话ID（可选）
        - temperature: 温度参数（可选，默认0.7）
    """
    # 检查大模型是否初始化
    if llm is None:
        return error_response(500, "大模型未初始化，请检查 API Key 配置")

     # 1. 获取历史(新增)
    history = conversation_manager.get_history(request.session_id)

    # 2. 保存用户消息（新增）
    conversation_manager.add_message(
        request.session_id,
        "user",
        request.message
    )

    try:
        # 3. 构建完整消息（system + 历史）
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *history
        ]

        # 4. 调用大模型
        response = llm.chat(
            messages=messages,
            temperature=request.temperature
        )

        # 5. 提取回复
        reply = response.choices[0].message.content
        tokens_used = response.usage.total_tokens

        # 6. 保存助手回复
        conversation_manager.add_message(
            request.session_id,
            "assistant",
            reply
        )

        # 7. 返回统一格式
        return success_response(data={
            "reply": reply,
            "session_id": request.session_id,
            "tokens_used": tokens_used,
            "history_length": len(history) // 2  # 对话轮数
        })

    except Exception as e:
        return error_response(500, f"对话服务异常: {str(e)}")

# ---------- 🆕 重置对话 ----------
@app.post("/api/chat/reset")
def reset_conversation(session_id: str = "default"):
    """重置指定会话的对话历史"""
    conversation_manager.clear_session(session_id)
    return success_response(data={
        "message": "对话已重置",
        "session_id": session_id
    })


# ---------- 测试入口 ----------
if __name__ == "__main__":
    if llm is None:
        print("⚠️ 请先在 .env 文件中配置 DEEPSEEK_API_KEY")
    else:
        print("✅ DeepSeek API 配置成功")
        print("🚀 启动服务........")
        uvicorn.run(app, host="127.0.0.1", port=8000)