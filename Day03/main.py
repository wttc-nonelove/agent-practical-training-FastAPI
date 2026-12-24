# day03/main.py

import json
import os
import uuid

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from Day03.core.conversation import ConversationManager
from Day03.services.langchain_service import LangChainChatService

# 加载 .env
load_dotenv()

# 创建 FastAPI 应用
app = FastAPI(
    title="私人智能秘书",
    description="Day03：LangChain + 流式输出 + Streamlit 最小界面",
    version="3.0.0",
)

# 读取 DeepSeek 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 对话历史管理器：按 session_id 隔离，最多保留 3 轮
conversation_manager = ConversationManager(max_history=3)

if DEEPSEEK_API_KEY:
    # LangChain 对话服务：内部负责取历史、调模型、保存历史
    langchain_service = LangChainChatService(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        model=DEEPSEEK_MODEL,
        conversation_manager=conversation_manager,
    )
else:
    langchain_service = None
    print("⚠️ 未设置 DEEPSEEK_API_KEY，请在 .env 中配置")


class ChatRequest(BaseModel):
    """对话请求体"""
    message: str = Field(..., min_length=1, max_length=1000, description="用户消息")
    session_id: str | None = Field(None, description="会话ID，可选")
    temperature: float = Field(0.7, ge=0, le=2, description="温度参数")


class ExtractRequest(BaseModel):
    """结构化抽取请求体"""
    text: str = Field(..., min_length=1, max_length=1000, description="待抽取文本")


def success_response(data=None, msg="success"):
    """统一成功响应：code=0"""
    return {"code": 0, "msg": msg, "data": data}


def error_response(code: int, msg: str, data=None):
    """统一错误响应：code 非 0"""
    return {"code": code, "msg": msg, "data": data}


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Pydantic 参数校验失败 → 400 统一结构"""
    errors = [
        {"field": ".".join(str(x) for x in e["loc"]), "msg": e["msg"]}
        for e in exc.errors()
    ]
    return JSONResponse(
        status_code=400,
        content=error_response(400, "请求参数校验失败", errors),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """主动抛出的 HTTPException → 统一结构"""
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(exc.status_code, str(exc.detail)),
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """未知异常 → 500 统一结构"""
    return JSONResponse(
        status_code=500,
        content=error_response(500, f"服务器内部错误: {str(exc)}"),
    )


@app.get("/")
def root():
    return success_response(data={
        "service": "智能私人秘书系统",
        "version": "3.0.0",
        "status": "running",
    })


@app.get("/health")
def health():
    return success_response(data={"status": "healthy"})


@app.post("/api/chat")
def chat_api(request: ChatRequest):
    """
    同步对话接口。
    路由只负责：取 session_id、调 service、返回统一响应。
    历史会话由 LangChainChatService 内部的 ConversationManager 维护。
    """
    if langchain_service is None:
        return error_response(500, "LangChain 服务未初始化，请检查 DEEPSEEK_API_KEY")

    # 没传 session_id 就自动生成，前端应保存返回值并复用
    session_id = request.session_id or str(uuid.uuid4())

    try:
        # 业务逻辑全部在 service 里
        reply = langchain_service.chat(
            session_id=session_id,
            message=request.message,
            temperature=request.temperature,
        )
        return success_response(data={
            "reply": reply,
            "session_id": session_id,
        })
    except Exception as e:
        return error_response(500, f"对话服务异常: {str(e)}")


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    """
    流式对话接口：SSE 逐块返回。
    chain.stream() 在 LangChainChatService.stream_chat 内部调用。
    """
    if langchain_service is None:
        raise HTTPException(status_code=500, detail="LangChain 服务未初始化")

    session_id = request.session_id or str(uuid.uuid4())

    def generate():
        try:
            # 逐块拿到字符串
            for chunk in langchain_service.stream_chat(
                session_id=session_id,
                message=request.message,
                temperature=request.temperature,
            ):
                # SSE 格式：data: {...}\n\n
                # ensure_ascii=False 避免中文变成 \u5c0f
                payload = {"content": chunk, "done": False}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 结束标记
            done_payload = {
                "content": "[DONE]",
                "done": True,
                "session_id": session_id,
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

        except Exception as e:
            # 流式异常也通过 SSE 返回，前端能显示
            err_payload = {
                "content": f"❌ 流式对话异常: {str(e)}",
                "done": True,
                "session_id": session_id,
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat/reset")
def reset_chat(session_id: str = "default"):
    """清空指定 session 的对话历史"""
    conversation_manager.clear_session(session_id)
    return success_response(
        data={"session_id": session_id},
        msg="会话历史已重置",
    )


if __name__ == "__main__":
    if langchain_service is None:
        print("⚠️ 请先在 .env 中配置 DEEPSEEK_API_KEY")
    else:
        print("✅ DeepSeek + LangChain 配置成功")
        print("🚀 启动：uvicorn day03.main:app --reload")
        uvicorn.run(app, host="127.0.0.1", port=8000)