# day05/app/main.py
# Day05：DeepSeek + RAG 增强对话（检索增强生成 + 多轮上下文 + 向量化失败自动降级）

import json
import sys
import uuid
from pathlib import Path

# 把所在目录 day05/app 加入 sys.path，这样在任意目录下运行都能找到 config / core / services / rag / prompts
_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import config
from core.conversation import ConversationManager
from services.rag_service import RAGService

# 创建 FastAPI 应用
app = FastAPI(
    title="智能客服 · 小秋秋",
    description="Day05：DeepSeek + RAG 增强对话（检索增强 + 多轮记忆 + 降级普通聊天）",
    version="5.0.0",
)

# 对话历史管理器：按 session_id 隔离，最多保留 5 轮（多轮追问靠它记住上文）
conversation_manager = ConversationManager(max_history=5)

# DeepSeek + RAG 对话服务：
# 启动时会加载知识库并向量化；若向量化失败，内部自动降级为普通聊天（mode = "chat"）
if config.DEEPSEEK_API_KEY:
    rag_service = RAGService(
        conversation_manager=conversation_manager,
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        model=config.DEEPSEEK_MODEL,
    )
else:
    rag_service = None
    print("⚠️ 未设置 DEEPSEEK_API_KEY，请在 .env 中配置")


class ChatRequest(BaseModel):
    """对话请求体"""
    message: str = Field(..., min_length=1, max_length=1000, description="用户消息")
    session_id: str | None = Field(None, description="会话ID，可选")
    temperature: float = Field(0.7, ge=0, le=2, description="温度参数")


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
        "service": "智能客服 · 小秋秋",
        "version": "5.0.0",
        "mode": rag_service.mode if rag_service else "unavailable",
        "status": "running",
    })


@app.get("/health")
def health():
    """健康检查：同时返回当前模式（rag=知识库增强 / chat=降级普通聊天）"""
    if rag_service is None:
        return success_response(data={
            "status": "unhealthy",
            "mode": "unavailable",
            "reason": "未设置 DEEPSEEK_API_KEY",
        })
    return success_response(data={
        "status": "healthy",
        "mode": rag_service.mode,
        "kb_size": rag_service.kb_size,
        "degrade_reason": rag_service.degrade_reason or None,
    })


@app.post("/api/chat")
def chat_api(request: ChatRequest):
    """
    同步对话接口（DeepSeek + RAG）。
    路由只负责：取 session_id、调 service、返回统一响应。
    历史会话由 RAGService 内部的 ConversationManager 维护。
    """
    if rag_service is None:
        return error_response(500, "对话服务未初始化，请检查 DEEPSEEK_API_KEY")

    # 没传 session_id 就自动生成，前端应保存返回值并复用
    session_id = request.session_id or str(uuid.uuid4())

    try:
        reply = rag_service.chat(
            session_id=session_id,
            message=request.message,
            temperature=request.temperature,
        )
        return success_response(data={
            "reply": reply,
            "session_id": session_id,
            "mode": rag_service.mode,
        })
    except Exception as e:
        return error_response(500, f"对话服务异常: {str(e)}")


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    """
    流式对话接口：SSE 逐块返回。
    RAGService.stream_chat 内部会先检索资料，再逐块流式生成。
    """
    if rag_service is None:
        raise HTTPException(status_code=500, detail="对话服务未初始化")

    session_id = request.session_id or str(uuid.uuid4())

    def generate():
        try:
            for chunk in rag_service.stream_chat(
                session_id=session_id,
                message=request.message,
                temperature=request.temperature,
            ):
                # SSE 格式：data: {...}\n\n
                payload = {"content": chunk, "done": False}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 结束标记（附带当前模式，方便前端显示）
            done_payload = {
                "content": "[DONE]",
                "done": True,
                "session_id": session_id,
                "mode": rag_service.mode,
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

        except Exception as e:
            err_payload = {
                "content": f"❌ 流式对话异常: {str(e)}",
                "done": True,
                "session_id": session_id,
                "mode": rag_service.mode,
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
    if rag_service is None:
        print("⚠️ 请先在 .env 中配置 DEEPSEEK_API_KEY")
    else:
        print(f"✅ DeepSeek 配置成功，当前模式：{'DeepSeek + RAG 增强' if rag_service.mode == 'rag' else '普通聊天（降级）'}")
        print("🚀 启动：python .\\day05\\app\\main.py  →  http://127.0.0.1:%d" % config.PORT)
        uvicorn.run(app, host=config.HOST, port=config.PORT)