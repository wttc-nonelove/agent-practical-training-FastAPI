from fastapi import FastAPI, Request,HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel

# ---------- 创建应用 ----------
app = FastAPI(
    title="智能客服系统",
    description="第1天：FastAPI入门 + 统一响应格式",
    version="1.0.0"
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

# ---------- 路由 ----------
@app.get("/")
def root():
    return success_response(data={"message": "智能客服系统运行中"})

@app.get("/hello/{name}")
def say_hello(name: str):
    return success_response(data={"message": f"你好，{name}！"})

@app.get("/user/{user_id}")
def get_user(user_id: int):
    if user_id < 1:
        raise HTTPException(status_code=400, detail="用户ID必须大于0")
   
    if user_id > 100:
        raise HTTPException(status_code=404, detail="用户不存在")
    
    return {"id": user_id, "name": f"用户{user_id}"}

@app.get("/chat")
def chat(q: str, session_id: str = None, page: int = 1):
    return success_response(data={"question": q, "session_id": session_id, "page": page})

@app.get("/error/zero")
def error_zero():
    return 1 / 0  # → Exception 处理器

@app.post("/echo")
def echo(request: ChatRequest):
    print("🟢 执行路由函数")
    return success_response(data={"reply": f"你说的是：{request.message}"})