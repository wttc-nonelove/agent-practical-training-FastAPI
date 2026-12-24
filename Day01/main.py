from fastapi import FastAPI, Path
from pydantic import BaseModel, Field, EmailStr

app = FastAPI(
    title="FastAPI Project",
    version="1.0.0",
    description="A simple FastAPI project"
)

# 路由
@app.get("/")
async def root():
    return {"message": "FastAPI!"}

@app.get("/hello")
async def hello():
    return {"message": "Hello, FastAPI!"}

@app.get("/user/{name}")
async def get_user(name: str):
    return {"message": f"Hello, {name}!"}
@app.get("/user/{id}")
async def get_user2(id: int):
    return {"message": f"Hello, {id}!"}
#path参数
@app.get("/items/{id1}")
async def get_item_2(id1: int = Path(...,description="项目id",ge=1,le=1000)):
    return {"id1": id1}




class user(BaseModel):
    user_id:int = Field(..., description="用户id", ge=1, le=1000)
    name: str = Field(..., description="用户姓名", min_length=1, max_length=50)
    age: int = Field(..., description="用户年龄", ge=0, le=120)
    email: EmailStr = Field(..., description="用户邮箱")

@app.post("/user")
async def create_user(user: user):
    return{"user":user}

class UserMessage(BaseModel):
    content: str = Field(..., description="消息内容", min_length=1, max_length=500)
    user_name: str = Field(..., description="用户姓名", min_length=1, max_length=50)
    
@app.post("/message")
async def create_message(message: UserMessage):
    return {f"message from {message.user_name}说: {message.content}"}