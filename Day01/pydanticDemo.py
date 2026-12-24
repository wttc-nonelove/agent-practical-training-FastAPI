from fastapi import FastAPI
from fastapi.responses import JSONResponse,HTMLResponse,FileResponse
import uvicorn

app = FastAPI()

# JSON响应
@app.get("/")
def root():
    return JSONResponse(content={"message": "智能客服系统运行中"})

# HTML响应
@app.get("/html",response_class=HTMLResponse)
async def  get_html():
    return "<h1>欢迎使用智能客服系统</h1>"

# 文件响应
# 用于返回静态文件，如图片、CSS、JavaScript等
@app.get("/file",response_class=FileResponse)
async def get_file():
    path_file = "../files/忧郁变幻.jpg"
    return FileResponse(path_file)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)