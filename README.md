# Agent Practical Training · FastAPI

从 FastAPI 入门到大模型接入、多轮对话、LangChain 流式输出，再到 Streamlit 聊天前端的完整实践项目。

后端基于 **FastAPI + Pydantic v2**，大模型接入 **DeepSeek / 阿里云百炼（通义千问）** 的 OpenAI 兼容接口，Day03 起使用 **LangChain（LCEL）** 组织提示词与对话链，前端提供 **智能秘书聊天界面**（Streamlit）。

---

## ✨ 功能概览

- **Day01**：FastAPI 基础路由、路径/查询参数、Pydantic 请求体校验、多种响应类型
- **Day02**：接入 OpenAI 兼容大模型（DeepSeek / DashScope），统一响应格式与异常处理，多轮会话历史管理
- **Day03**：LangChain `ChatOpenAI` + `ChatPromptTemplate` + `StrOutputParser` 组装 LCEL 链，支持同步对话与 **SSE 流式输出**；配套 Streamlit 前端（支持流式打字机效果、多会话、重置对话、暗金主题 + 背景图）
- **Day04**：预留目录（后续内容待补充）

---

## 📁 项目结构

```text
FastAPI/
├── .env                        # 本地环境变量（已 .gitignore，不提交）
├── .env.example                # 环境变量模板
├── .gitignore
├── .streamlit/
│   └── config.toml             # Streamlit 暗金主题配置
├── Day01/                      # FastAPI 入门
│   ├── main.py                 # 基础路由 / 参数校验 / 请求体模型
│   └── pydanticDemo.py         # JSON、HTML、文件响应示例
├── Day02/                      # LLM 接入 + 多轮对话
│   ├── main.py                 # 智能客服服务（DashScope LLMAdapter）
│   ├── core/conversation.py    # ConversationManager 会话历史管理
│   ├── service/llm/            # BaseLLM 抽象、DeepSeekAdapter、LLMAdapter
│   ├── test_conversation.py    # 支持会话的 FastAPI 服务完整示例
│   ├── test_deepseek.py        # DeepSeek 直连调用测试
│   ├── test_dashscope.py       # 通义 DashScope（Responses API + 思考模式）测试
│   └── test_response.py        # 统一响应格式与异常处理示例
├── Day03/                      # LangChain + 流式输出 + Streamlit 前端
│   ├── main.py                 # 智能私人秘书后端（REST + SSE）
│   ├── core/conversation.py    # 多 session 对话历史管理
│   ├── prompts/system_prompts.py   # 系统提示词与欢迎语
│   ├── services/langchain_service.py  # LangChainChatService：LCEL 链 + chat / stream_chat
│   ├── frontend/
│   │   ├── streamlit_app.py    # 智能秘书聊天界面（背景图 + 毛玻璃暗金主题）
│   │   ├── 05_layout.py        # Streamlit 布局组件示例
│   │   └── test_app.py         # Streamlit 交互组件示例
│   ├── test_langchain.py       # ChatOpenAI 基础调用
│   ├── test_prompt.py          # ChatPromptTemplate 提示模板
│   └── test_chain.py           # LCEL 链（prompt | llm | parser）示例
├── Day04/                      # （预留）
└── files/                      # 静态资源（前端背景图等）
```

---

## 🧰 环境准备

- Python 3.11+（开发环境：Anaconda + Python 3.13）
- 主要依赖：

```bash
pip install fastapi uvicorn python-dotenv openai langchain langchain-openai streamlit requests
```

开发时使用的主要版本：`fastapi 0.168.3`、`openai 3.74.1`、`langchain 1.7.1`、`langchain-openai 1.8.11`、`streamlit 1.69.0`、`python-dotenv 1.2.4`。

---

## 🔐 环境变量配置

复制模板并填入自己的 Key：

```bash
cp .env.example .env     # Windows PowerShell: Copy-Item .env.example .env
```

| 变量 | 说明 | 示例 / 默认值 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek API Key（Day02 / Day03 必填） | `sk-...` |
| `DEEPSEEK_MODEL` | DeepSeek 模型名 | `deepseek-flash` |
| `DEEPSEEK_BASE_URL` | DeepSeek 接口地址 | `https://api.deepseek.com/v1` |
| `DASHSCOPE_API_KEY` | 阿里云百炼 API Key（Day02 可选） | `sk-...` |
| `DASHSCOPE_MODEL` | 通义模型名 | `qwen4-max` |
| `DASHSCOPE_BASE_URL` | DashScope 兼容接口地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |

> ⚠️ `.env` 已写入 `.gitignore`，不会被提交到仓库；请勿把真实 Key 写进任何 `.py` 文件或提交记录。若 Key 曾经泄露，请尽快到平台重置。

---

## 🚀 快速开始

以下命令均在项目根目录（`FastAPI/`）下执行：

### Day01 · FastAPI 基础

```bash
uvicorn Day01.pydanticDemo:app --reload          # JSON / HTML / 文件响应示例
uvicorn Day01.main:app --reload                  # 路由 + Pydantic 参数校验
```

### Day02 · LLM 接入与多轮对话

```bash
python ./Day02/test_deepseek.py                  # DeepSeek 直连测试
python ./Day02/test_dashscope.py                 # 通义 DashScope 测试
cd Day02 && uvicorn main:app --reload            # 智能客服服务（/api/chat）
```

### Day03 · LangChain + Streamlit 智能秘书

```bash
# 1) 启动后端（默认 http://127.0.0.1:8000）
python ./Day03/main.py

# 2) 另开一个终端启动前端（在 FastAPI 目录下启动，.streamlit 主题配置才会生效）
streamlit run ./Day03/frontend/streamlit_app.py
```

其他示例 / 测试脚本：

```bash
python ./Day03/test_langchain.py                 # ChatOpenAI 基础调用
python ./Day03/test_prompt.py                    # 提示模板 + 多轮消息
python ./Day03/test_chain.py                     # LCEL 链调用
streamlit run ./Day03/frontend/05_layout.py      # Streamlit 布局组件
streamlit run ./Day03/frontend/test_app.py       # Streamlit 交互组件
```

---

## 🔌 Day03 后端接口

服务地址：`http://127.0.0.1:8000`，交互式文档：`http://127.0.0.1:8000/docs`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 服务信息 |
| `GET` | `/health` | 健康检查 |
| `POST` | `/api/chat` | 同步对话，返回完整回复：`{"message","session_id","temperature"}` |
| `POST` | `/api/chat/stream` | **SSE 流式对话**，逐块返回 `data: {"content": "...", "done": false}`，结束为 `content: "[DONE]"` |
| `POST` | `/api/chat/reset?session_id=xxx` | 清空指定会话的对话历史 |

统一响应格式：

```json
{ "code": 0, "msg": "success", "data": { "reply": "...", "session_id": "..." } }
```

---

## 🛠 技术栈

- **Web 框架**：FastAPI、Uvicorn
- **数据校验**：Pydantic v2
- **大模型 SDK**：OpenAI Python SDK（OpenAI 兼容接口）、LangChain / langchain-openai
- **模型服务**：DeepSeek、阿里云百炼 DashScope（通义千问）
- **前端**：Streamlit
- **配置管理**：python-dotenv