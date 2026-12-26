# Agent Practical Training · FastAPI

从 FastAPI 入门到大模型接入、多轮对话、LangChain 流式输出、Streamlit 聊天前端，再到 **RAG 检索增强问答（Embedding + 向量库 Chroma + DeepSeek）** 的完整实践项目。

后端基于 **FastAPI + Pydantic v2**，大模型接入 **DeepSeek / 阿里云百炼（通义千问）** 的 OpenAI 兼容接口，Day03 起使用 **LangChain（LCEL）** 组织提示词与对话链；Day05 引入 **sentence-transformers（BGE 中文向量模型）+ ChromaDB** 构建本地知识库，对外提供带多轮记忆、向量化失败自动降级的「小秋秋」智能客服，前端为 **Streamlit** 聊天界面。

---

## ✨ 功能概览

- **Day01**：FastAPI 基础路由、路径/查询参数、Pydantic 请求体校验、多种响应类型
- **Day02**：接入 OpenAI 兼容大模型（DeepSeek / DashScope），统一响应格式与异常处理，多轮会话历史管理
- **Day03**：LangChain `ChatOpenAI` + `ChatPromptTemplate` + `StrOutputParser` 组装 LCEL 链，支持同步对话与 **SSE 流式输出**；配套 Streamlit 前端（流式打字机效果、多会话、重置对话、暗金主题 + 背景图）
- **Day04**：过渡副本目录，代码沿用 Day03 的 LangChain 智能秘书（`main.py` / `core` / `prompts` / `services` / `frontend`）
- **Day05**：RAG 检索增强问答
  - Embedding 向量化（`BAAI/bge-small-zh-v1.5`）与语义检索
  - 知识库加载与切分（`txt / md / docx / pdf`），ChromaDB 向量库持久化与多集合管理
  - `RAGService`：检索 Top-K → 拼接参考资料 → DeepSeek 生成；多轮上下文（历史消息 + 追问改写检索词）
  - **降级策略**：知识库加载 / 向量化失败时自动降级为普通聊天（`mode = "chat"`）
  - 「小秋秋」智能客服：FastAPI 后端（同步 + SSE 流式）+ Streamlit 前端

---

## 📁 项目结构

```text
FastAPI/
├── .env                        # 本地环境变量（已 .gitignore，不提交）
├── .env.example                # 环境变量模板
├── .gitignore                  # 忽略 .env、缓存、chroma_db* 等
├── requirements.txt            # 项目依赖（含 RAG：sentence-transformers / torch / chromadb）
├── .streamlit/
│   └── config.toml             # Streamlit 暗金主题配置
├── Day01/                      # FastAPI 入门
│   ├── main.py                 # 基础路由 / 参数校验 / 请求体模型
│   └── pydanticDemo.py         # JSON、HTML、文件响应示例
├── Day02/                      # LLM 接入 + 多轮对话
│   ├── main.py                 # 智能客服服务（DashScope LLMAdapter）
│   ├── core/conversation.py    # ConversationManager 会话历史管理
│   ├── service/llm/            # BaseLLM 抽象、DeepSeekAdapter、LLMAdapter
│   └── test_*.py               # 直连 / 统一响应 / 会话示例
├── Day03/                      # LangChain + 流式输出 + Streamlit 前端
│   ├── main.py                 # 智能私人秘书后端（REST + SSE，端口 8000）
│   ├── core/conversation.py    # 多 session 对话历史管理
│   ├── prompts/system_prompts.py
│   ├── services/langchain_service.py  # LangChainChatService：LCEL 链 + chat / stream_chat
│   ├── frontend/               # streamlit_app.py / 05_layout.py / test_app.py
│   └── test_langchain.py / test_prompt.py / test_chain.py
├── day04/                      # Day03 代码过渡副本（结构同 Day03）
│   ├── main.py
│   ├── core/  prompts/  services/
│   ├── frontend/
│   └── test_*.py
├── day05/                      # RAG 检索增强（Embedding + 知识库 + Chroma + DeepSeek）
│   ├── app/
│   │   ├── main.py             # 「小秋秋」智能客服后端（DeepSeek + RAG，端口 8000）
│   │   ├── config.py           # 配置类：模型 / Embedding / 知识库目录 / Chroma 目录 / Top-K
│   │   ├── core/conversation.py
│   │   ├── prompts/system_prompts.py   # RAG_SYSTEM_PROMPT（小秋秋）/ CHAT_SYSTEM_PROMPT（降级）
│   │   ├── rag/
│   │   │   ├── embeddings.py   # EmbeddingModel：BGE 向量化 + 余弦相似度
│   │   │   ├── knowledge_base.py   # KnowledgeBase：加载 txt/md/docx/pdf 并从目录批量切分
│   │   │   ├── retriever.py    # Retriever：内存检索（相似度排序取 Top-K）
│   │   │   └── vector_store.py # VectorStore：Chroma PersistentClient 封装（add / search / clear）
│   │   ├── services/
│   │   │   ├── langchain_service.py   # LangChainChatService（普通聊天）
│   │   │   └── rag_service.py  # RAGService：检索增强 + 多轮 + 失败降级
│   │   ├── knowledge_base/     # 示例知识库（faq.txt、产品手册.txt、会员权益.txt、售后手册.pdf、公司简介.docx）
│   │   ├── demo_01_embedding.py    # Embedding 基础
│   │   ├── demo_02_search.py       # 语义检索
│   │   ├── demo_03_rag_qa.py       # 命令行版 RAG 问答
│   │   └── test_chroma*.py / test_knowledge_to_chroma.py   # Chroma 向量库练习
│   └── frontend/
│       └── streamlit_app.py    # 「小秋秋」聊天界面（背景图 + 毛玻璃暗金主题，显示 RAG/降级模式）
└── files/                      # 静态资源（前端背景图等）
```

> 说明：`day04/`、`day05/` 目录名是小写（与 `Day01~Day03` 大小写不一致），Windows 下不影响运行；在 Linux/macOS 上执行命令时请按实际目录名书写。

---

## 🧰 环境准备

- Python 3.11+（开发环境：Anaconda + Python 3.13，conda 环境 `agent-practical-training`）
- 安装依赖：

```bash
pip install -r requirements.txt
```

主要依赖：`fastapi 0.168.3`、`uvicorn 0.58.0`、`openai 3.74.1`、`langchain 1.7.1`、`langchain-openai 1.8.11`、`streamlit 1.69.0`、`python-dotenv 1.2.4`、`sentence-transformers`、`torch`、`chromadb`。

首次运行 Day05 时，`BAAI/bge-small-zh-v1.5` 向量模型会自动下载并缓存到 `~/.cache/huggingface`（国内网络建议配置 `HF_ENDPOINT=https://hf-mirror.com`）；Chroma 默认 ONNX 模型会缓存在 `~/.cache/chroma`，本项目已自定义为 BGE 模型，不会触发该下载。

---

## 🔐 环境变量配置

复制模板并填入自己的 Key：

```bash
cp .env.example .env     # Windows PowerShell: Copy-Item .env.example .env
```

| 变量 | 说明 | 示例 / 默认值 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek API Key（Day02 / Day03 / Day05 必填） | `sk-...` |
| `DEEPSEEK_MODEL` | DeepSeek 模型名 | `deepseek-flash`（默认 `deepseek-chat`） |
| `DEEPSEEK_BASE_URL` | DeepSeek 接口地址 | `https://api.deepseek.com/v1` |
| `DASHSCOPE_API_KEY` | 阿里云百炼 API Key（Day02 可选） | `sk-...` |
| `DASHSCOPE_MODEL` | 通义模型名 | `qwen4-max` |
| `DASHSCOPE_BASE_URL` | DashScope 兼容接口地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `HF_ENDPOINT` | HuggingFace 镜像地址（day05 下载向量模型用） | `https://hf-mirror.com` |
| `EMBEDDING_MODEL` | Embedding 模型名 | `BAAI/bge-small-zh-v1.5` |
| `RAG_TOP_K` | 检索返回条数 | `3` |
| `KNOWLEDGE_BASE_DIR` | 知识库目录（相对路径相对 `day05/app` 解析） | `./knowledge_base` |
| `CHROMA_DB_DIR` | Chroma 持久化目录（相对路径相对 `day05/app` 解析） | `./chroma_db` |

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

### Day04 · 过渡副本

结构与启动方式与 Day03 相同（`python ./day04/main.py`、`streamlit run ./day04/frontend/streamlit_app.py`），作为 Day03 → Day05 的代码过渡备份。

### Day05 · RAG 检索增强（Embedding + Chroma + DeepSeek）

命令行 Demos / 练习脚本：

```bash
python ./day05/app/demo_01_embedding.py              # BGE Embedding 基础（向量化 + 相似度）
python ./day05/app/demo_02_search.py                 # 内存语义检索
python ./day05/app/demo_03_rag_qa.py                 # 命令行版 RAG 问答（加载知识库 → 检索 → DeepSeek）
python ./day05/app/test_chroma.py                    # Chroma 内存客户端快速验证
python ./day05/app/test_chroma_first.py              # Chroma 持久化 + BGE + upsert + 查询
python ./day05/app/test_chroma_collection.py         # 集合创建 / 获取 / 列出
python ./day05/app/test_chroma_multi_collections.py  # 一个客户端多个集合
python ./day05/app/test_knowledge_to_chroma.py       # 知识库文件按集合写入 Chroma 测试库
```

启动「小秋秋」智能客服（后端 + 前端）：

```bash
# 1) 启动后端（http://127.0.0.1:8000）
python ./day05/app/main.py

# 2) 另开一个终端启动前端（在 FastAPI 目录下启动）
streamlit run ./day05/frontend/streamlit_app.py
```

> 首次启动后端会加载知识库并做向量化（约 5~15 秒），日志出现
> `✅ RAG 就绪：知识库已向量化 87 条` 即进入 RAG 增强模式；
> 若出现 `⚠️ 知识库向量化失败，已降级为普通聊天` 则进入普通聊天降级模式。

---

## 🔌 后端接口

### Day05（DeepSeek + RAG）· `http://127.0.0.1:8000`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 服务信息（含当前 `mode`：`rag` / `chat`） |
| `GET` | `/health` | 健康检查：`{"status":"healthy","mode":"rag","kb_size":87,"degrade_reason":null}` |
| `POST` | `/api/chat` | 同步对话：`{"message","session_id","temperature"}` → `data.reply / data.session_id / data.mode` |
| `POST` | `/api/chat/stream` | **SSE 流式对话**：逐块 `data: {"content": "...", "done": false}`，结束 `content: "[DONE]"`（附 `mode`） |
| `POST` | `/api/chat/reset?session_id=xxx` | 清空指定会话的对话历史 |

RAG 处理流程（`RAGService`）：

1. 启动时加载 `day05/app/knowledge_base`（txt / md / docx / pdf）→ `EmbeddingModel` 向量化 → 构建检索器；任一步失败则降级为普通聊天
2. 每轮对话取会话历史（`ConversationManager`，默认保留 5 轮）→ 对「那…/这…/短追问」自动拼上一轮用户问题作为检索 query → 取 Top-K 资料拼进 `RAG_SYSTEM_PROMPT` 的 `{context}` → `prompt | llm | StrOutputParser`
3. 保存 user / assistant 消息；同步与流式共用同一套逻辑

### Day03（LangChain 智能秘书）

服务地址同上，接口路径一致（`/`、`/health`、`/api/chat`、`/api/chat/stream`、`/api/chat/reset`），不含 RAG 检索与 `mode` 字段。

统一响应格式：

```json
{ "code": 0, "msg": "success", "data": { "reply": "...", "session_id": "..." } }
```

---

## 🛠 技术栈

- **Web 框架**：FastAPI、Uvicorn
- **数据校验**：Pydantic v2
- **大模型 SDK**：OpenAI Python SDK（OpenAI 兼容接口）、LangChain / langchain-openai（LCEL）
- **模型服务**：DeepSeek、阿里云百炼 DashScope（通义千问）
- **RAG / 向量检索**：sentence-transformers（`BAAI/bge-small-zh-v1.5`）、PyTorch、ChromaDB、pypdf、python-docx
- **前端**：Streamlit
- **配置管理**：python-dotenv