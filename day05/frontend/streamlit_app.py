import base64
import json
import os
import uuid
from pathlib import Path

import requests
import streamlit as st

# ---------- 配置 ----------
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
CHAT_STREAM_API = f"{API_BASE}/api/chat/stream"
CHAT_RESET_API = f"{API_BASE}/api/chat/reset"
HEALTH_API = f"{API_BASE}/health"

# 背景图：FastAPI/files/naiwaking.png
_BG_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "files" / "naiwaking.png",  # FastAPI/files/...
    Path.cwd() / "files" / "naiwaking.png",
]

WELCOME_MESSAGE = (
    "👋 您好！我是智能客服小秋秋，很高兴为您服务！\n\n"
    "我可以帮您：\n"
    "📦 退换货政策\n"
    "🚚 发货与物流\n"
    "💳 退款与发票\n"
    "🎁 会员权益"
)
RESET_MESSAGE = "👋 对话已重置，我是小秋秋，有什么可以帮您的？"

EXAMPLE_QUESTIONS = [
    "怎么退货？",
    "那退款要多久？",
    "会员退货有优惠吗？",
]

AVATARS = {"user": "🧑", "assistant": "👩"}


# ---------- 页面配置（必须是第一个 Streamlit 调用） ----------
st.set_page_config(
    page_title="🤖 小秋秋 · 智能客服",
    page_icon="💬",
    layout="centered",
)


# ---------- 主题样式 ----------
@st.cache_data(show_spinner=False)
def build_theme_css() -> str:
    """读取背景图转成 base64，拼出整页 CSS（缓存，只读一次文件）"""
    bg_url = "none"
    for path in _BG_CANDIDATES:
        if path.is_file():
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            bg_url = f'url("data:image/png;base64,{b64}")'
            break

    return f"""
<style>
:root {{
    --gold: #e8c37a;
    --gold-2: #f6dfa8;
    --ink: #f7ecd9;
}}

/* 整页背景：底层暖金图片 + 上层深色渐变遮罩，保证文字可读 */
.stApp {{
    background-image:
        linear-gradient(180deg, rgba(10, 8, 5, 0.58) 0%, rgba(10, 8, 5, 0.74) 100%),
        {bg_url};
    background-size: cover, cover;
    background-position: center center, center center;
    background-attachment: fixed, fixed;
    background-repeat: no-repeat, no-repeat;
    background-color: #0f0c08;
    color: var(--ink);
}}

/* 顶部栏透明 */
header[data-testid="stHeader"] {{
    background: transparent;
}}

/* 主内容区宽度与顶部留白 */
.block-container {{
    max-width: 880px;
    padding-top: 2.4rem;
    padding-bottom: 6rem;
}}

/* 标题 */
h1 {{
    color: var(--gold-2) !important;
    letter-spacing: 1px;
    text-shadow: 0 2px 18px rgba(0, 0, 0, 0.65);
}}

/* 副标题 */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
    color: #f1e3c8 !important;
    opacity: 0.95;
}}

/* 正文文字 */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong {{
    color: var(--ink);
}}

/* 对话气泡：毛玻璃卡片 */
[data-testid="stChatMessage"] {{
    background: rgba(18, 14, 9, 0.56);
    border: 1px solid rgba(232, 195, 122, 0.30);
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 10px;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
}}

/* 侧边栏 */
section[data-testid="stSidebar"] {{
    background: rgba(12, 9, 6, 0.74);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-right: 1px solid rgba(232, 195, 122, 0.28);
}}
section[data-testid="stSidebar"] * {{
    color: var(--ink);
}}
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] strong {{
    color: var(--gold-2) !important;
}}
section[data-testid="stSidebar"] hr {{
    border-color: rgba(232, 195, 122, 0.25);
}}

/* 侧边栏按钮 */
section[data-testid="stSidebar"] button {{
    background: rgba(232, 195, 122, 0.10) !important;
    color: var(--ink) !important;
    border: 1px solid rgba(232, 195, 122, 0.38) !important;
    border-radius: 10px !important;
    transition: all 0.18s ease;
}}
section[data-testid="stSidebar"] button:hover {{
    background: rgba(232, 195, 122, 0.24) !important;
    border-color: var(--gold) !important;
    color: #ffffff !important;
}}

/* 滑块圆点 */
section[data-testid="stSidebar"] [data-baseweb="slider"] div[role="slider"] {{
    background-color: var(--gold) !important;
}}

/* 底部聊天输入框 */
[data-testid="stBottom"], [data-testid="stBottom"] > div {{
    background: transparent !important;
}}
[data-testid="stChatInput"], [data-testid="stChatInputContainer"] {{
    background: rgba(18, 14, 9, 0.78) !important;
    border: 1px solid rgba(232, 195, 122, 0.40) !important;
    border-radius: 14px !important;
}}
[data-testid="stChatInput"] textarea {{
    color: var(--ink) !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{
    color: rgba(247, 236, 217, 0.55) !important;
}}

/* 提示框统一成深色玻璃 */
[data-testid="stAlert"] {{
    background: rgba(18, 14, 9, 0.78) !important;
    border: 1px solid rgba(232, 195, 122, 0.38) !important;
    border-radius: 12px;
}}
[data-testid="stAlertContainer"] {{
    background: transparent !important;
    border: none !important;
}}
[data-testid="stAlert"] * {{
    color: var(--ink) !important;
}}
</style>
"""


st.markdown(build_theme_css(), unsafe_allow_html=True)

st.title("🤖 小秋秋 · 智能客服")
st.caption("💡 基于 DeepSeek + RAG 检索增强的智能客服助手（知识库不可用时自动降级为普通聊天）")


# ---------- 工具函数 ----------
def error_detail(resp: requests.Response) -> str:
    """尽量从后端统一错误结构 {code, msg, data} 里取出可读信息"""
    try:
        body = resp.json()
        if isinstance(body, dict):
            return str(body.get("msg") or body.get("detail") or body)
    except ValueError:
        pass
    return resp.text[:200] or resp.reason or "未知错误"


def stream_chat(message: str, session_id: str, temperature: float):
    """调用后端 SSE 流式接口，逐块 yield 文本"""
    with requests.post(
        CHAT_STREAM_API,
        json={
            "message": message,
            "session_id": session_id,
            "temperature": temperature,
        },
        stream=True,
        timeout=(5, 120),  # (连接超时, 读取超时)，流式读取按块计时
    ) as resp:
        if resp.status_code != 200:
            raise RuntimeError(
                f"请求失败（HTTP {resp.status_code}）：{error_detail(resp)}"
            )

        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue

            data_str = line[len("data:"):].strip()
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            content = data.get("content", "")
            if data.get("done") or content == "[DONE]":
                break
            if content:
                yield content


def handle_prompt(prompt: str, temperature: float) -> None:
    """发送一条用户消息：流式展示回复，并把消息写入会话历史"""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        placeholder = st.empty()
        full_response = ""
        try:
            for chunk in stream_chat(prompt, st.session_state.session_id, temperature):
                full_response += chunk
                placeholder.markdown(full_response + "▌")
        except requests.RequestException as e:
            st.error(f"连接失败：{e}")
            full_response = full_response or f"连接失败：{e}"
        except Exception as e:
            st.error(str(e))
            full_response = full_response or f"服务暂时不可用：{e}"

        final_text = full_response or "（没有收到回复）"
        placeholder.markdown(final_text)

    st.session_state.messages.append({"role": "assistant", "content": final_text})


# ---------- 初始化会话状态 ----------
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME_MESSAGE}]
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]

# ---------- 侧边栏 ----------
with st.sidebar:
    st.markdown("### 🔧 设置")
    st.markdown(f"**会话ID**: `{st.session_state.session_id}`")

    temperature = st.slider(
        "回复温度 temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.1
    )

    if st.button("🔄 重置对话", width="stretch"):
        try:
            resp = requests.post(
                CHAT_RESET_API,
                params={"session_id": st.session_state.session_id},
                timeout=5,
            )
            if resp.status_code == 200:
                st.session_state.messages = [
                    {"role": "assistant", "content": RESET_MESSAGE}
                ]
                st.session_state.pop("pending_prompt", None)
                st.rerun()
            else:
                st.error(f"重置失败：{error_detail(resp)}")
        except requests.RequestException as e:
            st.error(f"重置失败：{e}")

    st.markdown("---")
    st.markdown("### 💡 示例提问")
    for i, ex in enumerate(EXAMPLE_QUESTIONS):
        if st.button(ex, key=f"example_{i}", width="stretch"):
            # 不直接 append，交给下方统一的聊天处理逻辑，这样示例会真正请求后端
            st.session_state.pending_prompt = ex
            st.rerun()

    st.markdown("---")
    st.markdown("### 📊 系统状态")
    try:
        resp = requests.get(HEALTH_API, timeout=2)
        if resp.status_code == 200:
            data = resp.json().get("data", {})
            if data.get("mode") == "rag":
                st.success(f"✅ 后端服务正常（RAG 增强 · 知识库 {data.get('kb_size', 0)} 条）")
            elif data.get("mode") == "chat":
                st.warning("⚠️ 知识库向量化失败，已降级为普通聊天")
            else:
                st.success("✅ 后端服务正常")
        else:
            st.error(f"❌ 后端异常（HTTP {resp.status_code}）")
    except requests.RequestException:
        st.error("❌ 后端服务未启动")

# ---------- 显示历史消息 ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS.get(message["role"])):
        st.markdown(message["content"])

# ---------- 聊天输入 ----------
typed_prompt = st.chat_input("请输入您的问题...")
prompt = st.session_state.pop("pending_prompt", None) or typed_prompt
if prompt:
    handle_prompt(prompt, temperature)