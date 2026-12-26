# app/config.py
import os
from dotenv import load_dotenv

load_dotenv()

_APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_dir(env_name: str, default_dir: str) -> str:
    """
    读取目录类配置，统一成绝对路径：
    - 没配环境变量 → 用 default_dir
    - 配了相对路径（如 .env 里的 ./chroma_db）→ 相对 app 目录解析，不受运行目录（cwd）影响
    """
    value = os.getenv(env_name)
    if not value:
        return default_dir
    if not os.path.isabs(value):
        value = os.path.join(_APP_DIR, value)
    return os.path.abspath(value)


class Config:
    """应用配置类 - 集中管理所有配置项"""

    # ==========================================
    # 大模型配置
    # ==========================================
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    # 兼容旧变量名 BASE_URL（.env 里已统一为 DEEPSEEK_BASE_URL）
    BASE_URL = os.getenv("BASE_URL") or DEEPSEEK_BASE_URL

    # ==========================================
    # 服务器配置
    # ==========================================
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 8000))

    # ==========================================
    # 对话配置
    # ==========================================
    MAX_HISTORY = int(os.getenv("MAX_HISTORY", 20))
    DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", 0.7))

    # ==========================================
    # 🆕 RAG 配置（Embedding / 知识库 / Chroma 向量库 / 检索）
    # ==========================================
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    # 目录配置统一解析成绝对路径（受 .env 控制，相对路径相对 app 目录），不受运行目录（cwd）影响
    KNOWLEDGE_BASE_DIR = _resolve_dir("KNOWLEDGE_BASE_DIR", os.path.join(_APP_DIR, "knowledge_base"))
    CHROMA_DB_DIR = _resolve_dir("CHROMA_DB_DIR", os.path.join(_APP_DIR, "chroma_db"))
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", 3))

    # ==========================================
    # 验证配置
    # ==========================================
    @classmethod
    def validate(cls) -> bool:
        """验证必要的配置是否已设置"""
        if not cls.DEEPSEEK_API_KEY:
            print("⚠️ 警告：DEEPSEEK_API_KEY 未设置")
            return False
        return True


# 创建全局配置实例
config = Config()