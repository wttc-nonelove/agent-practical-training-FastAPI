"""
RAG 增强对话服务（Day05）

职责：
1. 启动时加载知识库 → 向量化 → 建检索器；任一步失败则降级为「普通聊天」模式
2. 每轮对话：按历史生成检索 query → 检索 top_k 资料 → 拼进 RAG 提示词 → 调 DeepSeek
3. 多轮上下文：
   - 生成时把历史消息通过 MessagesPlaceholder 传给模型（记得住上文）
   - 检索时把「省略/指代型」追问和上一轮用户问题拼成 query（如「那退款要多久？」）
4. 与 LangChainChatService 共用同一个 ConversationManager，按 session_id 隔离历史
"""
from typing import Iterator, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from config import config
from core.conversation import ConversationManager
from prompts.system_prompts import CHAT_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT
from rag.embeddings import EmbeddingModel
from rag.knowledge_base import KnowledgeBase
from rag.retriever import Retriever
from services.langchain_service import LangChainChatService


class RAGService:
    """DeepSeek + RAG 增强对话服务（支持自动降级为普通聊天）"""

    # 追问常见的开头词
    FOLLOW_UP_PREFIXES = ("那", "这", "它", "他", "她", "还有", "那么", "如果", "同样", "再")

    def __init__(
        self,
        conversation_manager: ConversationManager,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.3,
        top_k: int = 3,
        kb_dir: str | None = None,
    ):
        self.conversation_manager = conversation_manager
        self.top_k = top_k

        # ---- 大模型 ----
        self.llm = ChatOpenAI(
            api_key=api_key or config.DEEPSEEK_API_KEY,
            base_url=base_url or config.DEEPSEEK_BASE_URL,
            model=model or config.DEEPSEEK_MODEL,
            temperature=temperature,
        )
        self.parser = StrOutputParser()

        # ---- 两个提示模板：RAG 增强 / 普通聊天（降级用） ----
        # RAG_SYSTEM_PROMPT 里有 {context} 占位符，invoke/stream 时填检索结果
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])
        self.chat_prompt = ChatPromptTemplate.from_messages([
            ("system", CHAT_SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])

        # ---- RAG 资源（可能初始化失败） ----
        self.rag_ready = False
        self.degrade_reason = ""
        self.kb: KnowledgeBase | None = None
        self.embed_model: EmbeddingModel | None = None
        self.retriever: Retriever | None = None
        self.kb_size = 0

        self._init_rag(kb_dir)

    # ============================================
    # 初始化：加载知识库 + 向量化（失败则降级）
    # ============================================
    def _init_rag(self, kb_dir: str | None = None):
        try:
            # 1. 加载知识库目录（txt / md / docx / pdf）
            kb = KnowledgeBase(kb_dir) if kb_dir else KnowledgeBase()
            count = kb.load_from_directory()
            if count == 0 or kb.size() == 0:
                raise RuntimeError(f"知识库为空或目录不存在：{kb.kb_dir}")

            # 2. 加载 Embedding 模型并向量化知识库
            embed_model = EmbeddingModel()
            retriever = Retriever(embed_model, kb)
            retriever.build_index()

            # 3. 校验向量化结果
            embeddings = kb.embeddings
            if embeddings is None or len(embeddings) != kb.size():
                raise RuntimeError("知识库向量化结果异常（向量数量与文档数量不一致）")

            self.kb = kb
            self.embed_model = embed_model
            self.retriever = retriever
            self.kb_size = kb.size()
            self.rag_ready = True
            print(f"✅ RAG 就绪：知识库已向量化 {self.kb_size} 条（模式：DeepSeek + RAG 增强）")

        except Exception as e:
            # 任何一步失败：不抛异常，降级为普通聊天
            self.rag_ready = False
            self.degrade_reason = f"{type(e).__name__}: {e}"
            print(f"⚠️ 知识库向量化失败，已降级为普通聊天：{self.degrade_reason}")

    @property
    def mode(self) -> str:
        """当前模式：rag = RAG 增强；chat = 普通聊天（降级）"""
        return "rag" if self.rag_ready else "chat"

    # ============================================
    # 检索相关
    # ============================================
    def build_search_query(self, message: str, history: List[dict]) -> str:
        """
        构造检索用的 query：
        - 正常提问：直接用当前问题
        - 省略/指代型追问（很短，或以「那/这/它…」开头）：拼上一轮用户问题，补全语义
          例：上一轮「怎么退货？」+ 本轮「那退款要多久？」→「怎么退货？ 那退款要多久？」
        """
        text = message.strip()
        if not history:
            return text

        last_user = ""
        for msg in reversed(history):
            if msg["role"] == "user":
                last_user = msg["content"]
                break
        if not last_user:
            return text

        is_follow_up = len(text) <= 8 or text.startswith(self.FOLLOW_UP_PREFIXES)
        return f"{last_user} {text}" if is_follow_up else text

    def retrieve(self, query: str) -> List[dict]:
        """检索最相关的 top_k 条知识：[{"text": ..., "similarity": ...}, ...]"""
        if not self.rag_ready or self.retriever is None:
            return []
        return self.retriever.search(query, top_k=self.top_k)

    @staticmethod
    def _format_context(results: List[dict]) -> str:
        """把检索结果拼成放进提示词的参考资料文本"""
        return "\n".join(f"- {r['text']}" for r in results)

    # ============================================
    # 内部：组装本轮要用的 prompt 与输入
    # ============================================
    def _prepare(self, session_id: str, message: str):
        # 1. 取历史（不含当前消息），转成 LangChain 消息，让模型记住上下文
        history = self.conversation_manager.get_history(session_id)
        lc_history = LangChainChatService.to_lc_messages(history)

        # 2. 尝试检索；RAG 未就绪或检索异常 → 本轮用普通聊天提示词
        context = None
        if self.rag_ready:
            try:
                search_query = self.build_search_query(message, history)
                results = self.retrieve(search_query)
                if results:
                    context = self._format_context(results)
            except Exception as e:
                print(f"⚠️ 检索失败，本轮临时降级为普通聊天：{e}")
                context = None

        # 3. 选模板并组装输入
        if context:
            prompt = self.rag_prompt
            inputs = {
                "context": context,
                "history": lc_history,
                "question": message,
            }
        else:
            prompt = self.chat_prompt
            inputs = {
                "history": lc_history,
                "question": message,
            }
        return prompt, inputs

    # ============================================
    # 对话：同步 / 流式
    # ============================================
    def chat(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
    ) -> str:
        """同步对话：返回完整回复字符串"""
        prompt, inputs = self._prepare(session_id, message)

        llm = self.llm.bind(temperature=temperature) if temperature is not None else self.llm
        chain = prompt | llm | self.parser
        reply = chain.invoke(inputs)

        # 保存本轮对话（对话结束后再写入，异常时不留半截记录）
        self.conversation_manager.add_message(session_id, "user", message)
        self.conversation_manager.add_message(session_id, "assistant", reply)
        return reply

    def stream_chat(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """流式对话：逐块 yield 字符串"""
        prompt, inputs = self._prepare(session_id, message)

        llm = self.llm.bind(temperature=temperature) if temperature is not None else self.llm
        chain = prompt | llm | self.parser

        full_reply = ""
        for chunk in chain.stream(inputs):
            if chunk:
                full_reply += chunk
                yield chunk

        self.conversation_manager.add_message(session_id, "user", message)
        self.conversation_manager.add_message(session_id, "assistant", full_reply)