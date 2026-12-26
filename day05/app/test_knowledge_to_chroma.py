"""
演示：一个客户端创建多个集合，并从 knowledge_base 加载真实文档
"""
import os
import chromadb
from chromadb.utils import embedding_functions
from config import config
from rag.knowledge_base import KnowledgeBase   

# 使用 BGE 模型进行向量化
bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=config.EMBEDDING_MODEL
)

# 1. 创建客户端：独立测试库 + 绝对路径，不受运行目录(cwd)影响，也不污染正式库
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db_test")
client = chromadb.PersistentClient(path=DB_PATH)
KB_DIR = config.KNOWLEDGE_BASE_DIR


# 2. 按文件类型加载并切分（规则与 rag/knowledge_base.py 保持一致）
def _skip(line: str) -> bool:
    line = line.strip()
    return (not line) or (line.startswith("【") and line.endswith("】")) or line.startswith("#")


def load_file(path: str):
    """返回该文件切分后的文本块列表"""
    if path.endswith((".txt", ".md")):
        with open(path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if not _skip(line)]

    if path.endswith(".docx"):
        from docx import Document
        return [p.text.strip() for p in Document(path).paragraphs if not _skip(p.text)]

    if path.endswith(".pdf"):
        from pypdf import PdfReader
        out = []
        for page in PdfReader(path).pages:
            text = (page.extract_text() or "").strip()
            if text:
                out.append(text)
        return out

    return []


# 3. 集合 -> 要加载的文件（要改归属，只改这张表）
FILE_TO_COLLECTION = {
    "company":   ["智核公司简介.docx"],
    "knowledge": ["faq.txt"],
    "products":  ["产品手册.txt", "产品售后服务手册.pdf"],
    "orders":    ["会员权益.txt"],
}

# 4. 逐集合加载并写入
for col_name, files in FILE_TO_COLLECTION.items():
    col = client.get_or_create_collection(name=col_name, embedding_function=bge_embedding)

    # 保证脚本可重复运行：先清掉旧数据，否则相同 id 再 add 会报 ID 冲突
    old_ids = col.get()["ids"]
    if old_ids:
        col.delete(ids=old_ids)

    for fname in files:
        chunks = load_file(os.path.join(KB_DIR, fname))
        if not chunks:
            continue
        # 确定性 id + 来源元数据，方便回溯是哪个文件
        ids = [f"{col_name}:{fname}:{i}" for i in range(len(chunks))]
        metas = [{"source": fname, "chunk_index": i} for i in range(len(chunks))]
        col.add(documents=chunks, ids=ids, metadatas=metas)
        print(f"✅ {col_name} <- {fname}：{len(chunks)} 条")

# 5. 查看结果
print("\n所有集合：")
for col in client.list_collections():
    print(f"  - {col.name}（{col.count()} 条）")
