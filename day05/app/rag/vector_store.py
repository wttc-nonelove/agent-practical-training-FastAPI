"""
Chroma向量数据库封装（BGE-small版）
"""
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict
from config import config


class VectorStore:
    """Chroma向量数据库（使用BGE-small模型）"""

    def __init__(self, collection_name: str = "knowledge"):
        """
        初始化向量数据库

        Args:
            collection_name: 集合名称
        """
        # 1. 持久化客户端
        self.client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)

        # 2. 创建BGE向量函数（从config读取模型名）
        self.bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL
        )

        # 3. 获取或创建集合（绑定BGE模型）
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.bge_embedding
        )
        print(f"✅ Chroma集合就绪：{collection_name}（{self.collection.count()} 条）")

    def add_documents(
        self,
        documents: List[str],
        metadatas: List[Dict] = None
    ):
        """
        添加文档到向量库

        Args:
            documents: 文本列表
            metadatas: 元数据列表（可选）
        """
        # 自动生成ID
        existing_count = self.collection.count()
        ids = [f"doc_{existing_count + i}" for i in range(len(documents))]

        self.collection.add(
            documents=documents,
            ids=ids,
            metadatas=metadatas
        )
        print(f"✅ 已添加 {len(documents)} 条到Chroma")

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        检索最相似的k条

        Args:
            query: 查询文本
            top_k: 返回条数

        Returns:
            [{"text": "...", "distance": 0.2, "id": "..."}]
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )

        output = []
        for i in range(len(results['documents'][0])):
            output.append({
                "text": results['documents'][0][i],
                "distance": results['distances'][0][i],
                "id": results['ids'][0][i],
            })
        return output

    def clear(self):
        """清空集合"""
        all_ids = self.collection.get()['ids']
        if all_ids:
            self.collection.delete(ids=all_ids)
            print(f"✅ 已清空 {len(all_ids)} 条")

    def count(self) -> int:
        """获取文档数量"""
        return self.collection.count()

    def get_all(self) -> List[str]:
        """获取所有文档"""
        all_data = self.collection.get()
        return all_data['documents']