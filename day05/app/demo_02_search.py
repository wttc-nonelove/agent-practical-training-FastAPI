r"""
Demo 2：语义检索（知识库写在代码里）
运行：python .\day05\app\demo_02_search.py（在 FastAPI 目录下）
"""
import sys
from pathlib import Path

# 把所在目录 day05/app 加入 sys.path，这样任意目录下运行都能找到 rag / config / services
_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from rag.embeddings import EmbeddingModel
from rag.knowledge_base import KnowledgeBase
from rag.retriever import Retriever

# 1. 初始化
print("正在初始化...")
embed_model = EmbeddingModel()
kb = KnowledgeBase()

# 2. 手动添加知识库（写代码里）
knowledge_base = [
    "退货政策：购买后7天内可以无理由退货，需保持商品完好。",
    "换货政策：购买后15天内可以换货，需提供订单号和购买凭证。",
    "发货时间：正常情况下24小时内发货，节假日顺延。",
    "物流查询：订单发货后可在官网查询物流信息。",
    "支付方式：支持微信、支付宝、银行卡支付。",
    "发票申请：订单完成后可申请电子发票。",
    "会员权益：会员享受9折优惠，生日双倍积分。",
    "客服电话：400-123-4567，服务时间9:00-21:00。",
]
kb.add_documents(knowledge_base)

# 3. 构建索引（向量化）
print("正在向量化知识库...")
retriever = Retriever(embed_model, kb)
retriever.build_index()

# 4. 测试检索
if __name__ == "__main__":
    queries = ["怎么退货？", "什么时候发货？", "有没有优惠？", "怎么联系客服？"]

    for query in queries:
        print(f"\n🔍 查询：{query}")
        print("-" * 60)
        results = retriever.search(query, top_k=2)
        for r in results:
            print(f"  ({r['similarity']:.3f}) {r['text']}")