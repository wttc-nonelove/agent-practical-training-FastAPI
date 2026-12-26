import chromadb
from chromadb.utils import embedding_functions
from config import config

# 注意使用 BGE 模型进行向量化！！！
bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=config.EMBEDDING_MODEL
)

# 1. 创建客户端（持久化到硬盘）
client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)

# 2. 获取或创建集合（使用 BGE embedding）
try:
    collection = client.create_collection(
        name="my_knowledge",
        embedding_function=bge_embedding  # 绑定模型
    )
except Exception:
    collection = client.get_collection(
        name="my_knowledge",
        embedding_function=bge_embedding
    )

# 3. 添加文档（Chroma自动向量化）
collection.add(
    documents=[
        "退货政策：购买后7天内可以无理由退货，需保持商品完好，并提供购买凭证。",
        "换货政策：购买15天内可以换货，需提供订单号和购买凭证。",
        "发货时间：正常情况下24小时内发货，节假日顺延。",
        "物流查询：订单发货后可在官网或App查询物流信息。",
        "支付方式：支持微信支付、支付宝、银行卡、花呗分期。",
        "发票申请：订单完成后可申请电子发票，一般在3个工作日内发送到邮箱。",
        "会员权益：会员享受9折优惠，生日双倍积分，优先发货。",
        "客服电话：400-123-4567，服务时间9:00-21:00。",
        "维修服务：产品在保修期内免费维修，人为损坏需付费。",
        "优惠活动：新用户首单立减50元，关注公众号可领取优惠券。",
    ],
    ids=["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
)

print(f"✅ 已添加 {collection.count()} 条")

# 4. 查询（Chroma自动向量化问题）
results = collection.query(
    query_texts=["怎么退货？"],
    n_results=2
)

# 5. 显示结果
print(f"\n🔍 查询：怎么退货？")
print("-" * 70)
for i, doc in enumerate(results['documents'][0], 1):
    distance = results['distances'][0][i-1]
    print(f"  [{i}] (距离 {distance:.3f}) {doc}")