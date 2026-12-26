import chromadb
from chromadb.utils import embedding_functions
from config import config


# 使用 BGE 模型进行向量化
bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=config.EMBEDDING_MODEL
)

# 1. 创建客户端  用于测试
client = chromadb.PersistentClient(path="./chroma_db_test")

print("=" * 70)
print("1. 创建集合")
print("=" * 70)
try:
    collection = client.create_collection(
        name="knowledge",
        embedding_function=bge_embedding
    )
    print(f"✅ 创建成功：{collection.name}")
except Exception as e:
    print(f"❌ 创建失败（可能已存在）：{e}")

print("\n" + "=" * 70)
print("2. 获取已有集合")
print("=" * 70)
try:
    collection = client.get_collection(
        name="knowledge",
        embedding_function=bge_embedding
    )
    print(f"✅ 获取成功：{collection.name}")
except Exception as e:
    print(f"❌ 获取失败：{e}")

print("\n" + "=" * 70)
print("3. 创建或获取（推荐）")
print("=" * 70)
collection = client.get_or_create_collection(
    name="knowledge",
    embedding_function=bge_embedding
)
print(f"✅ 就绪：{collection.name}，当前 {collection.count()} 条")

# 添加一些数据，方便后续查看
collection.add(
    documents=["测试文档1", "测试文档2"],
    ids=["1", "2"]
)
print(f"   添加2条测试数据")

print("\n" + "=" * 70)
print("4. 列出所有集合")
print("=" * 70)
collections = client.list_collections()
print(f"当前共有 {len(collections)} 个集合：")
for col in collections:
    print(f"  - {col.name}（{col.count()} 条）")

# print("\n" + "=" * 70)
# print("5. 删除集合")
# print("=" * 70)
# try:
#     client.delete_collection(name="knowledge")
#     print(f"✅ 已删除集合：knowledge")
# except Exception as e:
#     print(f"❌ 删除失败：{e}")

# 再次列出，确认删除
# print("\n删除后再列出：")
# collections = client.list_collections()
# print(f"当前共有 {len(collections)} 个集合")
# for col in collections:
#     print(f"  - {col.name}")