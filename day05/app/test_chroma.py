import chromadb

# 1.初始化Charoma客户端
client = chromadb.Client()

# 2.创建集合
collection = client.create_collection("my_collection")

# 3.向集合中添加数据
collection.add(
    documents=["苹果是一种水果", "香蕉也是一种水果", "汽车是交通工具"],
    metadatas=[{"category": "水果"}, {"category": "水果"}, {"category": "交通工具"}],
    ids=["1", "2", "3"]
)

# 4.查询集合
results = collection.query(
    query_texts=["水果"],
    n_results=2
)

print(results)