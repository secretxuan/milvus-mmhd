"""
示例 1: Milvus 基础操作

本示例展示如何使用 PyMilvus 进行基础操作：
- 连接到 Milvus 服务
- 创建 Collection
- 插入数据
- 向量搜索
- 删除数据

运行前请确保：
1. Milvus 服务正在运行 (docker-compose up)
2. 已安装依赖: pip install -r requirements.txt
"""

import sys
sys.path.insert(0, '..')

from src.milvus_client import MilvusClient


def print_section(title: str):
    """打印分节标题"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def example_1_create_and_insert():
    """示例 1: 创建 Collection 并插入数据"""
    print_section("示例 1: 创建 Collection 并插入数据")

    # 创建客户端
    client = MilvusClient("demo_collection", dimension=1024)

    # 连接 Milvus
    client.connect()

    # 创建 Collection（删除已存在的）
    client.create_collection(drop_existing=True)

    # 准备测试数据
    # 在实际应用中，这些向量应该是通过嵌入模型生成的
    # 这里为了演示，使用简单的模拟向量
    texts = [
        "Python 是一种高级编程语言",
        "机器学习是人工智能的分支",
        "向量数据库用于存储和检索向量",
        "RAG 结合检索和生成技术",
        "Docker 是容器化平台",
    ]

    # 生成模拟向量 (1024 维)
    # 实际应用中应该使用 embeddings.py 中的 EmbeddingModel
    import numpy as np
    np.random.seed(42)  # 固定随机种子
    embeddings = [np.random.rand(1024).tolist() for _ in range(len(texts))]

    # 插入数据
    client.insert(texts, embeddings, source="example")

    # 显示统计信息
    print(f"✓ Collection 中的记录数: {client.count()}")

    return client


def example_2_vector_search(client: MilvusClient):
    """示例 2: 向量搜索"""
    print_section("示例 2: 向量搜索")

    # 使用第一个文本的向量作为查询向量
    import numpy as np
    np.random.seed(42)
    query_vector = np.random.rand(1024).tolist()

    # 执行搜索
    results = client.search(query_vector, top_k=3)

    print("搜索结果 (按相似度排序):")
    print("-" * 60)
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['text']}")
        print(f"   来源: {result['source']}")
        print(f"   相似度分数: {result['score']:.4f}")
        print()


def example_3_schema_info():
    """示例 3: 查看 Collection 结构信息"""
    print_section("示例 3: Collection 结构信息")

    from pymilvus import connections, Collection, utility

    connections.connect(host="localhost", port="19530")

    if utility.has_collection("demo_collection"):
        collection = Collection("demo_collection")

        print("Collection Schema:")
        print("-" * 60)
        schema = collection.schema
        for field in schema.fields:
            print(f"  字段名: {field.name}")
            print(f"  类型: {field.dtype}")
            print(f"  是否主键: {field.is_primary}")
            if hasattr(field, 'params'):
                print(f"  参数: {field.params}")
            print()

        # 索引信息
        print("\n索引信息:")
        print("-" * 60)
        indexes = collection.indexes
        for idx in indexes:
            print(f"  字段: {idx.field_name}")
            print(f"  索引类型: {idx.type_name}")
            print(f"  索引参数: {idx.params}")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("  Milvus RAG 实操 - 示例 1: Milvus 基础操作")
    print("=" * 60)

    try:
        # 示例 1: 创建并插入
        client = example_1_create_and_insert()

        # 示例 2: 搜索
        example_2_vector_search(client)

        # 示例 3: 结构信息
        example_3_schema_info()

        print("\n" + "=" * 60)
        print("✓ 所有示例执行完成！")
        print("=" * 60)

        # 清理
        client.disconnect()

    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        print("\n请检查：")
        print("  1. Milvus 服务是否运行 (docker-compose up)")
        print("  2. 是否已安装依赖 (pip install -r requirements.txt)")


if __name__ == "__main__":
    main()
