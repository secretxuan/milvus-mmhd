"""
示例 3: 向量检索

本示例展示：
- 将问题转换为向量
- 在 Milvus 中执行相似度搜索
- 理解不同的相似度计算方法
- 使用元数据过滤

运行前请确保：
1. Milvus 服务正在运行
2. 已运行示例 2，数据已索引
3. 已在 .env 文件中设置 NVIDIA_API_KEY
"""

import sys
sys.path.insert(0, '..')

import numpy as np
from src.config import validate_config
from src.milvus_client import MilvusClient
from src.embeddings import EmbeddingModel


def print_section(title: str):
    """打印分节标题"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def explain_similarity_metrics():
    """解释相似度计算方法"""
    print_section("向量相似度计算方法")

    print("向量数据库使用不同的距离/相似度度量来计算向量之间的相似程度：\n")

    metrics = [
        {
            "name": "余弦相似度 (COSINE)",
            "description": "计算两个向量夹角的余弦值",
            "formula": "cos(θ) = (A·B) / (||A|| × ||B||)",
            "range": "[-1, 1]，值越大越相似",
            "usage": "最常用，不考虑向量长度"
        },
        {
            "name": "欧氏距离 (L2)",
            "description": "计算两个向量之间的直线距离",
            "formula": "distance = sqrt(Σ(Ai - Bi)²)",
            "range": "[0, ∞)，值越小越相似",
            "usage": "考虑向量的绝对位置"
        },
        {
            "name": "内积 (IP)",
            "description": "计算两个向量的点积",
            "formula": "IP = A·B = Σ(Ai × Bi)",
            "range": "(-∞, ∞)，值越大越相似",
            "usage": "对于归一化向量等价于余弦相似度"
        }
    ]

    for m in metrics:
        print(f"【{m['name']}】")
        print(f"  描述: {m['description']}")
        print(f"  公式: {m['formula']}")
        print(f"  范围: {m['range']}")
        print(f"  用途: {m['usage']}")
        print()


def example_1_basic_search():
    """示例 1: 基础向量搜索"""
    print_section("示例 1: 基础向量搜索")

    # 初始化
    embedding_model = EmbeddingModel()
    client = MilvusClient("rag_docs", dimension=1024)
    client.connect()

    # 检查 Collection 是否存在
    if client.count() == 0:
        print("❌ Collection 为空，请先运行示例 2 (02_document_ingestion.py)")
        return

    print(f"✓ Collection 中有 {client.count()} 条记录\n")

    # 测试查询
    test_queries = [
        "Python 有什么特点？",
        "什么是机器学习？",
        "RAG 是如何工作的？",
    ]

    for query in test_queries:
        print(f"\n查询: {query}")
        print("-" * 60)

        # 生成查询向量
        query_embedding = embedding_model.encode_query(query)

        # 搜索
        results = client.search(query_embedding, top_k=3)

        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['text'][:100]}...")
            print(f"   来源: {result['source']}")
            print(f"   相似度分数: {result['score']:.4f}")

    return client


def example_2_compare_embeddings():
    """示例 2: 比较不同的查询向量"""
    print_section("示例 2: 比较不同查询的向量表示")

    embedding_model = EmbeddingModel()

    queries = [
        "什么是 Python",
        "Python 编程语言",
        "Java 是什么",
    ]

    print("生成查询向量...\n")
    embeddings = [embedding_model.encode_query(q) for q in queries]

    # 计算向量之间的相似度
    print("向量之间的余弦相似度矩阵:")
    print("-" * 60)
    print("       ", end="")
    for i, q in enumerate(queries):
        print(f"  Q{i+1}   ", end="")
    print()

    for i in range(len(embeddings)):
        print(f"Q{i+1}", end="    ")
        for j in range(len(embeddings)):
            if i == j:
                sim = 1.0
            else:
                # 计算余弦相似度
                vec1 = np.array(embeddings[i])
                vec2 = np.array(embeddings[j])
                sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            print(f" {sim:5.3f} ", end="        ")
        print()

    print("\n说明: 相似度越接近 1，表示两个查询的语义越相似")


def example_3_filter_search():
    """示例 3: 带过滤的搜索"""
    print_section("示例 3: 使用元数据过滤")

    client = MilvusClient("rag_docs", dimension=1024)

    print("当前搜索支持的过滤条件是基于 source 字段")
    print("例如：只搜索特定来源的文档\n")

    embedding_model = EmbeddingModel()
    query = "Python"
    query_embedding = embedding_model.encode_query(query)

    # 注意：当前 MilvusClient 简化版本中 source 是字符串格式
    # 实际使用时可以通过修改数据结构支持更多过滤
    print("提示: 要实现更复杂的过滤，可以在 Schema 中添加更多字段")
    print("例如：category（类别）、timestamp（时间）、author（作者）等")


def example_4_search_tuning():
    """示例 4: 搜索参数调优"""
    print_section("示例 4: 搜索参数调优")

    print("主要搜索参数：\n")
    params = [
        ("top_k", "返回结果的数量",
         "增加可以获取更多相关文档，但会增加 LLM 的上下文长度和延迟"),
        ("metric_type", "相似度度量方式",
         "COSINE/L2/IP，根据索引类型选择"),
        ("search_params", "索引特定参数",
         "如 IVF 的 nprobe，HNSW 的 ef 等"),
    ]

    for name, desc, detail in params:
        print(f"【{name}】")
        print(f"  描述: {desc}")
        print(f"  说明: {detail}")
        print()


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("  Milvus RAG 实操 - 示例 3: 向量检索")
    print("=" * 60)

    try:
        # 验证配置
        if not validate_config():
            print("\n❌ 配置验证失败，请检查 .env 文件")
            return

        # 理论知识
        explain_similarity_metrics()

        # 示例 1: 基础搜索
        client = example_1_basic_search()

        if client:
            # 示例 2: 比较向量
            example_2_compare_embeddings()

            # 示例 3: 过滤搜索
            example_3_filter_search()

            # 示例 4: 参数调优
            example_4_search_tuning()

            print("\n" + "=" * 60)
            print("✓ 所有示例执行完成！")
            print("=" * 60)

            client.disconnect()

    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
