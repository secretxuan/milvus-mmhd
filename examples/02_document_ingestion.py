"""
示例 2: 文档处理与存储

本示例展示如何：
- 加载本地文档
- 将文档分割成块
- 使用 NVIDIA NIM API 生成向量嵌入
- 将向量存储到 Milvus

运行前请确保：
1. Milvus 服务正在运行
2. 已在 .env 文件中设置 NVIDIA_API_KEY
3. data/sample_docs/ 目录下有示例文档
"""

import sys
sys.path.insert(0, '..')

from pathlib import Path
from src.config import validate_config
from src.milvus_client import MilvusClient
from src.embeddings import EmbeddingModel, EmbeddingCache
from src.chunker import DocumentChunker


def print_section(title: str):
    """打印分节标题"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def load_documents(data_dir: str = "../data/sample_docs") -> list:
    """
    加载文档目录中的所有文本文件

    Args:
        data_dir: 文档目录路径

    Returns:
        list: 文档列表，每个文档包含 text 和 source
    """
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"❌ 目录不存在: {data_dir}")
        return []

    documents = []
    for file_path in data_path.glob("*.txt"):
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
            if text.strip():
                documents.append({
                    "text": text,
                    "source": file_path.name
                })

    print(f"✓ 加载了 {len(documents)} 个文档")
    return documents


def example_1_chunking(documents: list):
    """示例 1: 文档分块"""
    print_section("示例 1: 文档分块")

    chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)

    all_chunks = chunker.chunk_documents(documents)

    print(f"✓ 原始文档数: {len(documents)}")
    print(f"✓ 分割后块数: {len(all_chunks)}")

    # 显示前几个块
    print("\n前 3 个块的内容预览:")
    print("-" * 60)
    for i, chunk in enumerate(all_chunks[:3], 1):
        print(f"\n块 {i}:")
        print(f"  来源: {chunk['source']}")
        print(f"  索引: {chunk['chunk_index']}")
        print(f"  长度: {len(chunk['text'])} 字符")
        print(f"  内容: {chunk['text'][:100]}...")

    return all_chunks


def example_2_generate_embeddings(chunks: list):
    """示例 2: 生成向量嵌入"""
    print_section("示例 2: 生成向量嵌入 (调用 NVIDIA NIM API)")

    # 创建嵌入模型
    embedding_model = EmbeddingModel()

    # 测试单个文本编码
    print("测试单个文本编码...")
    test_text = "这是一个测试文本"
    test_embedding = embedding_model.encode_query(test_text)
    print(f"✓ 向量维度: {len(test_embedding)}")
    print(f"✓ 向量前 5 个值: {[f'{x:.4f}' for x in test_embedding[:5]]}")

    # 批量编码所有块
    print(f"\n批量编码 {len(chunks)} 个文本块...")
    chunk_texts = [chunk['text'] for chunk in chunks]

    embeddings = embedding_model.batch_encode(
        chunk_texts,
        batch_size=16,
        show_progress=True
    )

    print(f"\n✓ 生成完成，共 {len(embeddings)} 个向量")
    print(f"✓ 每个向量维度: {len(embeddings[0])}")

    return embeddings


def example_3_store_to_milvus(chunks: list, embeddings: list):
    """示例 3: 存储到 Milvus"""
    print_section("示例 3: 存储到 Milvus")

    # 创建 Milvus 客户端
    client = MilvusClient("rag_docs", dimension=1024)
    client.connect()

    # 创建 Collection
    client.create_collection(drop_existing=True)

    # 准备数据
    chunk_texts = [chunk['text'] for chunk in chunks]
    sources = [f"{chunk['source']}#chunk-{chunk['chunk_index']}" for chunk in chunks]

    # 插入数据
    client.insert(chunk_texts, embeddings, source="mixed")

    # 显示统计
    count = client.count()
    print(f"✓ Milvus Collection 中的记录数: {count}")

    # 验证：搜索测试
    print("\n验证搜索功能:")
    print("-" * 60)
    query_text = "什么是 Python？"
    query_embedding = embeddings[0]  # 使用第一个向量

    results = client.search(query_embedding, top_k=3)

    print(f"查询: {query_text}")
    print(f"\n最相关的 3 个结果:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['text'][:80]}...")
        print(f"   来源: {result['source']}")
        print(f"   相似度: {result['score']:.4f}")

    return client


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("  Milvus RAG 实操 - 示例 2: 文档处理与存储")
    print("=" * 60)

    try:
        # 验证配置
        if not validate_config():
            print("\n❌ 配置验证失败，请检查 .env 文件")
            return

        # 加载文档
        print_section("步骤 1: 加载文档")
        documents = load_documents()
        if not documents:
            print("❌ 没有找到文档")
            return

        # 分块
        chunks = example_1_chunking(documents)

        # 生成嵌入
        embeddings = example_2_generate_embeddings(chunks)

        # 存储到 Milvus
        client = example_3_store_to_milvus(chunks, embeddings)

        print("\n" + "=" * 60)
        print("✓ 文档索引完成！")
        print("=" * 60)

        client.disconnect()

    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
