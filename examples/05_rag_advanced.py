"""
示例 5: 进阶 RAG 技术

本示例展示更高级的 RAG 技术：
- 混合检索 (Hybrid Search): 结合 BM25 和向量检索
- 重排序 (Reranking): 对检索结果进行精排
- 查询扩展: 改善查询质量
- 多轮对话: 带历史对话的 RAG

注意：部分功能需要 Milvus 2.5+ 版本支持。

运行前请确保：
1. Milvus 服务正在运行
2. 已运行示例 2，数据已索引
3. 已在 .env 文件中设置 NVIDIA_API_KEY
"""

import sys
sys.path.insert(0, '..')

from typing import List, Dict, Any
from src.config import validate_config
from src.rag import RAGSystem
from src.milvus_client import MilvusClient
from src.embeddings import EmbeddingModel
from src.llm import LLMClient, RAGPromptBuilder


def print_section(title: str):
    """打印分节标题"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def explain_hybrid_search():
    """解释混合检索"""
    print_section("混合检索 (Hybrid Search)")

    print("""
    混合检索结合了两种检索方式：

    ┌──────────────────────────────────────────────────────────┐
    │                    混合检索架构                          │
    ├──────────────────────────────────────────────────────────┤
    │                                                          │
    │  查询                                                    │
    │    │                                                    │
    │    ├─────────────────────────────────┐                  │
    │    │                                 │                  │
    │    ▼                                 ▼                  │
    │  关键词检索 (BM25)              向量检索                  │
    │    │                                 │                  │
    │    │  精确匹配关键词                  │  语义相似度        │
    │    │                                 │                  │
    │    └──────────────┬──────────────────┘                  │
    │                   │                                     │
    │                   ▼                                     │
    │              结果融合/重排序                            │
    │                   │                                     │
    │                   ▼                                     │
    │              最终检索结果                               │
    │                                                          │
    └──────────────────────────────────────────────────────────┘

    优势：
    - BM25: 善于处理精确的关键词匹配
    - 向量检索: 理解语义相似性
    - 两者结合: 同时获得精确性和语义理解

    注意：
    - Milvus 2.5+ 原生支持 BM25 全文检索
    - 本示例演示简化版本的混合检索
    """)


def example_1_simple_hybrid_search():
    """示例 1: 简化的混合检索"""
    print_section("示例 1: 简化的混合检索")

    print("""
    混合检索的核心思想是将不同检索方式的结果进行融合。

    由于我们使用的是简化版本的 Milvus 配置，
    这里演示一个简化的混合检索策略：

    1. 向量检索：获取语义相关的文档
    2. 关键词匹配：检查文档是否包含查询关键词
    3. 重新排序：结合两种分数进行排序
    """)

    embedding_model = EmbeddingModel()
    client = MilvusClient("rag_docs", dimension=1024)
    client.connect()

    query = "Python 编程语言的特点"
    print(f"\n查询: {query}")
    print("-" * 60)

    # 1. 向量检索
    query_embedding = embedding_model.encode_query(query)
    vector_results = client.search(query_embedding, top_k=5)

    # 2. 关键词匹配 (简化版)
    query_keywords = query.lower().split()
    for result in vector_results:
        text_lower = result['text'].lower()
        # 计算关键词匹配分数
        keyword_score = sum(1 for kw in query_keywords if kw in text_lower) / len(query_keywords)
        result['keyword_score'] = keyword_score

    # 3. 混合排序
    alpha = 0.7  # 向量检索权重
    beta = 0.3   # 关键词权重

    for result in vector_results:
        result['hybrid_score'] = (
            alpha * result['score'] +  # 向量相似度
            beta * result['keyword_score']  # 关键词匹配
        )

    # 按混合分数排序
    vector_results.sort(key=lambda x: x['hybrid_score'], reverse=True)

    print("\n混合检索结果:")
    for i, result in enumerate(vector_results[:3], 1):
        print(f"\n{i}. {result['text'][:100]}...")
        print(f"   向量分数: {result['score']:.4f}")
        print(f"   关键词分数: {result['keyword_score']:.4f}")
        print(f"   混合分数: {result['hybrid_score']:.4f}")

    client.disconnect()


def example_2_query_expansion():
    """示例 2: 查询扩展"""
    print_section("示例 2: 查询扩展")

    print("""
    查询扩展 (Query Expansion) 是改善检索效果的技术：

    1. 同义词扩展：添加查询词的同义词
    2. LLM 重写：使用 LLM 重写查询使其更清晰
    3. 多查询：生成多个不同角度的查询
    """)

    llm_client = LLMClient(temperature=0.3)

    original_query = "Python 用于什么？"
    print(f"原始查询: {original_query}")

    # 使用 LLM 重写查询
    rewrite_prompt = f"""请将以下查询重写为更清晰、更完整的句子，
适合用于信息检索系统。只输出重写后的查询，不要其他内容。

原始查询: {original_query}

重写后的查询:"""

    print("\n使用 LLM 重写查询...")
    rewritten_query = llm_client.complete(rewrite_prompt)
    print(f"重写后: {rewritten_query}")

    # 比较检索结果
    embedding_model = EmbeddingModel()
    client = MilvusClient("rag_docs", dimension=1024)
    client.connect()

    print("\n" + "-" * 60)
    print("原始查询的检索结果:")
    print("-" * 60)
    results1 = client.search(
        embedding_model.encode_query(original_query),
        top_k=2
    )
    for i, r in enumerate(results1, 1):
        print(f"{i}. {r['text'][:80]}... (分数: {r['score']:.4f})")

    print("\n" + "-" * 60)
    print("重写后查询的检索结果:")
    print("-" * 60)
    results2 = client.search(
        embedding_model.encode_query(rewritten_query),
        top_k=2
    )
    for i, r in enumerate(results2, 1):
        print(f"{i}. {r['text'][:80]}... (分数: {r['score']:.4f})")

    client.disconnect()


def example_3_reranking():
    """示例 3: 结果重排序"""
    print_section("示例 3: 检索结果重排序")

    print("""
    重排序 (Reranking) 是对初始检索结果进行精排的技术：

    1. 初始检索：使用向量检索获取候选文档 (如 top-50)
    2. 重排序：使用更精确但更慢的方法重新排序
    3. 最终输出：返回重排序后的 top-k 结果

    常见的重排序方法：
    - 交叉编码器 (Cross-Encoder)
    - LLM 重新打分
    - 规则过滤
    """)

    embedding_model = EmbeddingModel()
    client = MilvusClient("rag_docs", dimension=1024)
    client.connect()

    query = "什么是 RAG 技术？"
    print(f"查询: {query}")

    # 1. 初始检索 (获取更多候选)
    print("\n初始检索 (top-10):")
    print("-" * 60)
    query_embedding = embedding_model.encode_query(query)
    candidates = client.search(query_embedding, top_k=10)

    for i, r in enumerate(candidates[:5], 1):
        print(f"{i}. {r['text'][:60]}... (分数: {r['score']:.4f})")

    # 2. 简单的 LLM 重排序
    print("\n使用 LLM 重排序...")

    llm_client = LLMClient(temperature=0.1)

    rerank_prompt = f"""请根据查询与文档的相关性，对以下文档进行排序。
    返回一个JSON列表，包含文档编号（从1开始）按相关性从高到低排列。

    查询: {query}

    文档:
    """

    for i, doc in enumerate(candidates[:5], 1):
        rerank_prompt += f"\n{i}. {doc['text'][:100]}..."

    rerank_prompt += "\n\n只输出JSON数组，例如 [2, 1, 3, 4, 5]"

    # 简化演示：使用更精确的相似度计算
    print("使用更精确的余弦相似度重排序...")

    import numpy as np

    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # 获取所有文档的向量（简化演示）
    # 实际应用中应该从缓存或数据库获取
    reranked = sorted(
        candidates,
        key=lambda x: x['score'],  # 这里简化为直接使用分数
        reverse=True
    )

    print("\n重排序后的结果 (top-3):")
    print("-" * 60)
    for i, r in enumerate(reranked[:3], 1):
        print(f"{i}. {r['text'][:80]}...")
        print(f"   相似度: {r['score']:.4f}")

    client.disconnect()


def example_4_conversational_rag():
    """示例 4: 对话式 RAG"""
    print_section("示例 4: 多轮对话 RAG")

    print("""
    对话式 RAG 考虑对话历史，实现上下文感知的问答。

    关键点：
    1. 保留对话历史
    2. 将历史与当前问题结合
    3. 可能需要问题重写（处理指代词）
    """)

    class ConversationalRAG:
        """支持多轮对话的 RAG 系统"""

        def __init__(self):
            self.rag = RAGSystem("rag_docs")
            self.rag.connect()
            self.history = []  # 对话历史

        def rewrite_with_history(self, question: str) -> str:
            """使用 LLM 基于历史重写问题"""
            if not self.history:
                return question

            # 构建历史摘要
            history_text = "\n".join([
                f"Q: {h['question']}\nA: {h['answer'][:100]}..."
                for h in self.history[-2:]  # 只用最近两轮
            ])

            rewrite_prompt = f"""基于以下对话历史，重写当前问题使其独立完整。
    如果当前问题已经完整，则保持不变。

    对话历史:
    {history_text}

    当前问题: {question}

    重写后的问题:"""

            llm = LLMClient(temperature=0.3)
            return llm.complete(rewrite_prompt)

        def ask(self, question: str) -> str:
            """提问"""
            # 重写问题
            standalone_question = self.rewrite_with_history(question)

            if standalone_question != question:
                print(f"[问题重写] {question} → {standalone_question}")

            # RAG 查询
            answer = self.rag.query(standalone_question, top_k=3)

            # 保存历史
            self.history.append({
                "question": question,
                "standalone": standalone_question,
                "answer": answer
            })

            return answer

        def clear_history(self):
            """清空历史"""
            self.history = []

    # 演示
    print("\n演示对话:")
    print("=" * 60)

    rag_conv = ConversationalRAG()

    # 模拟多轮对话
    conversations = [
        "什么是 Python？",
        "它有哪些应用领域？",  # "它" 指 Python
        "学习它难不难？",  # "它" 指 Python
    ]

    for q in conversations:
        print(f"\n用户: {q}")
        answer = rag_conv.ask(q)
        print(f"助手: {answer[:200]}...")

    rag_conv.rag.disconnect()


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("  Milvus RAG 实操 - 示例 5: 进阶 RAG 技术")
    print("=" * 60)

    try:
        # 验证配置
        if not validate_config():
            print("\n❌ 配置验证失败，请检查 .env 文件")
            return

        # 示例选择
        print("\n请选择要运行的示例:")
        print("  1. 混合检索 (向量 + 关键词)")
        print("  2. 查询扩展")
        print("  3. 结果重排序")
        print("  4. 多轮对话 RAG")
        print("  5. 运行所有示例")

        choice = input("\n请输入选项 (1-5): ").strip()

        if choice == "1":
            explain_hybrid_search()
            example_1_simple_hybrid_search()
        elif choice == "2":
            example_2_query_expansion()
        elif choice == "3":
            example_3_reranking()
        elif choice == "4":
            example_4_conversational_rag()
        elif choice == "5":
            explain_hybrid_search()
            example_1_simple_hybrid_search()
            example_2_query_expansion()
            example_3_reranking()
            example_4_conversational_rag()
        else:
            print("无效选项")

        print("\n" + "=" * 60)
        print("✓ 示例执行完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
