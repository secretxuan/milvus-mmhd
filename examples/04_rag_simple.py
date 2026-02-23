"""
示例 4: 简单 RAG 实现

本示例展示完整的 RAG 流程：
- 检索: 从 Milvus 获取相关文档
- 增强: 构建带上下文的提示词
- 生成: 调用 NVIDIA LLM API 生成答案

这是本项目的核心示例，展示 RAG 的完整工作原理。

运行前请确保：
1. Milvus 服务正在运行
2. 已运行示例 2，数据已索引
3. 已在 .env 文件中设置 NVIDIA_API_KEY
"""

import sys
sys.path.insert(0, '..')

from src.config import validate_config, rag_config
from src.rag import RAGSystem
from src.embeddings import EmbeddingModel
from src.milvus_client import MilvusClient


def print_section(title: str):
    """打印分节标题"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def explain_rag_pipeline():
    """解释 RAG 流程"""
    print_section("RAG 工作流程")

    print("""
    RAG (Retrieval-Augmented Generation) 包含三个主要步骤：

    ┌─────────────────────────────────────────────────────────────┐
    │                      RAG 流程                                │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  1. 检索 (Retrieval)                                        │
    │     用户问题 → 向量化 → Milvus 搜索 → 相关文档片段          │
    │                                                             │
    │  2. 增强 (Augmentation)                                     │
    │     问题 + 检索到的文档 → 构建带上下文的提示词              │
    │                                                             │
    │  3. 生成 (Generation)                                       │
    │     提示词 → LLM → 答案                                     │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘

    关键点：
    - 检索到的文档为 LLM 提供了准确的事实依据
    - LLM 不需要"记住"所有信息，只需理解并组织答案
    - 知识库可以随时更新，比重新训练模型成本低得多
    """)


def example_1_step_by_step():
    """示例 1: 分步执行 RAG"""
    print_section("示例 1: 分步执行 RAG")

    # 初始化组件
    embedding_model = EmbeddingModel()
    milvus_client = MilvusClient("rag_docs", dimension=1024)
    milvus_client.connect()

    # 用户问题
    question = "Python 有哪些主要应用领域？"
    print(f"用户问题: {question}")
    print()

    # 步骤 1: 检索
    print("=" * 60)
    print("步骤 1: 检索相关文档")
    print("=" * 60)

    query_embedding = embedding_model.encode_query(question)
    results = milvus_client.search(query_embedding, top_k=3)

    print(f"\n找到 {len(results)} 个相关文档片段:\n")
    for i, doc in enumerate(results, 1):
        print(f"[{i}] {doc['text'][:150]}...")
        print(f"    来源: {doc['source']}")
        print(f"    相似度: {doc['score']:.4f}\n")

    # 步骤 2: 构建提示词
    print("=" * 60)
    print("步骤 2: 构建 RAG 提示词")
    print("=" * 60)

    from src.llm import RAGPromptBuilder
    prompt_builder = RAGPromptBuilder()

    prompt = prompt_builder.build(question, results)

    print("\n构建的提示词:")
    print("-" * 60)
    print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
    print("-" * 60)

    # 步骤 3: LLM 生成
    print("\n" + "=" * 60)
    print("步骤 3: LLM 生成答案")
    print("=" * 60)

    from src.llm import LLMClient
    llm_client = LLMClient()

    messages = prompt_builder.build_messages(question, results)
    answer = llm_client.chat(messages)

    print(f"\n生成的答案:\n{answer}")

    milvus_client.disconnect()


def example_2_using_rag_system():
    """示例 2: 使用 RAGSystem 类"""
    print_section("示例 2: 使用 RAGSystem 一站式处理")

    # 创建 RAG 系统
    rag = RAGSystem("rag_docs")
    rag.connect()

    # 检查是否有数据
    if rag.count_documents() == 0:
        print("❌ Collection 为空，请先运行示例 2 (02_document_ingestion.py)")
        return

    # 测试问题
    test_questions = [
        "什么是 RAG？",
        "机器学习有哪些类型？",
        "Python 有什么特点？",
    ]

    for question in test_questions:
        print("\n" + "=" * 60)
        print(f"问题: {question}")
        print("=" * 60)

        answer = rag.query(question, top_k=3)

        print(f"\n答案: {answer}")

    rag.disconnect()


def example_3_interactive_qa():
    """示例 3: 交互式问答"""
    print_section("示例 3: 交互式问答")

    print("输入问题，输入 'quit' 退出\n")

    rag = RAGSystem("rag_docs")
    rag.connect()

    if rag.count_documents() == 0:
        print("❌ Collection 为空，请先运行示例 2")
        return

    while True:
        try:
            question = input("\n请输入问题: ").strip()

            if question.lower() in ['quit', 'exit', 'q', '退出']:
                print("再见！")
                break

            if not question:
                continue

            answer = rag.query(question, top_k=3)

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"出错: {e}")

    rag.disconnect()


def example_4_rag_with_details():
    """示例 4: 获取详细信息"""
    print_section("示例 4: 获取详细信息")

    rag = RAGSystem("rag_docs")
    rag.connect()

    question = "什么是向量数据库？"

    result = rag.query_with_details(question, top_k=3)

    print(f"\n问题: {result['question']}")
    print(f"\n答案: {result['answer']}")

    print("\n检索到的文档:")
    for i, doc in enumerate(result['retrieved_docs'], 1):
        print(f"\n{i}. {doc['text'][:100]}...")
        print(f"   相似度: {doc['score']:.4f}")

    print(f"\n耗时统计:")
    print(f"  检索时间: {result['times']['retrieve']:.2f} 秒")
    print(f"  生成时间: {result['times']['generate']:.2f} 秒")
    print(f"  总时间: {result['times']['total']:.2f} 秒")

    rag.disconnect()


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("  Milvus RAG 实操 - 示例 4: 简单 RAG 实现")
    print("=" * 60)

    try:
        # 验证配置
        if not validate_config():
            print("\n❌ 配置验证失败，请检查 .env 文件")
            return

        # 理论知识
        explain_rag_pipeline()

        # 示例选择
        print("\n请选择要运行的示例:")
        print("  1. 分步执行 RAG (理解原理)")
        print("  2. 使用 RAGSystem 类 (推荐)")
        print("  3. 交互式问答")
        print("  4. 获取详细信息")
        print("  5. 运行所有示例")

        choice = input("\n请输入选项 (1-5): ").strip()

        if choice == "1":
            example_1_step_by_step()
        elif choice == "2":
            example_2_using_rag_system()
        elif choice == "3":
            example_3_interactive_qa()
        elif choice == "4":
            example_4_rag_with_details()
        elif choice == "5":
            example_1_step_by_step()
            example_2_using_rag_system()
            example_4_rag_with_details()
        else:
            print("无效选项，运行示例 2")
            example_2_using_rag_system()

        print("\n" + "=" * 60)
        print("✓ 示例执行完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
