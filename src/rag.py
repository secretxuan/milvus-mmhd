"""
RAG 核心模块

整合 Milvus 客户端、嵌入模型、文档分块和 LLM，
实现完整的检索增强生成流程。
"""

from typing import List, Dict, Any, Optional
import time

from .config import milvus_config, nvidia_config, rag_config
from .milvus_client import MilvusClient
from .embeddings import EmbeddingModel, EmbeddingCache
from .llm import LLMClient, RAGPromptBuilder
from .chunker import DocumentChunker


class RAGSystem:
    """
    RAG 系统

    完整的检索增强生成系统，支持：
    - 文档处理与存储
    - 语义检索
    - 问答生成
    """

    def __init__(
        self,
        collection_name: str = "rag_documents",
        dimension: int = 1024,
        use_cache: bool = True,
    ):
        """
        初始化 RAG 系统

        Args:
            collection_name: Milvus 集合名称
            dimension: 向量维度
            use_cache: 是否使用嵌入缓存
        """
        self.collection_name = collection_name
        self.dimension = dimension

        # 初始化各组件
        self.milvus_client = MilvusClient(collection_name, dimension)
        self.embedding_model = EmbeddingModel()
        self.llm_client = LLMClient()
        self.prompt_builder = RAGPromptBuilder()

        # 嵌入缓存
        if use_cache:
            self.embedding_model = EmbeddingCache(self.embedding_model)

        # 文档分块器
        self.chunker = DocumentChunker()

        self._connected = False

    def connect(self) -> bool:
        """连接到 Milvus"""
        if not self._connected:
            self._connected = self.milvus_client.connect()
        return self._connected

    def disconnect(self):
        """断开连接"""
        if self._connected:
            self.milvus_client.disconnect()
            self._connected = False

    def create_collection(self, drop_existing: bool = False):
        """
        创建 Milvus 集合

        Args:
            drop_existing: 是否删除已存在的集合
        """
        if not self._connected:
            self.connect()
        self.milvus_client.create_collection(drop_existing=drop_existing)

    def index_documents(
        self,
        documents: List[Dict[str, str]],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> int:
        """
        索引文档到 Milvus

        Args:
            documents: 文档列表，每个文档包含 text 和 source
            batch_size: 批处理大小
            show_progress: 是否显示进度

        Returns:
            int: 索引的分块数量
        """
        if not self._connected:
            self.connect()

        # 1. 文档分块
        print(f"\n📄 处理 {len(documents)} 个文档...")
        all_chunks = self.chunker.chunk_documents(documents)
        print(f"✓ 分割成 {len(all_chunks)} 个块")

        # 2. 生成嵌入
        print(f"\n🔄 生成向量嵌入 (使用 {nvidia_config.embedding_model})...")
        chunk_texts = [chunk["text"] for chunk in all_chunks]

        if isinstance(self.embedding_model, EmbeddingCache):
            # 带缓存的批量编码
            embeddings = self.embedding_model.encode_batch(
                chunk_texts,
                batch_size=batch_size,
                show_progress=show_progress,
            )
        else:
            embeddings = self.embedding_model.batch_encode(
                chunk_texts,
                batch_size=batch_size,
                show_progress=show_progress,
            )

        # 3. 插入 Milvus
        print(f"\n💾 插入数据到 Milvus...")
        for chunk in all_chunks:
            source = f"{chunk['source']}#chunk-{chunk['chunk_index']}"

        # 按来源批量插入
        sources = [f"{chunk['source']}#chunk-{chunk['chunk_index']}" for chunk in all_chunks]
        self.milvus_client.insert(chunk_texts, embeddings, source="mixed")

        print(f"\n✓ 索引完成！共 {len(all_chunks)} 个块")
        return len(all_chunks)

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回最相关的 K 个结果

        Returns:
            List[Dict]: 检索结果
        """
        if not self._connected:
            self.connect()

        top_k = top_k or rag_config.top_k

        # 1. 生成查询向量
        query_embedding = self.embedding_model.encode(query, input_type="query")

        # 2. Milvus 搜索
        results = self.milvus_client.search(query_embedding, top_k=top_k)

        return results

    def query(
        self,
        question: str,
        top_k: int = None,
        include_sources: bool = True,
        stream: bool = False,
    ) -> str:
        """
        RAG 问答

        Args:
            question: 用户问题
            top_k: 检索结果数量
            include_sources: 是否在回复中包含来源信息
            stream: 是否流式输出

        Returns:
            str: 生成的回答
        """
        top_k = top_k or rag_config.top_k

        # 1. 检索相关文档
        print(f"\n🔍 检索相关文档...")
        results = self.retrieve(question, top_k=top_k)

        if not results:
            return "抱歉，没有找到相关的文档信息。"

        print(f"✓ 找到 {len(results)} 个相关片段")

        # 2. 构建 RAG 提示词
        print(f"\n📝 构建 RAG 提示词...")
        messages = self.prompt_builder.build_messages(
            question,
            results,
            include_sources=include_sources,
        )

        # 3. LLM 生成
        print(f"\n🤖 LLM 生成回答...")
        start_time = time.time()

        if stream:
            print("\n回答: ", end="", flush=True)
            response_chunks = []
            for chunk in self.llm_client.chat_stream(messages):
                print(chunk, end="", flush=True)
                response_chunks.append(chunk)
            print()  # 换行
            response = "".join(response_chunks)
        else:
            response = self.llm_client.chat(messages)
            print(f"\n回答: {response}")

        elapsed = time.time() - start_time
        print(f"\n⏱️  耗时: {elapsed:.2f} 秒")

        return response

    def query_with_details(
        self,
        question: str,
        top_k: int = None,
    ) -> Dict[str, Any]:
        """
        带详细信息的 RAG 问答

        Args:
            question: 用户问题
            top_k: 检索结果数量

        Returns:
            Dict: 包含检索结果、回答、耗时等详细信息
        """
        top_k = top_k or rag_config.top_k

        start_time = time.time()

        # 检索
        retrieve_start = time.time()
        results = self.retrieve(question, top_k=top_k)
        retrieve_time = time.time() - retrieve_start

        # 生成
        generate_start = time.time()
        messages = self.prompt_builder.build_messages(question, results)
        response = self.llm_client.chat(messages)
        generate_time = time.time() - generate_start

        total_time = time.time() - start_time

        return {
            "question": question,
            "answer": response,
            "retrieved_docs": results,
            "times": {
                "retrieve": retrieve_time,
                "generate": generate_time,
                "total": total_time,
            },
        }

    def count_documents(self) -> int:
        """返回已索引的文档数量"""
        if not self._connected:
            self.connect()
        return self.milvus_client.count()

    def clear(self):
        """清空所有数据"""
        if self._connected:
            self.milvus_client.delete_collection()

    def __enter__(self):
        """支持 with 语句"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持 with 语句"""
        self.disconnect()


if __name__ == "__main__":
    # 测试代码
    print("=== RAG 系统测试 ===")

    # 测试文档
    test_docs = [
        {
            "text": """
            Python 是一种高级编程语言，由 Guido van Rossum 于 1991 年首次发布。
            Python 设计哲学强调代码的可读性和简洁的语法。
            它支持多种编程范式，包括面向对象、命令式、函数式和过程式编程。
            """,
            "source": "python_intro.txt",
        },
        {
            "text": """
            向量数据库是专门用于存储和检索向量数据的数据库系统。
            与传统数据库不同，向量数据库通过计算向量之间的相似度来查找数据。
            常见的向量数据库包括 Milvus、Pinecone、Weaviate 等。
            """,
            "source": "vector_db_intro.txt",
        },
    ]

    with RAGSystem(collection_name="test_rag") as rag:
        # 创建集合并索引文档
        rag.create_collection(drop_existing=True)
        rag.index_documents(test_docs)

        # 测试查询
        print("\n" + "=" * 60)
        print("测试查询 1: Python 是什么？")
        print("=" * 60)
        rag.query("Python 是什么？")

        print("\n" + "=" * 60)
        print("测试查询 2: 什么是向量数据库？")
        print("=" * 60)
        rag.query("什么是向量数据库？")

        # 清理
        rag.clear()
