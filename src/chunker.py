"""
文档分块模块

实现文本分块算法，将长文档分割成适合嵌入和检索的小块。
展示分块的策略和实现原理。
"""

from typing import List, Dict, Any
import re

from .config import rag_config


class DocumentChunker:
    """
    文档分块器

    将长文档分割成固定大小的块，保留重叠部分以维持上下文连贯性。
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separator: str = "\n\n",
    ):
        """
        初始化分块器

        Args:
            chunk_size: 每块的大小（字符数）
            chunk_overlap: 块之间的重叠大小（字符数）
            separator: 分隔符，优先按分隔符切分
        """
        from .config import rag_config

        self.chunk_size = chunk_size or rag_config.chunk_size
        self.chunk_overlap = chunk_overlap or rag_config.chunk_overlap
        self.separator = separator

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")

    def chunk_text(self, text: str, source: str = "unknown") -> List[Dict[str, Any]]:
        """
        将文本分割成块

        Args:
            text: 要分割的文本
            source: 文本来源标识

        Returns:
            List[Dict]: 分块列表，每块包含 text, source, chunk_index
        """
        # 首先按分隔符分割
        sections = text.split(self.separator)

        chunks = []
        current_chunk = ""
        chunk_index = 0

        for section in sections:
            section = section.strip()
            if not section:
                continue

            # 如果当前块加上新段落超过大小限制
            if len(current_chunk) + len(section) + len(self.separator) > self.chunk_size:
                # 保存当前块
                if current_chunk:
                    chunks.append({
                        "text": current_chunk.strip(),
                        "source": source,
                        "chunk_index": chunk_index,
                    })
                    chunk_index += 1

                # 处理过长的段落
                if len(section) > self.chunk_size:
                    # 将长段落进一步分割
                    sub_chunks = self._split_long_section(section)
                    for i, sub_chunk in enumerate(sub_chunks):
                        chunks.append({
                            "text": sub_chunk,
                            "source": source,
                            "chunk_index": chunk_index,
                        })
                        chunk_index += 1
                    current_chunk = ""
                else:
                    # 保留重叠部分
                    if self.chunk_overlap > 0 and current_chunk:
                        overlap_text = current_chunk[-self.chunk_overlap:]
                        current_chunk = overlap_text + self.separator + section
                    else:
                        current_chunk = section
            else:
                # 添加到当前块
                if current_chunk:
                    current_chunk += self.separator + section
                else:
                    current_chunk = section

        # 添加最后一块
        if current_chunk:
            chunks.append({
                "text": current_chunk.strip(),
                "source": source,
                "chunk_index": chunk_index,
            })

        return chunks

    def _split_long_section(self, section: str) -> List[str]:
        """
        分割过长的段落

        Args:
            section: 过长的段落

        Returns:
            List[str]: 分割后的子块
        """
        sub_chunks = []
        start = 0
        step = self.chunk_size - self.chunk_overlap

        while start < len(section):
            end = start + self.chunk_size
            if end > len(section):
                end = len(section)

            sub_chunks.append(section[start:end].strip())

            if end >= len(section):
                break

            start += step

        return sub_chunks

    def chunk_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        批量处理文档

        Args:
            documents: 文档列表，每个文档包含 text 和 source

        Returns:
            List[Dict]: 所有分块
        """
        all_chunks = []

        for doc in documents:
            text = doc.get("text", "")
            source = doc.get("source", "unknown")
            chunks = self.chunk_text(text, source)
            all_chunks.extend(chunks)

        return all_chunks


class SentenceChunker:
    """
    按句子分块

    在句子边界进行分割，保持语义完整性。
    """

    # 简单的中英文句子分隔正则
    SENTENCE_SPLIT_PATTERN = re.compile(
        r'([。！？.!?]+)\s*'
    )

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        """
        初始化句子分块器

        Args:
            chunk_size: 每块的大小（字符数）
            chunk_overlap: 块之间的重叠大小（句子数）
        """
        from .config import rag_config

        self.chunk_size = chunk_size or rag_config.chunk_size
        self.chunk_overlap = chunk_overlap or rag_config.chunk_overlap

    def split_sentences(self, text: str) -> List[str]:
        """
        将文本分割成句子

        Args:
            text: 输入文本

        Returns:
            List[str]: 句子列表
        """
        sentences = self.SENTENCE_SPLIT_PATTERN.split(text)

        # 重新组合句子和标点
        result = []
        current = ""

        for i, part in enumerate(sentences):
            if i % 2 == 0:
                current = part
            else:
                if current:
                    result.append(current + part)
                    current = ""
                else:
                    result.append(part)

        if current:
            result.append(current)

        return [s.strip() for s in result if s.strip()]

    def chunk_text(self, text: str, source: str = "unknown") -> List[Dict[str, Any]]:
        """
        按句子分块

        Args:
            text: 输入文本
            source: 文本来源

        Returns:
            List[Dict]: 分块列表
        """
        sentences = self.split_sentences(text)

        chunks = []
        current_chunk = ""
        chunk_index = 0

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 > self.chunk_size:
                if current_chunk:
                    chunks.append({
                        "text": current_chunk.strip(),
                        "source": source,
                        "chunk_index": chunk_index,
                    })
                    chunk_index += 1
                    current_chunk = sentence
                else:
                    # 单个句子超过大小限制
                    chunks.append({
                        "text": sentence[:self.chunk_size],
                        "source": source,
                        "chunk_index": chunk_index,
                    })
                    chunk_index += 1
                    current_chunk = sentence[self.chunk_size:]
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence

        if current_chunk:
            chunks.append({
                "text": current_chunk.strip(),
                "source": source,
                "chunk_index": chunk_index,
            })

        return chunks


if __name__ == "__main__":
    # 测试代码
    print("=== 文档分块测试 ===")

    # 测试文本
    test_text = """
    向量数据库是专门用于存储和检索向量数据的数据库系统。
    它与传统的关系型数据库不同，不是通过精确匹配来查找数据，而是通过计算向量之间的相似度来找到最相关的结果。

    Milvus 是一个开源的向量数据库，由 Zilliz 公司开发。
    它支持多种索引类型，如 FLAT、IVF_FLAT、HNSW 等，可以高效地处理大规模向量数据。

    RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术。
    它首先从向量数据库中检索相关的文档，然后将这些文档作为上下文传递给大语言模型，生成更准确的回答。
    """

    print("\n测试 1: 基础分块")
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk_text(test_text, source="test.txt")

    print(f"原始文本长度: {len(test_text)}")
    print(f"分块数量: {len(chunks)}")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n--- 块 {i} (长度: {len(chunk['text'])}) ---")
        print(chunk['text'][:100] + "..." if len(chunk['text']) > 100 else chunk['text'])

    print("\n\n测试 2: 句子分块")
    sentence_chunker = SentenceChunker(chunk_size=150, chunk_overlap=1)
    chunks2 = sentence_chunker.chunk_text(test_text, source="test.txt")

    print(f"分块数量: {len(chunks2)}")
    for i, chunk in enumerate(chunks2, 1):
        print(f"\n--- 块 {i} (长度: {len(chunk['text'])}) ---")
        print(chunk['text'][:100] + "..." if len(chunk['text']) > 100 else chunk['text'])
