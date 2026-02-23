"""
嵌入模型模块

调用 NVIDIA NIM API 将文本转换为向量嵌入。
使用纯 HTTP 请求，不依赖框架，展示底层原理。
"""

import time
from typing import List, Union
import requests

from .config import nvidia_config


class EmbeddingModel:
    """
    NVIDIA NIM 嵌入模型客户端

    调用 NVIDIA 的嵌入 API 将文本转换为向量。
    """

    def __init__(self, api_key: str = None, model: str = None):
        """
        初始化嵌入模型客户端

        Args:
            api_key: NVIDIA API Key，不传则从配置读取
            model: 模型名称，不传则从配置读取
        """
        self.api_key = api_key or nvidia_config.api_key
        self.model = model or nvidia_config.embedding_model
        self.api_url = nvidia_config.embedding_url

        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY 未设置")

        # 请求头
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def encode(self, texts: Union[str, List[str]], input_type: str = "query") -> List[List[float]]:
        """
        将文本编码为向量

        Args:
            texts: 单个文本或文本列表
            input_type: 输入类型，可选 "query"（查询）或 "passage"（文档）
                      某些模型对不同类型的输入使用不同的编码策略

        Returns:
            List[List[float]]: 向量列表
        """
        # 统一处理为列表
        single_input = isinstance(texts, str)
        texts = [texts] if single_input else texts

        # 构建请求体
        payload = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
            "input_type": input_type,
        }

        try:
            # 发送请求
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()

            # 解析响应
            result = response.json()

            # 提取向量
            embeddings = [item["embedding"] for item in result["data"]]

            # 如果是单个输入，返回单个向量
            if single_input:
                return embeddings[0]

            return embeddings

        except requests.exceptions.RequestException as e:
            raise Exception(f"调用 NVIDIA 嵌入 API 失败: {e}")

    def encode_query(self, query: str) -> List[float]:
        """
        编码查询文本

        Args:
            query: 查询文本

        Returns:
            List[float]: 查询向量
        """
        return self.encode(query, input_type="query")

    def encode_documents(self, documents: List[str]) -> List[List[float]]:
        """
        编码文档列表

        Args:
            documents: 文档列表

        Returns:
            List[List[float]]: 文档向量列表
        """
        return self.encode(documents, input_type="passage")

    def batch_encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        input_type: str = "passage",
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        批量编码大量文本

        Args:
            texts: 文本列表
            batch_size: 每批处理的数量
            input_type: 输入类型
            show_progress: 是否显示进度

        Returns:
            List[List[float]]: 所有文本的向量
        """
        all_embeddings = []
        total = len(texts)

        for i in range(0, total, batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.encode(batch, input_type=input_type)
            all_embeddings.extend(batch_embeddings)

            if show_progress:
                progress = min(i + batch_size, total)
                print(f"  进度: {progress}/{total} ({progress/total*100:.1f}%)")

            # 简单的速率限制，避免触发 API 限制
            if i + batch_size < total:
                time.sleep(0.5)

        return all_embeddings

    def get_dimension(self) -> int:
        """
        获取向量维度

        Returns:
            int: 向量维度
        """
        # 通过一次简单的调用获取向量维度
        test_embedding = self.encode("test")
        return len(test_embedding)


class EmbeddingCache:
    """
    简单的嵌入缓存

    避免对相同文本重复调用 API。
    """

    def __init__(self, embedding_model: EmbeddingModel):
        """
        初始化缓存

        Args:
            embedding_model: 嵌入模型实例
        """
        self.model = embedding_model
        self._cache: dict = {}

    def encode(self, text: str, input_type: str = "query") -> List[float]:
        """
        编码文本（带缓存）

        Args:
            text: 文本
            input_type: 输入类型

        Returns:
            List[float]: 向量
        """
        cache_key = f"{input_type}:{text}"

        if cache_key not in self._cache:
            self._cache[cache_key] = self.model.encode(text, input_type=input_type)

        return self._cache[cache_key]

    def encode_batch(self, texts: List[str], input_type: str = "passage") -> List[List[float]]:
        """
        批量编码（带缓存）

        Args:
            texts: 文本列表
            input_type: 输入类型

        Returns:
            List[List[float]]: 向量列表
        """
        embeddings = []
        uncached_texts = []
        uncached_indices = []

        # 检查缓存
        for i, text in enumerate(texts):
            cache_key = f"{input_type}:{text}"
            if cache_key in self._cache:
                embeddings.append(self._cache[cache_key])
            else:
                embeddings.append(None)
                uncached_texts.append(text)
                uncached_indices.append(i)

        # 编码未缓存的文本
        if uncached_texts:
            new_embeddings = self.model.encode(uncached_texts, input_type=input_type)

            # 更新缓存和结果
            for idx, text, emb in zip(uncached_indices, uncached_texts, new_embeddings):
                cache_key = f"{input_type}:{text}"
                self._cache[cache_key] = emb
                embeddings[idx] = emb

        return embeddings

    def clear(self):
        """清空缓存"""
        self._cache.clear()

    def size(self) -> int:
        """返回缓存大小"""
        return len(self._cache)


if __name__ == "__main__":
    # 测试代码
    print("=== NVIDIA 嵌入模型测试 ===")

    model = EmbeddingModel()

    # 测试单个文本编码
    print("\n测试 1: 单个文本编码")
    text = "这是一个测试文本"
    embedding = model.encode_query(text)
    print(f"文本: {text}")
    print(f"向量维度: {len(embedding)}")
    print(f"向量前5个值: {embedding[:5]}")

    # 测试批量编码
    print("\n测试 2: 批量编码")
    texts = [
        "Python 是一种高级编程语言",
        "向量数据库用于存储和检索向量",
        "RAG 是检索增强生成的缩写",
    ]
    embeddings = model.encode_documents(texts)
    print(f"编码了 {len(embeddings)} 个文档")
    print(f"每个向量维度: {len(embeddings[0])}")

    # 测试缓存
    print("\n测试 3: 缓存功能")
    cache = EmbeddingCache(model)
    emb1 = cache.encode("测试文本")
    emb2 = cache.encode("测试文本")
    print(f"两次编码结果是否相同: {emb1 == emb2}")
    print(f"缓存大小: {cache.size()}")
