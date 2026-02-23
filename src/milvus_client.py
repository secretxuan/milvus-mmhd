"""
Milvus 客户端封装模块

提供对 Milvus 向量数据库的高层抽象，简化常见操作。
不使用 ORM，直接使用 PyMilvus SDK 展示底层原理。
"""

from typing import List, Dict, Any, Optional, Tuple
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
    MilvusException,
)
import numpy as np

from .config import milvus_config


class MilvusClient:
    """
    Milvus 客户端封装类

    提供 Collection 的创建、插入、搜索等常用操作的简化接口。
    """

    # 默认配置
    DEFAULT_DIMENSION = 1024  # NVIDIA nv-embedqa-e5-v5 的向量维度
    DEFAULT_INDEX_TYPE = "IVF_FLAT"
    DEFAULT_METRIC_TYPE = "COSINE"

    def __init__(self, collection_name: str, dimension: int = DEFAULT_DIMENSION):
        """
        初始化 Milvus 客户端

        Args:
            collection_name: 集合名称
            dimension: 向量维度，默认为 1024（匹配 NVIDIA 嵌入模型）
        """
        self.collection_name = collection_name
        self.dimension = dimension
        self.collection: Optional[Collection] = None
        self._connected = False

    def connect(self) -> bool:
        """
        连接到 Milvus 服务

        Returns:
            bool: 连接是否成功
        """
        try:
            if not self._connected:
                connections.connect(
                    alias="default",
                    **milvus_config.connection_args
                )
                self._connected = True
                print(f"✓ 已连接到 Milvus: {milvus_config.host}:{milvus_config.port}")
            return True
        except MilvusException as e:
            print(f"❌ 连接 Milvus 失败: {e}")
            return False

    def disconnect(self):
        """断开与 Milvus 的连接"""
        if self._connected:
            connections.disconnect("default")
            self._connected = False
            print("✓ 已断开 Milvus 连接")

    def _create_schema(self) -> CollectionSchema:
        """
        创建 Collection Schema

        定义 Collection 的结构，包括：
        - id: 主键（自增）
        - text: 文本内容
        - source: 文档来源
        - embedding: 向量嵌入
        """
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
        ]
        return CollectionSchema(fields=fields, description=f"RAG 文档集合: {self.collection_name}")

    def create_collection(self, index_type: str = DEFAULT_INDEX_TYPE, drop_existing: bool = False):
        """
        创建 Collection

        Args:
            index_type: 索引类型 (FLAT, IVF_FLAT, HNSW, IVF_PQ, etc.)
            drop_existing: 如果集合已存在，是否删除后重建
        """
        if not self._connected:
            self.connect()

        # 检查是否已存在
        if utility.has_collection(self.collection_name):
            if drop_existing:
                utility.drop_collection(self.collection_name)
                print(f"✓ 已删除已存在的集合: {self.collection_name}")
            else:
                print(f"✓ 集合已存在: {self.collection_name}")
                self.collection = Collection(self.collection_name)
                return

        # 创建 Schema
        schema = self._create_schema()

        # 创建 Collection
        self.collection = Collection(
            name=self.collection_name,
            schema=schema,
        )
        print(f"✓ 创建集合: {self.collection_name}")

        # 创建索引
        self._create_index(index_type)

    def _create_index(self, index_type: str):
        """
        为向量字段创建索引

        Args:
            index_type: 索引类型
        """
        index_params = {
            "index_type": index_type,
            "metric_type": self.DEFAULT_METRIC_TYPE,
            "params": self._get_index_params(index_type)
        }

        self.collection.create_index(
            field_name="embedding",
            index_params=index_params
        )
        print(f"✓ 创建索引: {index_type}")

    def _get_index_params(self, index_type: str) -> dict:
        """
        根据索引类型返回对应的参数

        Args:
            index_type: 索引类型

        Returns:
            dict: 索引参数
        """
        index_params_map = {
            "FLAT": {},
            "IVF_FLAT": {"nlist": 128},
            "IVF_SQ8": {"nlist": 128},
            "IVF_PQ": {"nlist": 128, "m": 16},
            "HNSW": {"M": 16, "efConstruction": 256},
        }
        return index_params_map.get(index_type, {})

    def insert(self, texts: List[str], embeddings: List[List[float]], source: str = "unknown") -> int:
        """
        插入数据

        Args:
            texts: 文本列表
            embeddings: 向量嵌入列表
            source: 数据来源标识

        Returns:
            int: 插入的记录数
        """
        if not self.collection:
            raise MilvusException("Collection 未初始化，请先调用 create_collection()")

        # 构建数据
        data = [
            texts,  # text 字段
            [source] * len(texts),  # source 字段
            embeddings,  # embedding 字段
        ]

        # 插入数据
        insert_result = self.collection.insert(data)
        self.collection.flush()

        print(f"✓ 插入 {len(texts)} 条记录")
        return len(texts)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        expr: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        向量搜索

        Args:
            query_embedding: 查询向量
            top_k: 返回最相似的 K 个结果
            expr: 过滤表达式，例如 "source == 'doc1'"

        Returns:
            List[Dict]: 搜索结果列表，每个结果包含 text, source, score, distance
        """
        if not self.collection:
            raise MilvusException("Collection 未初始化")

        # 加载 Collection 到内存
        self.collection.load()

        # 搜索参数
        search_params = {
            "metric_type": self.DEFAULT_METRIC_TYPE,
            "params": self._get_search_params(),
        }

        # 执行搜索
        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["text", "source"]
        )

        # 解析结果
        formatted_results = []
        for hit in results[0]:
            formatted_results.append({
                "text": hit.entity.get("text"),
                "source": hit.entity.get("source"),
                "score": hit.score,
                "distance": hit.distance,
            })

        return formatted_results

    def _get_search_params(self) -> dict:
        """获取搜索参数（根据索引类型）"""
        index_info = self.collection.index()
        if not index_info:
            return {}

        index_type = index_info[0].type_name
        search_params_map = {
            "FLAT": {},
            "IVF_FLAT": {"nprobe": 16},
            "IVF_SQ8": {"nprobe": 16},
            "IVF_PQ": {"nprobe": 16},
            "HNSW": {"ef": 64},
        }
        return search_params_map.get(index_type, {})

    def count(self) -> int:
        """返回集合中的记录数"""
        if not self.collection:
            return 0
        self.collection.load()
        return self.collection.num_entities

    def delete_collection(self):
        """删除整个集合"""
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            print(f"✓ 已删除集合: {self.collection_name}")
            self.collection = None

    def __enter__(self):
        """支持 with 语句"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持 with 语句"""
        self.disconnect()


if __name__ == "__main__":
    # 测试代码
    print("=== Milvus 客户端测试 ===")

    with MilvusClient("test_collection") as client:
        # 创建测试集合
        client.create_collection(drop_existing=True)

        # 插入测试数据
        test_texts = ["这是第一段测试文本", "这是第二段测试文本"]
        test_embeddings = [[0.1] * client.dimension] * len(test_texts)

        client.insert(test_texts, test_embeddings, source="test")

        # 搜索测试
        results = client.search(test_embeddings[0], top_k=2)

        print("\n=== 搜索结果 ===")
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['text'][:30]}... (score: {r['score']:.4f})")

        # 统计
        print(f"\n总记录数: {client.count()}")

        # 清理
        client.delete_collection()
