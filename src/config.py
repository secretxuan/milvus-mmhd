"""
配置管理模块

负责加载和管理所有配置项，支持从环境变量和 .env 文件读取配置。
"""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()


@dataclass
class MilvusConfig:
    """Milvus 连接配置"""
    host: str = os.getenv("MILVUS_HOST", "localhost")
    port: int = int(os.getenv("MILVUS_PORT", "19530"))

    @property
    def connection_args(self) -> dict:
        """返回连接参数字典"""
        return {
            "host": self.host,
            "port": self.port,
        }


@dataclass
class NVIDIAConfig:
    """NVIDIA NIM API 配置"""
    api_key: str = os.getenv("NVIDIA_API_KEY", "")
    embedding_model: str = os.getenv("NVIDIA_EMBEDDING_MODEL", "nvidia/nv-embedqa-e5-v5")
    embedding_url: str = os.getenv("NVIDIA_EMBEDDING_URL", "https://integrate.api.nvidia.com/v1/embeddings")
    llm_model: str = os.getenv("NVIDIA_LLM_MODEL", "meta/llama-3.1-8b-instruct")
    llm_url: str = os.getenv("NVIDIA_LLM_URL", "https://integrate.api.nvidia.com/v1/chat/completions")

    def __post_init__(self):
        """验证必要的配置"""
        if not self.api_key:
            raise ValueError(
                "NVIDIA_API_KEY 未设置！\n"
                "请获取 API Key: https://build.nvidia.com/\n"
                "然后在 .env 文件中设置 NVIDIA_API_KEY"
            )


@dataclass
class RAGConfig:
    """RAG 处理配置"""
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    max_context_length: int = int(os.getenv("MAX_CONTEXT_LENGTH", "4000"))


# 全局配置实例
milvus_config = MilvusConfig()
nvidia_config = NVIDIAConfig()
rag_config = RAGConfig()


def validate_config() -> bool:
    """验证所有必要的配置项"""
    try:
        # 验证 NVIDIA API Key
        if not nvidia_config.api_key:
            print("❌ NVIDIA_API_KEY 未设置")
            return False

        print("✓ NVIDIA_API_KEY 已设置")
        print(f"✓ 嵌入模型: {nvidia_config.embedding_model}")
        print(f"✓ LLM 模型: {nvidia_config.llm_model}")
        print(f"✓ Milvus 地址: {milvus_config.host}:{milvus_config.port}")
        return True
    except Exception as e:
        print(f"❌ 配置验证失败: {e}")
        return False


if __name__ == "__main__":
    # 测试配置加载
    print("=== 配置信息 ===")
    validate_config()
