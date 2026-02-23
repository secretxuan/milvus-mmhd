"""
LLM 模块

调用 NVIDIA NIM API 的大语言模型。
使用纯 HTTP 请求，不依赖框架，展示底层原理。
"""

import json
from typing import List, Dict, Any, Generator, Optional
import requests

from .config import nvidia_config


class LLMClient:
    """
    NVIDIA NIM LLM 客户端

    调用 NVIDIA 的 LLM API 进行文本生成。
    """

    def __init__(
        self,
        api_key: str = None,
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ):
        """
        初始化 LLM 客户端

        Args:
            api_key: NVIDIA API Key
            model: 模型名称
            temperature: 温度参数，控制随机性
            max_tokens: 最大生成 token 数
        """
        self.api_key = api_key or nvidia_config.api_key
        self.model = model or nvidia_config.llm_model
        self.api_url = nvidia_config.llm_url
        self.temperature = temperature
        self.max_tokens = max_tokens

        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY 未设置")

        # 请求头
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None,
        stream: bool = False,
    ) -> dict:
        """
        构建请求体

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大 token 数
            stream: 是否流式返回

        Returns:
            dict: 请求体
        """
        return {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "stream": stream,
        }

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        """
        对话生成

        Args:
            messages: 消息列表，格式 [{"role": "user", "content": "..."}]
            temperature: 温度参数
            max_tokens: 最大 token 数

        Returns:
            str: 生成的回复
        """
        payload = self._build_payload(messages, temperature, max_tokens, stream=False)

        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=120
            )
            response.raise_for_status()

            result = response.json()
            return result["choices"][0]["message"]["content"]

        except requests.exceptions.RequestException as e:
            raise Exception(f"调用 NVIDIA LLM API 失败: {e}")

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None,
    ) -> Generator[str, None, None]:
        """
        流式对话生成

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大 token 数

        Yields:
            str: 逐个生成的文本片段
        """
        payload = self._build_payload(messages, temperature, max_tokens, stream=True)

        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=120,
                stream=True
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield content
                        except json.JSONDecodeError:
                            continue

        except requests.exceptions.RequestException as e:
            raise Exception(f"调用 NVIDIA LLM API 失败: {e}")

    def complete(self, prompt: str, temperature: float = None, max_tokens: int = None) -> str:
        """
        单轮文本补全

        Args:
            prompt: 提示词
            temperature: 温度参数
            max_tokens: 最大 token 数

        Returns:
            str: 生成的文本
        """
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, temperature, max_tokens)

    def complete_stream(
        self,
        prompt: str,
        temperature: float = None,
        max_tokens: int = None,
    ) -> Generator[str, None, None]:
        """
        流式文本补全

        Args:
            prompt: 提示词
            temperature: 温度参数
            max_tokens: 最大 token 数

        Yields:
            str: 逐个生成的文本片段
        """
        messages = [{"role": "user", "content": prompt}]
        yield from self.chat_stream(messages, temperature, max_tokens)


class RAGPromptBuilder:
    """
    RAG 提示词构建器

    将检索到的文档和用户问题组合成 LLM 的提示词。
    """

    DEFAULT_SYSTEM_PROMPT = """你是一个有帮助的 AI 助手。请根据以下上下文信息回答用户的问题。
如果上下文中没有相关信息，请明确说明，不要编造答案。

上下文信息:
"""

    DEFAULT_QUESTION_FORMAT = """
问题: {question}

答案:"""

    def __init__(
        self,
        system_prompt: str = None,
        question_format: str = None,
        max_context_length: int = None,
    ):
        """
        初始化提示词构建器

        Args:
            system_prompt: 系统提示词
            question_format: 问题格式模板
            max_context_length: 最大上下文长度
        """
        from .config import rag_config

        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.question_format = question_format or self.DEFAULT_QUESTION_FORMAT
        self.max_context_length = max_context_length or rag_config.max_context_length

    def build(
        self,
        question: str,
        context_docs: List[Dict[str, Any]],
        include_sources: bool = True,
    ) -> str:
        """
        构建 RAG 提示词

        Args:
            question: 用户问题
            context_docs: 检索到的文档列表
            include_sources: 是否在提示词中包含来源信息

        Returns:
            str: 完整的提示词
        """
        # 构建上下文部分
        context_parts = []
        current_length = len(self.system_prompt)

        for i, doc in enumerate(context_docs, 1):
            text = doc.get("text", "")
            source = doc.get("source", "unknown")
            score = doc.get("score", 0)

            # 格式化文档片段
            if include_sources:
                doc_text = f"[{i}] (来源: {source}, 相似度: {score:.3f})\n{text}\n"
            else:
                doc_text = f"[{i}] {text}\n"

            # 检查长度限制
            if current_length + len(doc_text) > self.max_context_length:
                context_parts.append("\n[上下文已达到最大长度限制]")
                break

            context_parts.append(doc_text)
            current_length += len(doc_text)

        context_str = "".join(context_parts)

        # 组合完整提示词
        prompt = self.system_prompt + context_str + "\n" + self.question_format.format(question=question)

        return prompt

    def build_messages(
        self,
        question: str,
        context_docs: List[Dict[str, Any]],
        include_sources: bool = True,
    ) -> List[Dict[str, str]]:
        """
        构建消息格式的提示词（用于 chat API）

        Args:
            question: 用户问题
            context_docs: 检索到的文档列表
            include_sources: 是否包含来源信息

        Returns:
            List[Dict]: 消息列表
        """
        prompt = self.build(question, context_docs, include_sources)

        return [
            {"role": "system", "content": "你是一个有帮助的 AI 助手。"},
            {"role": "user", "content": prompt},
        ]


if __name__ == "__main__":
    # 测试代码
    print("=== NVIDIA LLM 测试 ===")

    llm = LLMClient()

    # 测试简单对话
    print("\n测试 1: 简单对话")
    messages = [
        {"role": "system", "content": "你是一个有帮助的 AI 助手。"},
        {"role": "user", "content": "用一句话解释什么是向量数据库？"},
    ]
    response = llm.chat(messages)
    print(f"回复: {response}")

    # 测试 RAG 提示词构建
    print("\n\n测试 2: RAG 提示词构建")
    builder = RAGPromptBuilder()

    context_docs = [
        {"text": "Milvus 是一个开源的向量数据库，专为存储和检索向量数据而设计。", "source": "doc1.txt", "score": 0.95},
        {"text": "向量数据库使用向量相似度来查找最相关的数据。", "source": "doc2.txt", "score": 0.88},
    ]

    prompt = builder.build("什么是 Milvus？", context_docs)
    print("构建的提示词:")
    print("-" * 50)
    print(prompt)
    print("-" * 50)
