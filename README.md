# Milvus RAG 实操项目

> 从零实现 RAG（检索增强生成），深入理解向量数据库和 RAG 原理

## 项目简介

本项目通过实操学习 Milvus 向量数据库和 RAG 技术。**不使用 LangChain 或 LlamaIndex 等框架**，直接调用底层 API，帮助你真正理解 RAG 的工作原理。

### 技术栈

| 组件 | 技术选型 |
|------|---------|
| 向量数据库 | Milvus (Docker Standalone) |
| Python SDK | PyMilvus |
| 嵌入模型 | NVIDIA NIM (nvidia/nv-embedqa-e5-v5) |
| LLM | NVIDIA NIM (meta/llama-3.1-8b-instruct) |

## RAG 原理

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  用户问题   │───>│  向量化     │───>│  Milvus检索 │───>│  构建Prompt │───>│  LLM生成    │
│             │    │  NVIDIA NIM │    │  Top-K相关  │    │  上下文+问题 │    │  NVIDIA NIM │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                                                                    │
                                                                    ▼
                                                             ┌─────────────┐
                                                             │  返回答案   │
                                                             └─────────────┘
```

## 快速开始

### 1. 环境准备

确保已安装：
- Docker (用于运行 Milvus)
- Python 3.8+
- NVIDIA API Key (从 [build.nvidia.com](https://build.nvidia.com/) 获取)

### 2. 一键配置

```bash
# 克隆或下载项目后
cd milvus-mmhd

# 运行一键配置脚本
./setup_env.sh
```

脚本会自动：
- 创建 Python 虚拟环境
- 安装依赖
- 启动 Milvus 服务
- 创建 `.env` 配置文件

### 3. 配置 API Key

编辑 `.env` 文件，填入你的 NVIDIA API Key：

```bash
vi .env  # 或使用其他编辑器
```

修改以下行：
```
NVIDIA_API_KEY=your_nvidia_api_key_here
```

### 4. 运行示例

激活虚拟环境：
```bash
source venv/bin/activate
```

按顺序运行示例：

```bash
# 示例 1: Milvus 基础操作
python examples/01_milvus_basics.py

# 示例 2: 文档处理与存储
python examples/02_document_ingestion.py

# 示例 3: 向量检索
python examples/03_vector_search.py

# 示例 4: 简单 RAG 实现
python examples/04_rag_simple.py

# 示例 5: 进阶 RAG 技术
python examples/05_rag_advanced.py
```

## 项目结构

```
milvus-mmhd/
├── README.md                      # 项目说明
├── setup_env.sh                   # 一键环境配置脚本
├── docker-compose.yml             # Docker 服务定义
├── requirements.txt               # Python 依赖
├── .env.example                   # 环境变量模板
│
├── src/                           # 核心代码
│   ├── __init__.py
│   ├── config.py                  # 配置管理
│   ├── milvus_client.py           # Milvus 客户端封装
│   ├── embeddings.py              # NVIDIA 嵌入模型调用
│   ├── llm.py                     # NVIDIA LLM 调用
│   ├── chunker.py                 # 文档分块
│   └── rag.py                     # RAG 完整流程
│
├── examples/                      # 示例代码
│   ├── 01_milvus_basics.py        # Milvus 基础操作
│   ├── 02_document_ingestion.py   # 文档处理与存储
│   ├── 03_vector_search.py        # 向量检索
│   ├── 04_rag_simple.py           # 简单 RAG 实现
│   └── 05_rag_advanced.py         # 进阶 RAG
│
└── data/
    └── sample_docs/               # 示例文档
        ├── python_intro.txt
        ├── ml_basics.txt
        └── rag_concept.txt
```

## 学习路径

```
第0步: 环境准备
  ├── 运行 setup_env.sh
  └── 配置 NVIDIA_API_KEY

第1步: Milvus 基础 (01_milvus_basics.py)
  ├── 连接 Milvus 服务
  ├── 创建 Collection
  └── 基础 CRUD 操作

第2步: 文档处理 (02_document_ingestion.py)
  ├── 文档分块
  ├── 调用 NVIDIA 嵌入 API
  └── 批量插入 Milvus

第3步: 向量检索 (03_vector_search.py)
  ├── 问题向量化
  ├── 相似度搜索
  └── 结果排序

第4步: RAG 实现 (04_rag_simple.py)
  ├── 整合以上模块
  └── 实现问答系统

第5步: 进阶功能 (05_rag_advanced.py)
  ├── 混合检索
  ├── 查询扩展
  ├── 重排序
  └── 多轮对话
```

## 核心概念

### 向量嵌入 (Embedding)

将文本转换为高维向量，使语义相似的文本在向量空间中距离更近。

```
"Python 编程"  →  [0.1, -0.2, 0.5, ...]  (1024 维)
"蛇"           →  [0.8, 0.3, -0.1, ...]
```

### 相似度计算

| 方法 | 说明 | 范围 |
|------|------|------|
| COSINE | 余弦相似度，计算向量夹角 | [-1, 1]，越大越相似 |
| L2 | 欧氏距离，直线距离 | [0, ∞)，越小越相似 |
| IP | 内积，点积 | (-∞, ∞)，越大越相似 |

### 文档分块

将长文档切分成小块，以便：
- 控制单个向量表示的语义范围
- 适配嵌入模型的上下文限制
- 提高检索精度

## 常见问题

### Q: Milvus 服务启动失败？

检查 Docker 是否运行：
```bash
docker ps
docker logs milvus-mmhd-milvus-1
```

### Q: NVIDIA API 调用失败？

检查 API Key 是否正确：
```bash
python -c "from src.config import validate_config; validate_config()"
```

### Q: 如何停止服务？

```bash
# 停止 Milvus
docker-compose down

# 退出虚拟环境
deactivate
```

## 参考资源

- [Milvus 官方文档](https://milvus.io/docs)
- [NVIDIA NIM 文档](https://build.nvidia.com/)
- [RAG 原理解析](https://arxiv.org/abs/2005.11401)

## 许可证

MIT License
