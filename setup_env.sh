#!/bin/bash
# Milvus RAG 实操 - 一键环境配置脚本
# 支持环境迁移，可重复执行

set -e  # 遇到错误立即退出

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}================================================${NC}"
echo -e "${GREEN}  Milvus RAG 实操 - 环境配置脚本${NC}"
echo -e "${GREEN}================================================${NC}"
echo ""

# 1. 检查 Docker
echo -e "${YELLOW}[1/6] 检查 Docker...${NC}"
if ! command -v docker &> /dev/null; then
    echo -e "${RED}错误: 未安装 Docker，请先安装 Docker${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker 已安装${NC}"
echo ""

# 2. 检查 Docker Compose
echo -e "${YELLOW}[2/6] 检查 Docker Compose...${NC}"
if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
    echo -e "${RED}错误: 未安装 Docker Compose${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker Compose 已安装${NC}"
echo ""

# 3. 创建 Python 虚拟环境
echo -e "${YELLOW}[3/6] 创建 Python 虚拟环境...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✓ 虚拟环境创建成功${NC}"
else
    echo -e "${GREEN}✓ 虚拟环境已存在${NC}"
fi
echo ""

# 4. 激活虚拟环境并安装依赖
echo -e "${YELLOW}[4/6] 安装 Python 依赖...${NC}"
source venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo -e "${GREEN}✓ 依赖安装完成${NC}"
echo ""

# 5. 检查 .env 文件
echo -e "${YELLOW}[5/6] 检查环境变量配置...${NC}"
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        echo -e "${YELLOW}⚠ 已创建 .env 文件，请编辑并填入你的 NVIDIA_API_KEY${NC}"
        echo -e "${YELLOW}  编辑命令: vi .env 或 nano .env${NC}"
    else
        echo -e "${RED}错误: 未找到 .env.example 文件${NC}"
        exit 1
    fi
else
    echo -e "${GREEN}✓ .env 文件已存在${NC}"
fi
echo ""

# 6. 启动 Milvus 服务
echo -e "${YELLOW}[6/6] 启动 Milvus 服务...${NC}"
if command -v docker-compose &> /dev/null; then
    docker-compose up -d
else
    docker compose up -d
fi
echo ""

# 等待 Milvus 启动
echo -e "${YELLOW}等待 Milvus 服务启动...${NC}"
sleep 10

# 检查服务状态
if docker ps | grep -q "milvus"; then
    echo -e "${GREEN}✓ Milvus 服务启动成功！${NC}"
    echo ""
    echo -e "${GREEN}================================================${NC}"
    echo -e "${GREEN}  环境配置完成！${NC}"
    echo -e "${GREEN}================================================${NC}"
    echo ""
    echo -e "服务信息:"
    echo -e "  - Milvus 地址: localhost:19530"
    echo -e "  - WebUI: http://localhost:9091/webui/"
    echo ""
    echo -e "下一步:"
    echo -e "  1. 激活虚拟环境: source venv/bin/activate"
    echo -e "  2. 运行示例: python examples/01_milvus_basics.py"
    echo ""
else
    echo -e "${RED}✗ Milvus 服务启动失败，请检查日志${NC}"
    echo -e "  查看日志: docker-compose logs"
fi
