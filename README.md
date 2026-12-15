# 电力设计评审智能辅助系统 (Power-Spec-RAG)

##  项目简介

本项目是一个基于 RAG（检索增强生成）架构的轻量级 MVP 原型，专为电力设计评审场景打造。
系统通过提取输电线路电气设计、施工图等专业技术文档中的关键规范，结合本地大语言模型，旨在辅助评审人员快速核对图纸合规性、检索技术标准，从而提升日常评审工作的效率与准确率。

## ️ 技术栈

本项目主要在 Linux 终端环境下开发，核心依赖以下开源工具：

- **开发语言**: Python
- **核心框架**: LangChain (用于构建 RAG 链路与文档处理)
- **向量数据库**: ChromaDB (用于存储和检索设计规范向量)
- **本地大模型**: Ollama (支持千问等开源大模型本地化运行)

##  快速开始

### 1. 环境准备

确保你的 Linux 环境已安装 Python 3.x 以及 Ollama 服务。

```bash
# 克隆仓库
git clone https://github.com/wencong165/power-spec-rag.git
cd power-spec-rag

# 创建并激活虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
