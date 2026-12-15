import os, re
import chromadb
import jieba
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# ================= 配置区 =================
向量库路径   = "/home/wenwencong/电力规范向量库_v6_条文级"
集合名称     = "spec-v6"
粗召回数量   = 20
最终返回条数 = 5
Ollama模型名 = "qwen2.5:7b"  # 根据你实际 pull 的模型名称修改
# =========================================

print("⏳ 正在加载嵌入模型与向量库 ...")
嵌入模型 = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

向量库 = Chroma(
    persist_directory=向量库路径,
    embedding_function=嵌入模型,
    collection_name=集合名称
)

# 提取全量数据构建 BM25 索引
客户端 = chromadb.PersistentClient(path=向量库路径)
集合   = 客户端.get_collection(name=集合名称)
全量数据 = 集合.get()

if not 全量数据['ids']:
    print("❌ 错误：向量库为空，请先运行入库脚本！")
    exit()

文档列表 = []
for 文本, 元数据 in zip(全量数据['documents'], 全量数据['metadatas']):
    文档列表.append(Document(page_content=文本, metadata=元数据))

print(f"✅ 成功加载 {len(文档列表)} 个文本块，正在构建 BM25 索引 ...")

def 中文分词(文本):
    return list(jieba.cut(文本))

bm25检索器 = BM25Retriever.from_documents(文档列表, preprocess_func=中文分词)
bm25检索器.k = 粗召回数量

向量检索器 = 向量库.as_retriever(search_kwargs={"k": 粗召回数量})

# ================== 新增：初始化 Ollama 大模型 ==================
print(f"⏳ 正在连接 Ollama 本地大模型 ({Ollama模型名}) ...")
本地大模型 = ChatOllama(
    model=Ollama模型名,
    temperature=0.1,  # 温度设低一点，让回答更严谨、不胡编乱造
    num_predict=512   # 限制最大输出长度
)

# 定义提示词模板：强制模型只根据检索到的规范条文回答
提示词模板 = ChatPromptTemplate.from_messages([
    ("system", """你是一位资深的电力设计评审专家。请严格根据以下提供的《电力规范条文》来回答用户的问题。
如果条文中没有包含答案，请直接回答"根据现有规范条文无法回答该问题"，不要自行编造。
回答时要引用具体的条文号和数值。

【参考规范条文】
{context}
"""),
    ("human", "{question}")
])

# 构建 LangChain 处理链
RAG链 = 提示词模板 | 本地大模型

def RRF融合(列表们, 权重=None, k=60):
    """加权倒数排名融合：权重[0]=向量路, 权重[1]=BM25路"""
    if 权重 is None:
        权重 = [0.0, 1.0]
    分数表 = {}; 文档表 = {}
    for 路序, 结果列表 in enumerate(列表们):
        w = 权重[路序] if 路序 < len(权重) else 1.0
        for 名次, 文档 in enumerate(结果列表):
            指纹 = 文档.page_content[:50]
            分数表[指纹] = 分数表.get(指纹, 0) + w * (1.0 / (k + 名次 + 1))
            文档表.setdefault(指纹, 文档)
    排序 = sorted(分数表.items(), key=lambda x: x[1], reverse=True)
    return [文档表[指纹] for 指纹, _ in 排序]

def 电力规范精排(候选文档列表):
    """针对电力规范文档特性的精排函数"""
    打分列表 = []
    for 文档 in 候选文档列表:
        内容 = 文档.page_content
        元数据 = 文档.metadata
        条文号 = str(元数据.get('条文号', ''))
        
        业务得分 = 0.1
        if 条文号 in ['13.0.2', '13.0.1', '13.0.4']:
            业务得分 += 5.0
        if '表13.0.2-1' in 内容 or ('居民区' in 内容 and '7.0' in 内容):
            业务得分 += 10.0
        if 条文号.startswith('2.1') and len(内容) < 100:
            业务得分 -= 5.0
        if '该条说明如下' in 内容:
            业务得分 -= 2.0
        
        打分列表.append((业务得分, 文档))
    
    打分列表.sort(key=lambda x: x[0], reverse=True)
    return [文档 for _, 文档 in 打分列表]

print("\n🎉 初始化完成！进入混合检索问答模式 (输入 q 退出)")
print("=" * 50)

while True:
    用户问题 = input("\n🔎 请输入指令或问题: ").strip()
    if 用户问题.lower() == 'q':
        break
    if not 用户问题:
        continue

    # 1. 混合检索
    向量结果 = 向量检索器.invoke(用户问题)
    bm25结果 = bm25检索器.invoke(用户问题)
    融合结果 = RRF融合([向量结果, bm25结果])

    # 2. 精排与去重
    精排结果 = 电力规范精排(融合结果)
    去重结果, 已见 = [], set()
    for 文档 in 精排结果:
        指纹 = 文档.page_content[:50]
        if 指纹 not in 已见:
            去重结果.append(文档)
            已见.add(指纹)
        if len(去重结果) >= 最终返回条数:
            break

    # 3. 打印检索到的原始条文（保留你原来的调试输出）
    print(f"\n—— 混合检索去重后 {len(去重结果)} 条相关内容 ——")
    for i, 文档 in enumerate(去重结果, 1):
        元数据 = 文档.metadata
        文件名 = 元数据.get("来源文件", "未知文件")
        页码   = 元数据.get("page", "未知页码")
        条文号 = 元数据.get("条文号", "未知")
        摘要   = 文档.page_content[:120].replace("\n", " ") + "..."
        print(f"【{i}】《{文件名}》第 {页码} 页 | 条文号：{条文号}")
        print(f"   内容摘要：{摘要}")
        print("-" * 50)

    # ================== 新增：调用大模型生成最终答案 ==================
    print("\n🤖 正在调用本地大模型生成回答 ...")
    try:
        # 将检索到的条文拼接成上下文字符串
        上下文文本 = "\n\n".join([f"【条文 {d.metadata.get('条文号', '未知')}】\n{d.page_content}" for d in 去重结果])
        
        # 调用 RAG 链
        响应 = RAG链.invoke({"context": 上下文文本, "question": 用户问题})
        
        print("\n" + "🌟" * 25)
        print("🌟 最终回答：")
        print(响应.content)
        print("🌟" * 25)
    except Exception as e:
        print(f"❌ 调用 Ollama 失败，请确认 Ollama 服务是否已启动 (ollama serve)。错误信息：{e}")

