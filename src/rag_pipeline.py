"""
RAG Pipeline 核心模块
功能：文档加载 → 切片 → 向量化 → 存入ChromaDB → 检索 → 生成回答
LLM：阿里云通义千问 qwen-max（通过 DASHSCOPE_API_KEY 调用）
"""

import os
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# ─────────────────────────────────────────────
# 1. 文档加载与切片
# ─────────────────────────────────────────────

def load_documents(data_dir: str) -> list:
    """
    从目录加载所有 .txt 文档
    DirectoryLoader 会递归遍历目录，TextLoader 逐文件读取
    """
    loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    print(f"[RAG] 加载文档数量：{len(documents)}")
    return documents


def split_documents(documents: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    将长文档切分成小块（chunk）

    chunk_size=500：每块最多500个字符
    chunk_overlap=50：相邻块之间重叠50字符，避免语义被硬截断

    RecursiveCharacterTextSplitter 优先按段落→句子→字符依次切分，保持语义完整
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"[RAG] 切分后块数量：{len(chunks)}")
    return chunks


# ─────────────────────────────────────────────
# 2. 向量库构建与加载
# ─────────────────────────────────────────────

def _get_embeddings():
    """
    获取阿里云 Embedding 模型
    读取系统环境变量 DASHSCOPE_API_KEY
    """
    return DashScopeEmbeddings(
        model="text-embedding-v2",
        dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY")
    )


def build_vectorstore(chunks: list, persist_dir: str = "./chroma_db") -> Chroma:
    """
    将文本块向量化并存入 ChromaDB（本地持久化）

    DashScopeEmbeddings 调用阿里云 text-embedding-v2 将文本转成向量
    Chroma 将向量保存到本地磁盘，下次启动无需重新构建
    """
    embeddings = _get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    print(f"[RAG] 向量库构建完成，保存至：{persist_dir}")
    return vectorstore


def load_vectorstore(persist_dir: str = "./chroma_db") -> Chroma:
    """
    从磁盘加载已有向量库（无需重新 embedding，节省费用）
    """
    embeddings = _get_embeddings()
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
    print(f"[RAG] 向量库加载完成，来源：{persist_dir}")
    return vectorstore


# ─────────────────────────────────────────────
# 3. 构建 RAG 问答链
# ─────────────────────────────────────────────

# 自定义 Prompt：要求模型仅根据检索到的上下文回答，减少幻觉
RAG_PROMPT_TEMPLATE = """你是一个企业内部知识库助手，只能根据以下提供的上下文内容回答问题。
如果上下文中没有相关信息，请回答"我在知识库中未找到相关信息，请联系人工客服"，不要编造答案。

上下文：
{context}

问题：{question}

回答："""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)


def build_qa_chain(vectorstore: Chroma, model_name: str = "qwen-max") -> RetrievalQA:
    """
    构建 RAG 问答链：检索器 + 通义千问 LLM

    RetrievalQA 工作流程：
      用户问题 → Retriever 检索 Top-3 相关文档块 → 拼入 Prompt → LLM 生成回答

    search_kwargs={"k": 3}：每次检索返回最相关的3个文档块
    chain_type="stuff"：将所有检索结果直接拼接送给LLM
    """
    llm = ChatTongyi(
        model_name=model_name,          # qwen-max
        temperature=0,                  # temperature=0 使回答更确定，减少随意发挥
        max_tokens=512,
        dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY")
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",       # 余弦相似度检索
        search_kwargs={"k": 3}
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,   # 返回检索到的原始文档，方便溯源
        chain_type_kwargs={"prompt": RAG_PROMPT}
    )
    return qa_chain


def query(qa_chain: RetrievalQA, question: str) -> dict:
    """
    执行一次问答，返回答案和来源文档
    """
    result = qa_chain.invoke({"query": question})
    return {
        "answer": result["result"],
        "sources": [doc.metadata.get("source", "未知") for doc in result["source_documents"]]
    }
