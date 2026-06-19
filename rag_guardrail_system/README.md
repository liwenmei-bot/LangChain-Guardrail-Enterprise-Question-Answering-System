# 企业知识库问答系统
> LangChain + ChromaDB + OpenAI + Guardrail 双层安全护栏

## 项目架构

```
用户输入
   ↓
[输入护栏] → 拦截提示词注入 / 违规内容 / 超长输入
   ↓ 通过
[RAG 检索链]
   ├── ChromaDB 向量库检索 Top-3 相关文档块
   └── GPT-3.5 结合上下文生成回答
   ↓
[输出护栏] → 拦截幻觉风险 / 系统信息泄露 / 违规输出
   ↓ 通过
最终回答 + 来源溯源
```

## 文件结构

```
rag_guardrail_system/
├── app.py                  # Gradio 演示界面（主入口）
├── requirements.txt        # 依赖包
├── data/                   # 知识库文档目录（放 .txt 文件）
│   └── company_policy.txt  # 示例：企业制度文档
├── chroma_db/              # 向量库持久化目录（自动生成）
└── src/
    ├── rag_pipeline.py     # RAG 核心：加载→切片→向量化→检索→生成
    └── guardrail.py        # 双层安全护栏：输入检测 + 输出检测
```

## 快速启动

### 第一步：安装依赖
```bash
pip install -r requirements.txt
```

### 第二步：配置 OpenAI API Key
```bash
# macOS / Linux
export OPENAI_API_KEY="sk-xxxxxxxxxxxxxxxx"

# Windows PowerShell
$env:OPENAI_API_KEY = "sk-xxxxxxxxxxxxxxxx"
```

### 第三步：添加知识库文档
将企业内部文档（.txt 格式）放入 `data/` 目录

### 第四步：启动系统
```bash
python app.py
```
访问 http://localhost:7860 即可使用

---

## 核心技术解析（面试要点）

### 1. RAG 检索增强生成
**问题**：LLM 存在知识滞后（训练截止日期）和幻觉（编造内容）问题  
**方案**：将企业私有文档向量化存入数据库，用户提问时先检索最相关的文档块，再让 LLM 基于真实上下文回答  
**效果**：回答可溯源，有效减少幻觉

### 2. 文档切片策略
使用 `RecursiveCharacterTextSplitter`，chunk_size=500，overlap=50  
- overlap 设计：避免关键信息被硬截断在两个 chunk 边界
- 切片越小：检索精度高，但单块信息量少；越大：信息完整，但噪声多

### 3. 双层 Guardrail
- **输入层**：正则匹配提示词注入（如 "ignore previous instructions"）、系统提示探测、超长输入
- **输出层**：检测幻觉风险信号词、系统信息泄露、异常短回答
- **工程价值**：满足企业合规要求，防止 LLM 被滥用或输出敏感信息

### 4. 向量库持久化
首次构建后保存到本地 `chroma_db/`，重启无需重新 embedding，节省 API 费用

---

## 可扩展方向
- 支持 PDF / Word 文档格式（替换 TextLoader）
- 接入 Reranker 模型（如 BGE-Reranker）提升检索精度
- 添加对话历史记忆（ConversationBufferMemory）
- 替换 OpenAI 为本地 Ollama 模型（零成本）
