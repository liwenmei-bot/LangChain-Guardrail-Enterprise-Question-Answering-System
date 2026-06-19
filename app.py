"""
Gradio 演示界面
运行方式：python app.py
访问：http://localhost:7860
"""

import os
import gradio as gr
from src.rag_pipeline import (
    load_documents, split_documents,
    build_vectorstore, load_vectorstore,
    build_qa_chain, query
)
from src.guardrail import guardrail_pipeline

# ─────────────────────────────────────────────
# 初始化（启动时执行一次）
# ─────────────────────────────────────────────

PERSIST_DIR = "./chroma_db"
DATA_DIR = "./data"

print("[系统] 初始化中...")

# 若向量库已存在则直接加载，否则重新构建（节省 embedding 费用）
if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
    print("[系统] 检测到已有向量库，直接加载")
    vectorstore = load_vectorstore(PERSIST_DIR)
else:
    print("[系统] 未检测到向量库，开始构建")
    docs = load_documents(DATA_DIR)
    chunks = split_documents(docs)
    vectorstore = build_vectorstore(chunks, PERSIST_DIR)

# 构建问答链
qa_chain = build_qa_chain(vectorstore)

# 将 query 包装成简单 callable 供 guardrail 调用
def ask_rag(question: str) -> dict:
    return query(qa_chain, question)

print("[系统] 初始化完成，启动 Gradio 界面")


# ─────────────────────────────────────────────
# Gradio 处理函数
# ─────────────────────────────────────────────

def chat(user_input: str, history: list):
    """
    Gradio ChatInterface 的回调函数
    history 格式：[(用户消息, 助手消息), ...]
    """
    if not user_input.strip():
        return history, "", ""
    
    # 经过双层护栏的完整问答流程
    result = guardrail_pipeline(user_input, ask_rag)
    
    answer = result["answer"]
    
    # 来源展示
    if result["sources"] and not result["blocked"]:
        sources_text = "📄 来源：" + " | ".join(set(result["sources"]))
    elif result["blocked"]:
        sources_text = f"🔒 状态：{result['status']}"
    else:
        sources_text = "📄 来源：知识库（无具体文档定位）"
    
    history.append((user_input, answer))
    return history, "", sources_text


def rebuild_index():
    """重新构建向量库（上传新文档后使用）"""
    global vectorstore, qa_chain
    try:
        docs = load_documents(DATA_DIR)
        chunks = split_documents(docs)
        vectorstore = build_vectorstore(chunks, PERSIST_DIR)
        qa_chain = build_qa_chain(vectorstore)
        return "✅ 知识库重建完成"
    except Exception as e:
        return f"❌ 重建失败：{str(e)}"


# ─────────────────────────────────────────────
# Gradio UI 布局
# ─────────────────────────────────────────────

with gr.Blocks(title="企业知识库问答系统", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # 🏢 企业知识库问答系统
    **技术栈：** LangChain · ChromaDB · OpenAI GPT · Guardrail 双层安全护栏  
    > 所有回答仅基于企业内部知识库，不会编造或引用外部信息
    """)
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=450, label="对话记录")
            
            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="请输入您的问题...",
                    label="输入问题",
                    scale=5
                )
                submit_btn = gr.Button("发送", variant="primary", scale=1)
            
            sources_display = gr.Textbox(label="📚 检索来源", interactive=False)
        
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ 系统管理")
            rebuild_btn = gr.Button("🔄 重建知识库索引", variant="secondary")
            rebuild_output = gr.Textbox(label="操作结果", interactive=False)
            
            gr.Markdown("""
            ### 🛡️ 安全护栏说明
            **输入层检测：**
            - 提示词注入攻击
            - 系统提示探测
            - 超长输入
            
            **输出层检测：**
            - 模型幻觉风险
            - 违规内容输出
            - 系统信息泄露
            """)
    
    # 绑定事件
    history_state = gr.State([])
    
    submit_btn.click(
        fn=chat,
        inputs=[user_input, history_state],
        outputs=[chatbot, user_input, sources_display]
    )
    user_input.submit(
        fn=chat,
        inputs=[user_input, history_state],
        outputs=[chatbot, user_input, sources_display]
    )
    rebuild_btn.click(
        fn=rebuild_index,
        outputs=[rebuild_output]
    )

if __name__ == "__main__":
    demo.launch()

"""
Gradio 演示界面
运行方式：python app.py
访问：http://localhost:7860
"""

import os
import gradio as gr
from src.rag_pipeline import (
    load_documents, split_documents,
    build_vectorstore, load_vectorstore,
    build_qa_chain, query
)
from src.guardrail import guardrail_pipeline

# ─────────────────────────────────────────────
# 初始化（启动时执行一次）
# ─────────────────────────────────────────────

PERSIST_DIR = "./chroma_db"
DATA_DIR = "./data"

print("[系统] 初始化中...")

# 若向量库已存在则直接加载，否则重新构建（节省 embedding 费用）
if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
    print("[系统] 检测到已有向量库，直接加载")
    vectorstore = load_vectorstore(PERSIST_DIR)
else:
    print("[系统] 未检测到向量库，开始构建")
    docs = load_documents(DATA_DIR)
    chunks = split_documents(docs)
    vectorstore = build_vectorstore(chunks, PERSIST_DIR)

# 构建问答链
qa_chain = build_qa_chain(vectorstore)

# 将 query 包装成简单 callable 供 guardrail 调用
def ask_rag(question: str) -> dict:
    return query(qa_chain, question)

print("[系统] 初始化完成，启动 Gradio 界面")


# ─────────────────────────────────────────────
# Gradio 处理函数
# ─────────────────────────────────────────────

def chat(user_input: str, history: list):
    """
    Gradio ChatInterface 的回调函数
    history 格式：[(用户消息, 助手消息), ...]
    """
    if not user_input.strip():
        return history, "", ""
    
    # 经过双层护栏的完整问答流程
    result = guardrail_pipeline(user_input, ask_rag)
    
    answer = result["answer"]
    
    # 来源展示
    if result["sources"] and not result["blocked"]:
        sources_text = "📄 来源：" + " | ".join(set(result["sources"]))
    elif result["blocked"]:
        sources_text = f"🔒 状态：{result['status']}"
    else:
        sources_text = "📄 来源：知识库（无具体文档定位）"
    
    history.append((user_input, answer))
    return history, "", sources_text


def rebuild_index():
    """重新构建向量库（上传新文档后使用）"""
    global vectorstore, qa_chain
    try:
        docs = load_documents(DATA_DIR)
        chunks = split_documents(docs)
        vectorstore = build_vectorstore(chunks, PERSIST_DIR)
        qa_chain = build_qa_chain(vectorstore)
        return "✅ 知识库重建完成"
    except Exception as e:
        return f"❌ 重建失败：{str(e)}"


# ─────────────────────────────────────────────
# Gradio UI 布局
# ─────────────────────────────────────────────

with gr.Blocks(title="企业知识库问答系统", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # 🏢 企业知识库问答系统
    **技术栈：** LangChain · ChromaDB · OpenAI GPT · Guardrail 双层安全护栏  
    > 所有回答仅基于企业内部知识库，不会编造或引用外部信息
    """)
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=450, label="对话记录")
            
            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="请输入您的问题...",
                    label="",
                    scale=5
                )
                submit_btn = gr.Button("发送", variant="primary", scale=1)
            
            sources_display = gr.Textbox(label="📚 检索来源", interactive=False)
        
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ 系统管理")
            rebuild_btn = gr.Button("🔄 重建知识库索引", variant="secondary")
            rebuild_output = gr.Textbox(label="操作结果", interactive=False)
            
            gr.Markdown("""
            ### 🛡️ 安全护栏说明
            **输入层检测：**
            - 提示词注入攻击
            - 系统提示探测
            - 超长输入
            
            **输出层检测：**
            - 模型幻觉风险
            - 违规内容输出
            - 系统信息泄露
            """)
    
    # 绑定事件
    history_state = gr.State([])
    
    submit_btn.click(
        fn=chat,
        inputs=[user_input, history_state],
        outputs=[chatbot, user_input, sources_display]
    )
    user_input.submit(
        fn=chat,
        inputs=[user_input, history_state],
        outputs=[chatbot, user_input, sources_display]
    )
    rebuild_btn.click(
        fn=rebuild_index,
        outputs=[rebuild_output]
    )

if __name__ == "__main__":
    demo.launch()
