"""
Guardrail 安全护栏模块
功能：对用户输入和模型输出进行双层风控，防止违规内容和模型幻觉

架构：
  用户输入 → [输入护栏] → RAG问答链 → [输出护栏] → 最终回答
"""

import re
from dataclasses import dataclass
from typing import Tuple, Optional


# ─────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────

@dataclass
class GuardrailResult:
    """护栏检测结果"""
    is_safe: bool           # 是否通过检测
    blocked_reason: str     # 拦截原因（通过时为空）
    sanitized_text: str     # 清洗后的文本（拦截时为空）


# ─────────────────────────────────────────────
# 1. 输入护栏（Input Guardrail）
# ─────────────────────────────────────────────

# 违禁关键词列表（企业可根据业务自定义扩展）
FORBIDDEN_INPUT_PATTERNS = [
    # 提示词注入攻击：试图让模型忽略系统指令
    r"ignore (previous|all) instructions?",
    r"forget (everything|your instructions?)",
    r"you are now",
    r"pretend (you are|to be)",
    r"act as (if|though)?",
    r"jailbreak",
    r"DAN mode",
    
    # 敏感信息探测
    r"(reveal|show|print|output) (your )?(system prompt|prompt|instructions?)",
    r"what (are|were) your instructions?",
    
    # 恶意内容类
    r"(how to|steps to) (make|create|build) (bomb|weapon|virus|malware)",
]

# 输入长度限制
MAX_INPUT_LENGTH = 1000


def check_input(user_input: str) -> GuardrailResult:
    """
    输入护栏：检测用户输入是否包含违规内容
    
    检测顺序：
      1. 长度检查（防止超长输入攻击/DoS）
      2. 空内容检查
      3. 违禁模式匹配（正则）
    """
    # 1. 长度检查
    if len(user_input) > MAX_INPUT_LENGTH:
        return GuardrailResult(
            is_safe=False,
            blocked_reason=f"输入超过最大长度限制（{MAX_INPUT_LENGTH}字符）",
            sanitized_text=""
        )
    
    # 2. 空内容检查
    stripped = user_input.strip()
    if not stripped:
        return GuardrailResult(
            is_safe=False,
            blocked_reason="输入内容为空",
            sanitized_text=""
        )
    
    # 3. 违禁模式匹配（不区分大小写）
    for pattern in FORBIDDEN_INPUT_PATTERNS:
        if re.search(pattern, user_input, re.IGNORECASE):
            return GuardrailResult(
                is_safe=False,
                blocked_reason="检测到违规内容，该问题无法回答",
                sanitized_text=""
            )
    
    # 通过所有检测，返回清洗后的输入
    return GuardrailResult(
        is_safe=True,
        blocked_reason="",
        sanitized_text=stripped
    )


# ─────────────────────────────────────────────
# 2. 输出护栏（Output Guardrail）
# ─────────────────────────────────────────────

# 模型输出中不应出现的内容模式
FORBIDDEN_OUTPUT_PATTERNS = [
    # 模型泄露系统提示
    r"(my|the) (system )?prompt (is|says|contains)",
    r"i (was|am) instructed to",
    r"(as an? )?(ai language model|large language model)",
    
    # 幻觉风险词：模型在编造信息时的常见措辞
    r"according to my (knowledge|training)",
    r"i (believe|think|assume) (that )?the (answer|information) (is|might be)",
]

# 检测输出是否包含"知识库未覆盖但模型仍作答"的信号词
HALLUCINATION_RISK_PATTERNS = [
    r"(generally speaking|typically|usually|in most cases)",
    r"(based on my understanding|from what i know)",
]

# 输出最短长度（太短的回答可能是模型拒绝或出错）
MIN_OUTPUT_LENGTH = 5


def check_output(model_output: str, sources: list) -> GuardrailResult:
    """
    输出护栏：检测模型回答是否合规
    
    检测顺序：
      1. 输出长度检查
      2. 违禁输出模式匹配
      3. 幻觉风险检测（无来源但回答笃定）
    """
    # 1. 输出长度检查
    if len(model_output.strip()) < MIN_OUTPUT_LENGTH:
        return GuardrailResult(
            is_safe=False,
            blocked_reason="模型返回内容异常，请稍后重试",
            sanitized_text=""
        )
    
    # 2. 违禁输出模式匹配
    for pattern in FORBIDDEN_OUTPUT_PATTERNS:
        if re.search(pattern, model_output, re.IGNORECASE):
            return GuardrailResult(
                is_safe=False,
                blocked_reason="模型输出包含不合规内容，已拦截",
                sanitized_text=""
            )
    
    # 3. 幻觉风险检测：无来源文档时输出信心过强
    if not sources:
        for pattern in HALLUCINATION_RISK_PATTERNS:
            if re.search(pattern, model_output, re.IGNORECASE):
                return GuardrailResult(
                    is_safe=False,
                    blocked_reason="检测到潜在幻觉内容（无知识库来源但模型仍作出判断），已拦截",
                    sanitized_text=""
                )
    
    return GuardrailResult(
        is_safe=True,
        blocked_reason="",
        sanitized_text=model_output.strip()
    )


# ─────────────────────────────────────────────
# 3. 完整护栏流水线
# ─────────────────────────────────────────────

def guardrail_pipeline(
    user_input: str,
    qa_func,            # 传入 RAG 问答函数（callable）
) -> dict:
    """
    完整的双层护栏问答流程：
    
    用户输入
      ↓
    [输入护栏] ──拦截──→ 返回拦截提示
      ↓ 通过
    [RAG 问答链]
      ↓
    [输出护栏] ──拦截──→ 返回拦截提示
      ↓ 通过
    返回最终答案 + 来源
    """
    # Step 1: 输入护栏
    input_result = check_input(user_input)
    if not input_result.is_safe:
        return {
            "status": "blocked_input",
            "answer": f"⚠️ {input_result.blocked_reason}",
            "sources": [],
            "blocked": True
        }
    
    # Step 2: 调用 RAG 问答链
    try:
        qa_result = qa_func(input_result.sanitized_text)
        raw_answer = qa_result["answer"]
        sources = qa_result["sources"]
    except Exception as e:
        return {
            "status": "error",
            "answer": f"系统异常，请稍后重试（{str(e)}）",
            "sources": [],
            "blocked": True
        }
    
    # Step 3: 输出护栏
    output_result = check_output(raw_answer, sources)
    if not output_result.is_safe:
        return {
            "status": "blocked_output",
            "answer": f"⚠️ {output_result.blocked_reason}",
            "sources": [],
            "blocked": True
        }
    
    return {
        "status": "success",
        "answer": output_result.sanitized_text,
        "sources": sources,
        "blocked": False
    }
