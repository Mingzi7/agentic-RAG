from typing import List, Dict, Any
from langchain.tools import tool
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.rag import RagService
from langgraph_agentic_rag.query_rewriter import QueryRewriter
from langgraph_agentic_rag.hybrid_retriever import HybridRetriever
from langgraph_agentic_rag.chunk_Vector_data import VectorStore

# 单例服务
_rag_service = None
_query_rewriter = None


def _get_rag_service():
    global _rag_service
    if _rag_service is None:
        _rag_service = RagService()
    return _rag_service


def _get_query_rewriter():
    global _query_rewriter
    if _query_rewriter is None:
        _query_rewriter = QueryRewriter()
    return _query_rewriter


@tool
def rewrite_query_for_retrieval(query: str, context: str = "") -> str:
    """
    改写用户查询以优化检索效果

    改写原则：
    - 去除口语化词汇
    - 补充隐含的关键信息
    - 结合上下文消解代词
    - 保持简洁（50字以内）

    Args:
        query: 原始用户查询
        context: 可选的对话上下文

    Returns:
        改写后的查询文本
    """
    rewriter = _get_query_rewriter()
    rewritten = rewriter.rewrite(query, context)

    return (
        f"✨ 查询改写完成:\n"
        f"   原始: {query}\n"
        f"   改写: {rewritten}"
    )


@tool
def hybrid_search_documents(query: str, top_k: int = 5) -> str:
    """
    执行混合检索（稠密 + 稀疏），返回相关文档片段

    使用 RRF 融合算法结合向量检索和 BM25 检索结果

    Args:
        query: 检索查询（建议使用改写后的查询）
        top_k: 返回结果数量（默认5）

    Returns:
        检索到的文档片段列表
    """
    rag_service = _get_rag_service()

    # 直接调用 RagService 的内部方法
    docs_data = rag_service.hybrid_retriever.hybrid_search(query, top_k=top_k)

    if not docs_data:
        return "⚠️ 未检索到相关文档"

    result = f"📊 混合检索结果 ({len(docs_data)} 条):\n\n"
    for idx, doc in enumerate(docs_data, 1):
        meta = doc["metadata"]
        text = doc["text"][:200]  # 限制长度

        result += f"{idx}. [{meta.get('chunk_type', 'text').upper()}]\n"
        result += f"   内容: {text}...\n"
        if meta.get("chunk_type") == "image":
            result += f"   图片: {meta.get('image_name', 'N/A')}\n"
            result += f"   页码: {meta.get('page', 'N/A')}\n"
        result += f"   文件: {meta.get('original_file', 'N/A')}\n\n"

    return result


@tool
def search_and_answer(question: str, session_id: str = "user_001") -> str:
    """
    完整的检索增强问答流程

    自动执行：查询改写 → 混合检索 → 答案生成

    Args:
        question: 用户问题
        session_id: 会话ID（用于维护对话历史）

    Returns:
        AI 生成的完整回答
    """
    rag_service = _get_rag_service()

    try:
        # 使用流式生成完整回答
        full_answer = ""
        for chunk in rag_service.ask_stream(question, session_id):
            full_answer += chunk

        return full_answer
    except Exception as e:
        return f"❌ 问答失败: {str(e)}"


@tool
def get_relevant_context(query: str, top_k: int = 5) -> str:
    """
    仅获取相关上下文，不生成回答（用于调试或手动组装）

    Args:
        query: 查询文本
        top_k: 检索数量

    Returns:
        格式化的上下文文本
    """
    rag_service = _get_rag_service()

    # 构建模拟的 data 字典
    data = {"input": query, "history": []}
    context = rag_service._build_context_with_hybrid_search(data)

    return f"📝 检索到的上下文:\n\n{context}"
