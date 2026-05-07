from typing import TypedDict, List, Optional, Annotated, Literal
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
import langgraph_agentic_rag.config_data as config
import sys
from pathlib import Path
import time
import json

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.rag import RagService
from langgraph_agentic_rag.tools.intent_tools import classify_query_intent
from langgraph_agentic_rag.tools.retrieval_tools import rewrite_query_for_retrieval, hybrid_search_documents, search_and_answer
from langgraph_agentic_rag.tools.image_tools import search_images_by_text, get_images_for_answer


# ==================== State 定义 ====================
class AgentState(TypedDict):
    """Agent 状态定义（增强版）"""
    messages: Annotated[List[BaseMessage], add_messages]
    user_input: str
    intent: Optional[str]
    rewritten_query: Optional[str]
    retrieved_docs: List[dict]
    retrieved_images: List[dict]
    answer: str
    session_id: str
    needs_image: bool
    answer_tokens: List[str]
    error: Optional[str]
    step_log: List[str]
    execution_time: dict
    needs_reflection: bool
    reflection_suggestion: Optional[str]
    retry_count: int


# ==================== 延迟初始化服务 ====================
rag_service = None
llm = None

def _get_rag_service():
    """懒加载 RagService"""
    global rag_service
    if rag_service is None:
        rag_service = RagService()
    return rag_service

def _get_llm():
    """懒加载 LLM"""
    global llm
    if llm is None:
        llm = ChatTongyi(
            model=config.MODEL_MAX,
            dashscope_api_key=config.QWEN_MAX_API_KEY,
            temperature=0.1,
            max_tokens=2000,
        )
    return llm


# ==================== Node 函数 ====================
def intent_router_node(state: AgentState) -> dict:
    """
    意图路由节点：判断用户意图并决定后续流程

    支持的意图：
    - TEXT_QA: 纯文本回答
    - IMAGE_SEARCH: 图片搜索
    - HYBRID: 混合检索（文本+图片）
    """
    start_time = time.time()
    print(f"\n🔍 [Intent Router] 分析用户意图...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})

    try:
        result = classify_query_intent.invoke({"query": state["user_input"]})

        if "IMAGE_SEARCH" in result:
            state["intent"] = "IMAGE_SEARCH"
            state["needs_image"] = True
            print(f"   ✅ 意图: IMAGE_SEARCH (需要图片)")
            step_log.append(f"[{time.strftime('%H:%M:%S')}] 意图识别: IMAGE_SEARCH")
        else:
            image_keywords = ["图", "图片", "照片", "表格", "图表", "印章"]
            if any(kw in state["user_input"] for kw in image_keywords):
                state["intent"] = "HYBRID"
                state["needs_image"] = True
                print(f"   ✅ 意图: HYBRID (混合检索)")
                step_log.append(f"[{time.strftime('%H:%M:%S')}] 意图识别: HYBRID")
            else:
                state["intent"] = "TEXT_QA"
                state["needs_image"] = False
                print(f"   ✅ 意图: TEXT_QA (纯文本)")
                step_log.append(f"[{time.strftime('%H:%M:%S')}] 意图识别: TEXT_QA")

        execution_time["intent_router"] = time.time() - start_time

    except Exception as e:
        error_msg = f"意图分类失败: {str(e)}"
        print(f"   ⚠️ {error_msg}，默认使用 TEXT_QA")
        state["intent"] = "TEXT_QA"
        state["needs_image"] = False
        state["error"] = error_msg
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ⚠️ {error_msg}")
        execution_time["intent_router"] = time.time() - start_time

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


def query_rewrite_node(state: AgentState) -> dict:
    """
    查询改写节点：优化用户查询以提升检索效果
    """
    start_time = time.time()
    print(f"\n✏️ [Query Rewriter] 改写查询...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})

    try:
        result = rewrite_query_for_retrieval.invoke({
            "query": state["user_input"],
            "context": ""
        })

        if "改写:" in result:
            rewritten = result.split("改写:")[-1].strip()
        else:
            rewritten = state["user_input"]

        state["rewritten_query"] = rewritten
        print(f"   原始: {state['user_input']}")
        print(f"   改写: {rewritten}")
        step_log.append(f"[{time.strftime('%H:%M:%S')}] 查询改写: {rewritten[:50]}...")
        execution_time["query_rewrite"] = time.time() - start_time

    except Exception as e:
        error_msg = f"查询改写失败: {str(e)}"
        print(f"   ⚠️ {error_msg}，使用原始查询")
        state["rewritten_query"] = state["user_input"]
        state["error"] = error_msg
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ⚠️ {error_msg}")
        execution_time["query_rewrite"] = time.time() - start_time

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


def hybrid_retrieve_node(state: AgentState) -> dict:
    """
    混合检索节点：执行稠密+稀疏检索，获取相关文档
    """
    start_time = time.time()
    print(f"\n📊 [Hybrid Retriever] 执行混合检索...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})

    try:
        query = state.get("rewritten_query", state["user_input"])
        service = _get_rag_service()
        docs_data = service.hybrid_retriever.hybrid_search(query, top_k=5)

        state["retrieved_docs"] = [
            {
                "text": doc["text"],
                "metadata": doc.get("metadata", {}),
                "score": doc.get("score", 0)
            }
            for doc in docs_data
        ]

        print(f"   ✅ 检索完成，找到 {len(docs_data)} 条相关文档")
        step_log.append(f"[{time.strftime('%H:%M:%S')}] 混合检索: {len(docs_data)} 条结果")
        execution_time["hybrid_retrieve"] = time.time() - start_time

    except Exception as e:
        error_msg = f"检索失败: {str(e)}"
        print(f"   ❌ {error_msg}")
        state["retrieved_docs"] = []
        state["error"] = error_msg
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ❌ {error_msg}")
        execution_time["hybrid_retrieve"] = time.time() - start_time

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


def image_search_node(state: AgentState) -> dict:
    """
    图片搜索节点：根据意图执行图片检索
    """
    start_time = time.time()
    print(f"\n🖼️ [Image Searcher] 搜索相关图片...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})

    try:
        service = _get_rag_service()
        if state["intent"] == "IMAGE_SEARCH":
            result = service.search_images(
                query=state["user_input"],
                top_k=5
            )
            search_type = "以文搜图"
        else:
            result = service.get_relevant_images_for_answer(
                query=state["user_input"],
                top_k=3
            )
            search_type = "问答配图"

        state["retrieved_images"] = result
        print(f"   ✅ 图片搜索完成，找到 {len(result)} 张图片")
        step_log.append(f"[{time.strftime('%H:%M:%S')}] {search_type}: {len(result)} 张图片")
        execution_time["image_search"] = time.time() - start_time

    except Exception as e:
        error_msg = f"图片搜索失败: {str(e)}"
        print(f"   ❌ {error_msg}")
        state["retrieved_images"] = []
        state["error"] = error_msg
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ❌ {error_msg}")
        execution_time["image_search"] = time.time() - start_time

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


def answer_generate_node(state: AgentState) -> dict:
    """
    答案生成节点：基于检索结果生成最终回答（支持流式）
    """
    start_time = time.time()
    print(f"\n🤖 [Answer Generator] 生成回答...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})

    try:
        context_parts = []

        if state.get("retrieved_docs"):
            for idx, doc in enumerate(state["retrieved_docs"], 1):
                if isinstance(doc, dict) and "text" in doc:
                    meta = doc.get("metadata", {})
                    source_info = ""
                    if meta.get("original_file"):
                        source_info = f" [来源: {meta['original_file']}"
                        if meta.get("page"):
                            source_info += f", 页码: {meta['page']}"
                        source_info += "]"
                    context_parts.append(f"[文档{idx}]{source_info}\n{doc['text']}")

        if state.get("retrieved_images"):
            context_parts.append("\n【相关图片】")
            for idx, img in enumerate(state["retrieved_images"], 1):
                if isinstance(img, dict):
                    img_info = f"图片{idx}: {img.get('image_name', 'N/A')}"
                    if img.get('description'):
                        img_info += f"\n描述: {img['description'][:200]}"
                    if img.get('ocr_text'):
                        img_info += f"\n文字: {img['ocr_text'][:200]}"
                    context_parts.append(img_info)

        context = "\n\n".join(context_parts) if context_parts else "无相关参考资料"

        system_prompt = f"""你是一个专业的多模态文档助手。请根据以下参考资料回答用户问题。

参考资料：
{context}

回答要求：
1. 严格基于参考资料，不要编造信息
2. 如果资料不足，如实告知用户
3. 回答要清晰、简洁、有条理
4. 在答案末尾标注信息来源，如 [来源: 文档名, 页码]
5. 如果涉及图片，要说明图片内容和位置
"""

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])

        current_llm = _get_llm()
        chain = prompt | current_llm

        answer_tokens = []
        full_answer = ""
        for chunk in chain.stream({"input": state["user_input"]}):
            if hasattr(chunk, 'content') and chunk.content:
                answer_tokens.append(chunk.content)
                full_answer += chunk.content

        state["answer"] = full_answer
        state["answer_tokens"] = answer_tokens

        elapsed = time.time() - start_time
        print(f"   ✅ 回答生成完成 (长度: {len(full_answer)} 字符, 耗时: {elapsed:.2f}s)")
        step_log.append(f"[{time.strftime('%H:%M:%S')}] 答案生成完成 ({len(full_answer)}字符)")
        execution_time["answer_generate"] = elapsed

    except Exception as e:
        error_msg = f"答案生成失败: {str(e)}"
        print(f"   ❌ {error_msg}")
        state["answer"] = f"抱歉，生成回答时出现错误: {str(e)}"
        state["answer_tokens"] = []
        state["error"] = error_msg
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ❌ {error_msg}")
        execution_time["answer_generate"] = time.time() - start_time

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


def direct_answer_node(state: AgentState) -> dict:
    """
    直接回答节点：对于简单问题，直接调用 RAG 服务
    """
    start_time = time.time()
    print(f"\n⚡ [Direct Answer] 直接调用 RAG 服务...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})

    try:
        service = _get_rag_service()
        full_answer = ""
        for chunk in service.ask_stream(
                state["user_input"],
                session_id=state.get("session_id", "user_001")
        ):
            full_answer += chunk

        state["answer"] = full_answer
        state["answer_tokens"] = [full_answer]

        elapsed = time.time() - start_time
        print(f"   ✅ 直接回答完成 (耗时: {elapsed:.2f}s)")
        step_log.append(f"[{time.strftime('%H:%M:%S')}] 直接回答完成")
        execution_time["direct_answer"] = elapsed

    except Exception as e:
        error_msg = f"直接回答失败: {str(e)}"
        print(f"   ❌ {error_msg}")
        state["answer"] = f"抱歉，处理问题时出现错误: {str(e)}"
        state["answer_tokens"] = []
        state["error"] = error_msg
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ❌ {error_msg}")
        execution_time["direct_answer"] = time.time() - start_time

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


def reflection_node(state: AgentState) -> dict:
    """
    反思节点：评估答案质量，决定是否需要重新检索或补充信息
    """
    start_time = time.time()
    print(f"\n🤔 [Reflection] 评估答案质量...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})

    reflection_prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个答案质量评估专家。请评估给定的答案是否充分回答了用户问题。

评估标准：
1. 完整性：答案是否覆盖了问题的所有方面
2. 准确性：答案是否基于提供的参考资料
3. 清晰度：答案是否易于理解

如果答案质量不足，指出缺失的信息类型。

请只输出 JSON 格式：
{{
    "quality_score": 0-10的分数,
    "is_sufficient": true/false,
    "missing_info": "缺失的信息描述，如果没有则留空",
    "suggestion": "改进建议"
}}"""),
        ("human", """用户问题：{question}

参考资料数量：
- 文档: {doc_count} 条
- 图片: {image_count} 张

生成的答案：
{answer}""")
    ])

    try:
        current_llm = _get_llm()
        chain = reflection_prompt | current_llm

        result = chain.invoke({
            "question": state["user_input"],
            "doc_count": len(state.get("retrieved_docs", [])),
            "image_count": len(state.get("retrieved_images", [])),
            "answer": state["answer"]
        })

        reflection_data = json.loads(result.content.strip())

        quality_score = reflection_data.get("quality_score", 0)
        is_sufficient = reflection_data.get("is_sufficient", False)

        print(f"   质量评分: {quality_score}/10")
        print(f"   是否充分: {'✅' if is_sufficient else '❌'}")

        step_log.append(f"[{time.strftime('%H:%M:%S')}] 质量评估: {quality_score}/10")

        if not is_sufficient and quality_score < 6:
            print(f"   ⚠️ 答案质量不足，建议: {reflection_data.get('suggestion')}")
            step_log.append(f"[{time.strftime('%H:%M:%S')}] ⚠️ 需要重新检索")

            state["needs_reflection"] = True
            state["reflection_suggestion"] = reflection_data.get("suggestion", "")
        else:
            state["needs_reflection"] = False

        execution_time["reflection"] = time.time() - start_time

    except Exception as e:
        error_msg = f"反思评估失败: {str(e)}"
        print(f"   ⚠️ {error_msg}")
        state["needs_reflection"] = False
        state["reflection_suggestion"] = None
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ⚠️ {error_msg}")
        execution_time["reflection"] = time.time() - start_time

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


def retry_with_enhanced_context(state: AgentState) -> dict:
    """
    重试节点：基于反思建议，使用增强的上下文重新检索
    """
    start_time = time.time()
    print(f"\n🔄 [Retry] 基于反思建议重新检索...")

    step_log = state.get("step_log", [])
    execution_time = state.get("execution_time", {})
    retry_count = state.get("retry_count", 0)

    if retry_count >= 2:
        print(f"   ⚠️ 已达到最大重试次数 ({retry_count})，停止重试")
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ⚠️ 达到最大重试次数")
        state["needs_reflection"] = False
        return state

    suggestion = state.get("reflection_suggestion", "")
    enhanced_query = f"{state['user_input']} {suggestion}"

    print(f"   原始查询: {state['user_input']}")
    print(f"   增强查询: {enhanced_query}")

    step_log.append(f"[{time.strftime('%H:%M:%S')}] 重试 #{retry_count + 1}: {enhanced_query[:50]}...")

    try:
        service = _get_rag_service()
        docs_data = service.hybrid_retriever.hybrid_search(enhanced_query, top_k=5)

        state["retrieved_docs"] = [
            {
                "text": doc["text"],
                "metadata": doc.get("metadata", {}),
                "score": doc.get("score", 0)
            }
            for doc in docs_data
        ]

        state["retry_count"] = retry_count + 1
        state["needs_reflection"] = False

        print(f"   ✅ 重新检索完成，找到 {len(docs_data)} 条文档")
        step_log.append(f"[{time.strftime('%H:%M:%S')}] 重新检索: {len(docs_data)} 条结果")
        execution_time["retry"] = time.time() - start_time

    except Exception as e:
        error_msg = f"重试检索失败: {str(e)}"
        print(f"   ❌ {error_msg}")
        state["error"] = error_msg
        step_log.append(f"[{time.strftime('%H:%M:%S')}] ❌ {error_msg}")
        execution_time["retry"] = time.time() - start_time
        state["needs_reflection"] = False

    state["step_log"] = step_log
    state["execution_time"] = execution_time
    return state


# ==================== 路由函数 ====================
def route_after_intent(state: AgentState) -> Literal["query_rewrite", "image_search", "direct_answer"]:
    """根据意图决定下一步"""
    if state["intent"] == "IMAGE_SEARCH":
        return "image_search"
    elif state["intent"] == "HYBRID":
        return "query_rewrite"
    else:
        return "direct_answer"


def route_after_retrieve(state: AgentState) -> Literal["image_search", "answer_generate"]:
    """检索后决定是否需要图片"""
    if state.get("needs_image", False):
        return "image_search"
    else:
        return "answer_generate"


def route_after_answer(state: AgentState) -> Literal["reflection", END]:
    """决定是否需要反思"""
    retry_count = state.get("retry_count", 0)
    if retry_count >= 2:
        return END
    return "reflection"


def route_after_reflection(state: AgentState) -> Literal["retry_with_enhanced_context", END]:
    """根据反思结果决定下一步"""
    if state.get("needs_reflection", False):
        return "retry_with_enhanced_context"
    else:
        return END


# ==================== 构建 Graph ====================
def build_agentic_rag_graph():
    """构建 LangGraph 工作流（增强版）"""

    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("intent_router", intent_router_node)
    workflow.add_node("query_rewrite", query_rewrite_node)
    workflow.add_node("hybrid_retrieve", hybrid_retrieve_node)
    workflow.add_node("image_search", image_search_node)
    workflow.add_node("answer_generate", answer_generate_node)
    workflow.add_node("direct_answer", direct_answer_node)
    workflow.add_node("reflection", reflection_node)
    workflow.add_node("retry_with_enhanced_context", retry_with_enhanced_context)

    # 设置入口点
    workflow.add_edge(START, "intent_router")

    # 意图路由
    workflow.add_conditional_edges(
        "intent_router",
        route_after_intent,
        {
            "query_rewrite": "query_rewrite",
            "image_search": "image_search",
            "direct_answer": "direct_answer"
        }
    )

    # 查询改写 -> 混合检索
    workflow.add_edge("query_rewrite", "hybrid_retrieve")

    # 混合检索后决定是否搜索图片
    workflow.add_conditional_edges(
        "hybrid_retrieve",
        route_after_retrieve,
        {
            "image_search": "image_search",
            "answer_generate": "answer_generate"
        }
    )

    # 图片搜索 -> 答案生成
    workflow.add_edge("image_search", "answer_generate")

    # 直接回答 -> END
    workflow.add_edge("direct_answer", END)

    # 答案生成 -> 反思或直接结束
    workflow.add_conditional_edges(
        "answer_generate",
        route_after_answer,
        {
            "reflection": "reflection",
            "END": END
        }
    )

    # 反思 -> 重试或结束
    workflow.add_conditional_edges(
        "reflection",
        route_after_reflection,
        {
            "retry_with_enhanced_context": "retry_with_enhanced_context",
            "END": END
        }
    )

    # 重试 -> 答案生成（形成循环）
    workflow.add_edge("retry_with_enhanced_context", "answer_generate")

    # 编译 Graph
    app = workflow.compile()

    return app


# ==================== 主应用 ====================
class AgenticRAGApp:
    """Agentic RAG 应用封装（增强版）"""

    def __init__(self):
        self.app = build_agentic_rag_graph()
        print("✅ Agentic RAG Graph 初始化完成")

    def ask(self, question: str, session_id: str = "user_001") -> dict:
        """
        单次提问接口（返回完整信息）

        Args:
            question: 用户问题
            session_id: 会话ID

        Returns:
            包含答案、执行日志、性能数据的字典
        """
        initial_state = {
            "messages": [HumanMessage(content=question)],
            "user_input": question,
            "intent": "",
            "rewritten_query": "",
            "retrieved_docs": [],
            "retrieved_images": [],
            "answer": "",
            "answer_tokens": [],
            "session_id": session_id,
            "needs_image": False,
            "error": None,
            "step_log": [],
            "execution_time": {},
            "needs_reflection": False,
            "reflection_suggestion": None,
            "retry_count": 0
        }

        final_state = self.app.invoke(initial_state)

        total_time = sum(final_state.get("execution_time", {}).values())

        return {
            "answer": final_state["answer"],
            "intent": final_state.get("intent"),
            "step_log": final_state.get("step_log", []),
            "execution_time": final_state.get("execution_time", {}),
            "total_time": total_time,
            "has_error": final_state.get("error") is not None,
            "error": final_state.get("error"),
            "retrieved_docs_count": len(final_state.get("retrieved_docs", [])),
            "retrieved_images_count": len(final_state.get("retrieved_images", [])),
            "retry_count": final_state.get("retry_count", 0),
            "quality_assessed": final_state.get("needs_reflection") is not None
        }

    def ask_stream(self, question: str, session_id: str = "user_001"):
        """
        流式提问接口（逐步输出每个节点的状态和最终答案的token）

        Args:
            question: 用户问题
            session_id: 会话ID

        Yields:
            执行状态信息或最终答案的每个 token
        """
        initial_state = {
            "messages": [HumanMessage(content=question)],
            "user_input": question,
            "intent": "",
            "rewritten_query": "",
            "retrieved_docs": [],
            "retrieved_images": [],
            "answer": "",
            "answer_tokens": [],
            "session_id": session_id,
            "needs_image": False,
            "error": None,
            "step_log": [],
            "execution_time": {},
            "needs_reflection": False,
            "reflection_suggestion": None,
            "retry_count": 0
        }

        yielded_intent = False
        yielded_rewritten = False
        final_tokens = []
        step_info = []

        events = list(self.app.stream(initial_state, stream_mode="values"))

        for event in events:
            if event.get("intent") and event["intent"] not in ["", None] and not yielded_intent:
                info = f"🎯 意图识别: {event['intent']}"
                step_info.append(info)
                yield f"{info}\n"
                yielded_intent = True

            elif event.get("rewritten_query") and event["rewritten_query"] not in ["", None] and not yielded_rewritten:
                info = f"✏️ 查询改写: {event['rewritten_query']}"
                step_info.append(info)
                yield f"{info}\n"
                yielded_rewritten = True

            if event.get("answer_tokens") and len(event["answer_tokens"]) > 0:
                final_tokens = event["answer_tokens"]

                if event.get("step_log"):
                    yield f"\n📋 执行日志:\n"
                    for log in event["step_log"]:
                        yield f"  {log}\n"

                if event.get("execution_time"):
                    total_time = sum(event["execution_time"].values())
                    yield f"\n⏱️ 总耗时: {total_time:.2f}s\n"

                if event.get("retry_count", 0) > 0:
                    yield f"🔄 重试次数: {event['retry_count']}\n"

                break

        if final_tokens:
            for token in final_tokens:
                yield token


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Agentic RAG 测试（增强版）")
    print("=" * 60)

    app = AgenticRAGApp()

    test_questions = [
        "第一个图片是什么？",
        "什么是 LangChain？",
        "帮我找一下带红色印章的合同页",
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'=' * 60}")
        print(f"👤 问题 {i}: {question}")
        print(f"{'=' * 60}")

        result = app.ask(question, session_id="test_user")

        print(f"\n🤖 回答:\n{result['answer']}\n")
        print(f"📊 执行统计:")
        print(f"   意图: {result['intent']}")
        print(f"   检索文档: {result['retrieved_docs_count']} 条")
        print(f"   检索图片: {result['retrieved_images_count']} 张")
        print(f"   重试次数: {result['retry_count']}")
        print(f"   总耗时: {result['total_time']:.2f}s")

        if result['has_error']:
            print(f"   ❌ 错误: {result['error']}")

        print("-" * 60)
