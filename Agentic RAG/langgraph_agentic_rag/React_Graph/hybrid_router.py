from typing import Dict
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
import langgraph_agentic_rag.config_data as config
import sys
from pathlib import Path
import time

project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.React_Graph.graph import AgenticRAGApp
from react_agent import ReActAgentApp


class HybridRouterApp:
    """
    混合路由应用

    策略：
    - 简单问题 → 工作流模式（快速响应）
    - 复杂问题 → ReAct Agent（智能决策）
    - 自动判断，对用户透明
    """

    def __init__(self):
        self.workflow_app = AgenticRAGApp()
        self.react_app = ReActAgentApp()

        self.llm = ChatTongyi(
            model=config.MODEL_MAX,
            dashscope_api_key=config.QWEN_MAX_API_KEY,
            temperature=0.05,
            max_tokens=50,
        )

        self.router_chain = self._create_router_chain()

        print("✅ 混合路由 Agent 初始化完成")
        print(f"   - 工作流引擎: 就绪")
        print(f"   - ReAct 引擎: 就绪")

    def _create_router_chain(self):
        """创建路由决策链"""
        router_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个路由决策专家。请分析用户问题的复杂度，决定使用哪种处理模式。

模式选择标准：

**workflow**（工作流模式）- 适用于：
- 简单直接的查询
- 单一意图的问题
- 明确的检索需求
- 示例："第一个图片是什么？"、"什么是 LangChain？"

**react**（ReAct Agent 模式）- 适用于：
- 复杂的多步推理问题
- 需要多个工具协作
- 模糊或不确定的需求
- 需要迭代优化的任务
- 示例："帮我分析这份合同的关键条款，并找出所有相关的图片证据"

请只输出一个词：workflow 或 react"""),
            ("human", "{input}")
        ])

        return router_prompt | self.llm

    def _route_question(self, question: str) -> str:
        """
        路由决策

        Returns:
            'workflow' 或 'react'
        """
        try:
            result = self.router_chain.invoke({"input": question})
            mode = result.content.strip().lower()

            if mode in ["workflow", "react"]:
                return mode
            else:
                return self._heuristic_route(question)

        except Exception as e:
            print(f"⚠️ 路由决策失败: {e}，使用启发式规则")
            return self._heuristic_route(question)

    def _heuristic_route(self, question: str) -> str:
        """基于启发式规则的路由"""

        complex_indicators = [
            "分析", "比较", "总结", "对比", "评估",
            "所有", "每个", "详细", "全面",
            "并且", "以及", "同时",
            "为什么", "如何", "怎样",
        ]

        complexity_score = 0

        for indicator in complex_indicators:
            if indicator in question:
                complexity_score += 1

        if len(question) > 50:
            complexity_score += 1

        if complexity_score >= 2:
            return "react"
        else:
            return "workflow"

    def ask(self, question: str, session_id: str = "user_001") -> Dict:
        """
        智能回答问题

        Args:
            question: 用户问题
            session_id: 会话ID

        Returns:
            回答结果
        """
        start_time = time.time()

        mode = self._route_question(question)

        print(f"\n🔀 路由决策: {mode.upper()} 模式")

        if mode == "workflow":
            result = self.workflow_app.ask(question, session_id)
            engine_result = {
                "answer": result["answer"],
                "engine": "workflow",
                "metadata": {
                    "intent": result.get("intent"),
                    "step_log": result.get("step_log", []),
                    "execution_time": result.get("execution_time", {}),
                }
            }
        else:
            result = self.react_app.ask(question, session_id)
            engine_result = {
                "answer": result["answer"],
                "engine": "react",
                "metadata": {
                    "steps": len(result.get("intermediate_steps", [])),
                    "success": result.get("success"),
                }
            }

        elapsed = time.time() - start_time

        return {
            **engine_result,
            "routing_mode": mode,
            "total_time": elapsed,
            "question": question
        }

    def ask_stream(self, question: str, session_id: str = "user_001"):
        """流式输出版本"""
        mode = self._route_question(question)

        yield f"🔀 路由决策: {mode.upper()} 模式\n"
        yield f"🚀 启动 {mode} 引擎...\n\n"

        if mode == "workflow":
            for chunk in self.workflow_app.ask_stream(question, session_id):
                yield chunk
        else:
            for chunk in self.react_app.ask_stream(question, session_id):
                yield chunk

    def get_stats(self) -> Dict:
        """获取系统统计信息"""
        return {
            "workflow_engine": "available",
            "react_engine": "available",
            "router": "auto"
        }


if __name__ == "__main__":
    print("=" * 60)
    print("🧪 混合路由 Agent 测试")
    print("=" * 60)

    app = HybridRouterApp()

    test_questions = [
        ("第一个图片是什么？", "简单问题"),
        ("帮我分析这份合同的所有关键条款，并找出相关的图片证据", "复杂问题"),
        ("什么是 LangChain？", "简单问题"),
        ("比较向量检索和 BM25 检索的优缺点，并给出适用场景", "复杂问题"),
    ]

    for question, category in test_questions:
        print(f"\n{'=' * 60}")
        print(f"📝 [{category}] {question}")
        print(f"{'=' * 60}")

        result = app.ask(question)

        print(f"\n🔀 使用引擎: {result['routing_mode'].upper()}")
        print(f"⏱️ 总耗时: {result['total_time']:.2f}s")
        print(f"\n🤖 回答:\n{result['answer']}\n")
        print("-" * 60)
