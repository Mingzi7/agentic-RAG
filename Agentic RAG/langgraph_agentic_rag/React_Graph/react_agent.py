from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.chat_models.tongyi import ChatTongyi
from langgraph.prebuilt import create_react_agent as langgraph_create_react_agent
from langgraph.graph import StateGraph, END
from typing import List, Dict, Optional, Annotated
from langgraph.graph.message import add_messages
import langgraph_agentic_rag.config_data as config
import sys
from pathlib import Path

# 修正路径：从 React_Graph 目录回到项目根目录
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.tools.intent_tools import classify_query_intent, extract_image_keywords
from langgraph_agentic_rag.tools.retrieval_tools import (
    rewrite_query_for_retrieval,
    hybrid_search_documents,
    search_and_answer,
    get_relevant_context
)
from langgraph_agentic_rag.tools.image_tools import (
    search_images_by_text,
    search_images_by_image,
    describe_image,
    get_images_for_answer
)


class ReActAgentApp:
    """
    ReAct Agent 应用（使用 LangGraph）

    真正的智能 Agent，能够：
    1. 自主推理问题
    2. 动态选择工具
    3. 观察工具结果
    4. 迭代优化答案
    """

    def __init__(self):
        self.llm = ChatTongyi(
            model=config.MODEL_MAX,
            dashscope_api_key=config.QWEN_MAX_API_KEY,
            temperature=0.1,
            max_tokens=2000,
        )

        self.tools = self._setup_tools()
        self.agent_executor = self._create_agent()

        print("✅ ReAct Agent 初始化完成")

    def _setup_tools(self):
        """设置可用工具列表"""
        return [
            classify_query_intent,
            extract_image_keywords,
            rewrite_query_for_retrieval,
            hybrid_search_documents,
            search_images_by_text,
            get_images_for_answer,
            search_and_answer,
            get_relevant_context,
        ]

    def _create_agent(self):
        """使用 LangGraph 创建 ReAct Agent"""

        # 定义系统提示
        system_prompt = """你是一个专业的多模态文档助手，具有强大的推理和工具使用能力。

🛠️ 你可以使用以下工具来帮助回答问题：
- classify_query_intent: 分类用户查询意图
- extract_image_keywords: 提取图片搜索关键词
- rewrite_query_for_retrieval: 改写查询以优化检索
- hybrid_search_documents: 混合检索文档
- search_images_by_text: 通过文本搜索图片
- get_images_for_answer: 为问答获取相关图片
- search_and_answer: 完整的检索增强问答
- get_relevant_context: 获取相关上下文

🧠 工作流程：
1. 理解问题并分析需要什么信息
2. 选择合适的工具获取信息
3. 观察工具返回的结果
4. 如果有足够信息，给出最终答案
5. 如果需要更多信息，继续调用工具

💡 最佳实践：
- 先理解用户意图再选择工具
- 复杂问题分解为多个步骤
- 每次行动后仔细观察结果
- 最多进行 5 轮工具调用

⚠️ 注意：
- Final Answer 应该清晰、完整、有依据
- 如果资料不足，如实告知用户"""

        # 使用 LangGraph 的预建 ReAct Agent
        # 注意：不同版本的 LangGraph 使用不同的参数名
        try:
            # 尝试新版本 API (messages_modifier)
            agent_executor = langgraph_create_react_agent(
                self.llm,
                self.tools,
                messages_modifier=system_prompt
            )
        except TypeError:
            # 回退到旧版本 API (state_modifier)
            try:
                agent_executor = langgraph_create_react_agent(
                    self.llm,
                    self.tools,
                    state_modifier=system_prompt
                )
            except TypeError:
                # 如果都不支持，使用 prompt 参数
                agent_executor = langgraph_create_react_agent(
                    self.llm,
                    self.tools,
                    prompt=ChatPromptTemplate.from_messages([
                        ("system", system_prompt),
                        ("placeholder", "{messages}")
                    ])
                )

        return agent_executor

    def ask(self, question: str, session_id: str = "user_001") -> Dict:
        """
        使用 ReAct Agent 回答问题

        Args:
            question: 用户问题
            session_id: 会话ID（用于历史记录）

        Returns:
            包含答案和执行过程的字典
        """
        try:
            result = self.agent_executor.invoke({
                "messages": [HumanMessage(content=question)]
            })

            # 提取最终答案
            messages = result.get("messages", [])
            final_answer = ""

            # 找到最后一个 AI 消息作为答案
            for msg in reversed(messages):
                if hasattr(msg, 'content') and not hasattr(msg, 'tool_calls'):
                    final_answer = msg.content
                    break

            return {
                "answer": final_answer,
                "intermediate_steps": messages,
                "success": True,
                "error": None
            }

        except Exception as e:
            return {
                "answer": f"抱歉，处理问题时出现错误: {str(e)}",
                "intermediate_steps": [],
                "success": False,
                "error": str(e)
            }

    def ask_stream(self, question: str, session_id: str = "user_001"):
        """
        流式输出版本

        Yields:
            逐步输出的内容
        """
        try:
            yield "🤔 Agent 正在思考...\n"

            result = self.agent_executor.invoke({
                "messages": [HumanMessage(content=question)]
            })

            messages = result.get("messages", [])

            yield f"\n📋 执行过程:\n"
            tool_call_count = 0
            for msg in messages:
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    tool_call_count += 1
                    for tool_call in msg.tool_calls:
                        yield f"  工具调用 {tool_call_count}: {tool_call['name']}\n"
                        yield f"    输入: {tool_call['args']}\n\n"

                elif hasattr(msg, 'content') and not hasattr(msg, 'tool_calls'):
                    yield f"\n💡 最终答案:\n"
                    output = msg.content
                    for char in output:
                        yield char

        except Exception as e:
            yield f"❌ 错误: {str(e)}"

    def get_agent_info(self) -> Dict:
        """获取 Agent 信息"""
        return {
            "type": "ReAct Agent (LangGraph)",
            "tools": [tool.name for tool in self.tools],
            "llm_model": config.MODEL_MAX,
            "framework": "LangGraph"
        }


if __name__ == "__main__":
    print("=" * 60)
    print("🧪 ReAct Agent 测试（LangGraph 版本）")
    print("=" * 60)

    agent_app = ReActAgentApp()

    test_questions = [
        "第一个图片是什么？",
        "帮我找一下带红色印章的合同页",
        "什么是 LangChain？它的主要功能有哪些？",
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'=' * 60}")
        print(f"👤 问题 {i}: {question}")
        print(f"{'=' * 60}")

        result = agent_app.ask(question)

        if result["success"]:
            print(f"\n🤖 回答:\n{result['answer']}\n")

            if result["intermediate_steps"]:
                tool_calls = [msg for msg in result["intermediate_steps"] if hasattr(msg, 'tool_calls')]
                print(f"📊 工具调用次数: {len(tool_calls)}")
        else:
            print(f"❌ 失败: {result['error']}")

        print("-" * 60)
