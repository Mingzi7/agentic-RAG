from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
import config_data as config


class QueryRewriter:

    def __init__(self):
        self.llm = ChatTongyi(
            model=config.MODEL_MAX,
            dashscope_api_key=config.QWEN_MAX_API_KEY,
            temperature=0.1,  # 低温度保证稳定性
            max_tokens=100,  # 改写结果通常很短
        )

        # Prompt 设计：兼顾简洁性和效果
        self.rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的检索查询优化专家。你的任务是将用户的自然语言问题改写为更适合向量检索的形式。

改写原则：
1. 去除口语化词汇（如"帮我找一下"、"请问"等）
2. 补充隐含的关键信息（如领域术语、同义词）
3. 如果是多轮对话，结合上下文消解代词（如"它"→具体指代的对象）
4. 保持简洁，控制在50字以内
5. 保留原始问题的核心意图

示例：
- 输入："第一个图片是什么？"
  输出："文档中第一张图片的内容描述"

- 输入："合同里那个红章写了什么"
  输出："合同文件中的红色印章文字内容 公章"

- 输入："它的主要功能有哪些？"（上文提到"LangChain"）
  输出："LangChain框架的主要功能特性"

请只输出改写后的查询文本，不要有任何解释。"""),
            ("user", "{input}")
        ])

        self.chain = self.rewrite_prompt | self.llm

    def rewrite(self, query: str, context: str = "") -> str:

        # 如果有上下文，拼接到输入中
        if context:
            full_input = f"【对话上下文】\n{context}\n\n【用户问题】\n{query}"
        else:
            full_input = query

        try:
            result = self.chain.invoke({"input": full_input})
            rewritten = result.content.strip()

            # 安全检查：如果改写后为空或过短，使用原始查询
            if len(rewritten) < 3:
                print(f"⚠️ 改写结果为空，使用原始查询")
                return query

            # 防止改写结果过长
            if len(rewritten) > 100:
                rewritten = rewritten[:100]

            return rewritten
        except Exception as e:
            print(f"⚠️ 查询改写失败: {e}，使用原始查询")
            return query

    def batch_rewrite(self, queries: list) -> list:
        """批量改写（适用于并发场景）"""
        return [self.rewrite(q) for q in queries]


# 测试代码
if __name__ == "__main__":
    rewriter = QueryRewriter()

    test_cases = [
        "第一个图片是什么？",
        "合同里那个红章写了什么",
        "帮我找一下关于 LangChain 的内容",
        "它的主要功能有哪些？",
    ]

    print("🧪 查询改写测试\n")
    for i, query in enumerate(test_cases, 1):
        rewritten = rewriter.rewrite(query)
        print(f"{i}. 原始: {query}")
        print(f"   改写: {rewritten}\n")
