from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
import config_data as config


class ImageIntentClassifier:
    """
    图片搜索意图分类器

    判断用户的问题是否需要执行图片搜索操作
    """

    def __init__(self):
        self.llm = ChatTongyi(
            model=config.MODEL_MAX,
            dashscope_api_key=config.QWEN_MAX_API_KEY,
            temperature=0.05,
            max_tokens=10,
        )

        self.classify_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个意图识别专家。请判断用户的问题是否需要搜索图片来回答。

只输出 "YES" 或 "NO"，不要有任何其他文字。

需要图片搜索的情况（输出 YES）：
- 明确询问图片内容（如"第一个图片是什么？"、"图中有什么？"）
- 询问视觉元素（如"红色印章"、"表格"、"图表"、"截图"）
- 询问页码相关的图片（如"第二页的图片"）
- 使用"图"、"照片"、"插图"等关键词

不需要图片搜索的情况（输出 NO）：
- 纯文本问题（如"什么是 LangChain？"）
- 概念性问题（如"主要功能有哪些？"）
- 数值计算或逻辑推理问题
- 文档整体结构或摘要问题"""),
            ("user", "{input}")
        ])

        self.chain = self.classify_prompt | self.llm

    def classify(self, query: str) -> bool:
        """
        判断查询是否需要图片搜索

        Args:
            query: 用户输入的问题

        Returns:
            True 表示需要图片搜索，False 表示不需要
        """
        try:
            result = self.chain.invoke({"input": query})
            response = result.content.strip().upper()

            # 简单的关键词匹配作为后备方案
            if response not in ["YES", "NO"]:
                return self._keyword_fallback(query)

            return response == "YES"

        except Exception as e:
            print(f"⚠️ 意图分类失败: {e}，使用关键词匹配")
            return self._keyword_fallback(query)

    def _keyword_fallback(self, query: str) -> bool:
        """
        基于关键词的后备判断方法
        """
        image_keywords = [
            "图片", "图像", "照片", "图", "图表", "表格",
            "插图", "截图", "印章", "签名", "二维码",
            "第一张图", "第二张图", "第几张图",
            "图中", "图里", "画的是什么", "长什么样"
        ]

        query_lower = query.lower()
        return any(keyword in query_lower for keyword in image_keywords)


# 测试代码
if __name__ == "__main__":
    classifier = ImageIntentClassifier()

    test_cases = [
        ("第一个图片是什么？", True),
        ("图中有什么内容？", True),
        ("带红色印章的合同页", True),
        ("第二页的表格", True),
        ("什么是 LangChain？", False),
        ("它的主要功能有哪些？", False),
        ("帮我总结一下这篇文章", False),
        ("RAG 技术的原理是什么？", False),
    ]

    print("🧪 图片搜索意图分类测试\n")
    correct = 0
    for query, expected in test_cases:
        result = classifier.classify(query)
        status = "✅" if result == expected else "❌"
        if result == expected:
            correct += 1
        print(f"{status} 问题: {query}")
        print(f"   期望: {'需要图片' if expected else '不需要图片'}")
        print(f"   实际: {'需要图片' if result else '不需要图片'}\n")

    print(f"准确率: {correct}/{len(test_cases)}")
