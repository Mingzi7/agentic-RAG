from langchain.tools import tool
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.image_intent_classifier import ImageIntentClassifier

# 单例模式，避免重复初始化
_classifier = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = ImageIntentClassifier()
    return _classifier


@tool
def classify_query_intent(query: str) -> str:
    """
    分类用户查询的意图类型

    支持的意图类型：
    - IMAGE_SEARCH: 需要图片搜索（如"第一个图片是什么？"、"红色印章"）
    - TEXT_QA: 纯文本问答（如"什么是LangChain？"）
    - DOCUMENT_SUMMARY: 文档摘要请求
    - FILE_MANAGEMENT: 文件管理操作

    Args:
        query: 用户的自然语言查询

    Returns:
        意图分类结果及建议的操作
    """
    classifier = _get_classifier()
    needs_image = classifier.classify(query)

    if needs_image:
        return (
            f"🎯 意图分类: IMAGE_SEARCH\n"
            f"   说明: 用户问题需要搜索图片来回答\n"
            f"   建议: 调用 search_images_by_text 或 search_images_by_image 工具"
        )
    else:
        return (
            f"🎯 意图分类: TEXT_QA\n"
            f"   说明: 用户问题是纯文本问答，不需要图片\n"
            f"   建议: 调用 hybrid_search_and_answer 工具进行检索增强生成"
        )


@tool
def extract_image_keywords(query: str) -> str:
    """
    从查询中提取图片搜索相关的关键词

    Args:
        query: 用户的自然语言查询

    Returns:
        提取的视觉特征关键词
    """
    # 定义图片相关的关键词模式
    image_keywords = {
        "颜色": ["红色", "蓝色", "绿色", "黑色", "白色", "黄色", "紫色", "橙色"],
        "形状": ["圆形", "方形", "三角形", "矩形", "椭圆形"],
        "类型": ["表格", "图表", "照片", "截图", "印章", "签名", "二维码", "条形码"],
        "位置": ["第一页", "第二页", "第三页", "顶部", "底部", "左侧", "右侧"],
        "动作": ["图中", "图里", "画的是什么", "长什么样", "显示什么"]
    }

    extracted = []
    query_lower = query.lower()

    for category, keywords in image_keywords.items():
        matches = [kw for kw in keywords if kw in query_lower]
        if matches:
            extracted.append(f"{category}: {', '.join(matches)}")

    if extracted:
        return (
                f"🔍 提取的图片关键词:\n" +
                "\n".join(f"   - {item}" for item in extracted)
        )
    else:
        return "未检测到明确的图片搜索关键词"
