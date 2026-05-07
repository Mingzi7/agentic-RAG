from typing import Optional, Dict, Any
from langchain.tools import tool
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.rag import RagService

_rag_service = None


def _get_rag_service():
    global _rag_service
    if _rag_service is None:
        _rag_service = RagService()
    return _rag_service


@tool
def search_images_by_text(
        query: str,
        top_k: int = 5,
        file_filter: Optional[str] = None,
        page_filter: Optional[int] = None
) -> str:
    """
    以文搜图：通过文本描述搜索相关图片

    使用优化的混合检索引擎，综合向量相似度、BM25、OCR匹配等多维度评分

    Args:
        query: 图片描述的文本（如"带红色印章的合同页面"）
        top_k: 返回结果数量（1-10，默认5）
        file_filter: 可选的文件名过滤（精确匹配）
        page_filter: 可选的页码过滤（0表示不限）

    Returns:
        搜索结果列表，包含图片路径、评分等信息
    """
    rag_service = _get_rag_service()

    # 构建过滤器
    filters = {}
    if file_filter:
        # 查找对应的 file_id
        for info in []:  # TODO: 从session state获取
            if info.get('filename') == file_filter:
                filters['file_id'] = info['file_id']
                break

    if page_filter and page_filter > 0:
        filters['page'] = page_filter

    results = rag_service.search_images(
        query=query,
        top_k=top_k,
        filters=filters if filters else None
    )

    if not results:
        return "⚠️ 未找到相关图片"

    result = f"🖼️ 图片搜索结果 ({len(results)} 张):\n\n"
    for idx, img in enumerate(results, 1):
        score = img.get('final_score', 0)
        result += f"{idx}. {img['image_name']}\n"
        result += f"   路径: {img['image_path']}\n"
        result += f"   综合评分: {score:.3f}\n"
        result += f"   页码: {img.get('page', 'N/A')}\n"
        if img.get('description'):
            result += f"   描述: {img['description'][:100]}...\n"
        if img.get('ocr_text'):
            result += f"   OCR文字: {img['ocr_text'][:100]}...\n"
        result += "\n"

    return result


@tool
def search_images_by_image(image_path: str, top_k: int = 5) -> str:
    """
    以图搜图：上传图片，用VLM生成描述后检索相似图片

    Args:
        image_path: 查询图片的路径
        top_k: 返回结果数量（默认5）

    Returns:
        相似图片列表及查询图片的描述
    """
    rag_service = _get_rag_service()

    if not Path(image_path).exists():
        return f"❌ 图片不存在: {image_path}"

    result_dict = rag_service.search_images_by_image(image_path, top_k=top_k)

    query_desc = result_dict.get('query_description', '')
    results = result_dict.get('results', [])

    output = f"🖼️ 以图搜图结果:\n\n"
    output += f"📝 查询图片描述: {query_desc[:200]}...\n\n"

    if not results:
        output += "⚠️ 未找到相似图片"
        return output

    output += f"📊 找到 {len(results)} 张相似图片:\n\n"
    for idx, img in enumerate(results, 1):
        distance = img.get('distance', 0)
        similarity = 1 - distance if distance else 0

        output += f"{idx}. {img['image_name']}\n"
        output += f"   路径: {img['image_path']}\n"
        output += f"   相似度: {similarity:.2%}\n"
        output += f"   页码: {img.get('page', 'N/A')}\n\n"

    return output


@tool
def describe_image(image_path: str) -> str:
    """
    使用VLM详细描述图片内容

    Args:
        image_path: 图片文件路径

    Returns:
        图片的详细描述（包括视觉内容和OCR文字）
    """
    rag_service = _get_rag_service()

    if not Path(image_path).exists():
        return f"❌ 图片不存在: {image_path}"

    description = rag_service.vlm_describer.describe(image_path)

    return f"📸 图片描述:\n\n{description}"


@tool
def get_images_for_answer(question: str, top_k: int = 3) -> str:
    """
    为问答问题自动获取相关图片（仅在需要时）

    内部会先判断问题是否需要图片，需要时才执行搜索

    Args:
        question: 用户问题
        top_k: 最多返回的图片数量

    Returns:
        相关图片列表或提示无需图片
    """
    rag_service = _get_rag_service()

    images = rag_service.get_relevant_images_for_answer(question, top_k=top_k)

    if not images:
        return f"💡 问题 '{question}' 不需要图片搜索"

    result = f"📷 与问题相关的图片 ({len(images)} 张):\n\n"
    for idx, img in enumerate(images, 1):
        result += f"{idx}. {img['image_name']}\n"
        result += f"   路径: {img['image_path']}\n"
        result += f"   评分: {img.get('final_score', 0):.3f}\n\n"

    return result
