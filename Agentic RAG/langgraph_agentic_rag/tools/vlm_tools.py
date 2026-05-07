from langchain.tools import tool
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.VLM_mod import BailianVLMClient
from PIL import Image

_vlm_client = None


def _get_vlm_client():
    global _vlm_client
    if _vlm_client is None:
        _vlm_client = BailianVLMClient()
    return _vlm_client


@tool
def analyze_image_content(image_path: str, analysis_type: str = "both") -> str:
    """
    使用VLM分析图片内容

    支持的分析类型：
    - description: 仅生成视觉描述
    - ocr: 仅提取文字（OCR）
    - both: 同时生成描述和OCR

    Args:
        image_path: 图片文件路径
        analysis_type: 分析类型（description/ocr/both）

    Returns:
        分析结果
    """
    client = _get_vlm_client()

    if not Path(image_path).exists():
        return f"❌ 图片不存在: {image_path}"

    try:
        image = Image.open(image_path)

        if analysis_type == "description":
            desc = client.describe_image(image)
            return f"📸 视觉描述:\n\n{desc}"

        elif analysis_type == "ocr":
            ocr = client.ocr_image(image)
            return f"📝 OCR文字提取:\n\n{ocr}"

        else:  # both
            result = client.describe_and_ocr(image)
            output = f"📸 视觉描述:\n{result['description']}\n\n"
            output += f"📝 OCR文字:\n{result['ocr_text']}"
            return output

    except Exception as e:
        return f"❌ 图片分析失败: {str(e)}"


@tool
def extract_table_from_image(image_path: str) -> str:
    """
    从图片中提取表格（以Markdown格式输出）

    Args:
        image_path: 包含表格的图片路径

    Returns:
        Markdown格式的表格
    """
    client = _get_vlm_client()

    if not Path(image_path).exists():
        return f"❌ 图片不存在: {image_path}"

    try:
        image = Image.open(image_path)
        # 使用专门的表格提取prompt
        table_markdown = client.ocr_image(image, languages="中文")

        return f"📊 提取的表格:\n\n{table_markdown}"
    except Exception as e:
        return f"❌ 表格提取失败: {str(e)}"


@tool
def compare_images(image_path_1: str, image_path_2: str) -> str:
    """
    比较两张图片的异同

    Args:
        image_path_1: 第一张图片路径
        image_path_2: 第二张图片路径

    Returns:
        对比分析结果
    """
    client = _get_vlm_client()

    if not Path(image_path_1).exists():
        return f"❌ 图片1不存在: {image_path_1}"
    if not Path(image_path_2).exists():
        return f"❌ 图片2不存在: {image_path_2}"

    try:
        # 分别描述两张图片
        img1 = Image.open(image_path_1)
        img2 = Image.open(image_path_2)

        desc1 = client.describe_image(img1, "请详细描述这张图片的内容")
        desc2 = client.describe_image(img2, "请详细描述这张图片的内容")

        output = f"📸 图片1描述:\n{desc1}\n\n"
        output += f"📸 图片2描述:\n{desc2}\n\n"
        output += f"💡 请根据以上描述自行对比两张图片的异同"

        return output
    except Exception as e:
        return f"❌ 图片对比失败: {str(e)}"
