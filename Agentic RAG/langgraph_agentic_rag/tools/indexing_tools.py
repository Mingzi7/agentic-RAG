from typing import Optional
from langchain.tools import tool
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph_agentic_rag.run import process_uploaded_file, run_conversion
from langgraph_agentic_rag.chunk_Vector_data import index_file


@tool
def upload_and_index_document(file_path: str) -> str:
    """
    上传并索引文档文件（PDF/Word/图片）

    Args:
        file_path: 文件的绝对路径或相对路径

    Returns:
        索引结果摘要，包含 file_id 和 chunk 数量
    """
    try:
        result = run_conversion(file_path)
        file_id = result["file_id"]
        num_chunks = index_file(file_id)

        return (
            f"✅ 文档索引成功！\n"
            f"   文件ID: {file_id}\n"
            f"   知识块数量: {num_chunks}\n"
            f"   Markdown路径: {result['markdown_path']}"
        )
    except Exception as e:
        return f"❌ 文档索引失败: {str(e)}"


@tool
def check_indexed_files() -> str:
    """
    查看当前已索引的文件列表

    Returns:
        已索引文件的摘要信息
    """
    from langgraph_agentic_rag.config_data import DATA_ROOT
    import json

    data_dir = Path(DATA_ROOT)
    if not data_dir.exists():
        return "暂无已索引的文件"

    indexed_files = []
    for folder in data_dir.iterdir():
        if folder.is_dir():
            meta_path = folder / "metadata.json"
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    indexed_files.append({
                        "file_id": meta.get("file_id"),
                        "filename": meta.get("file_name"),
                        "type": meta.get("file_type"),
                        "processed_at": meta.get("processed_at")
                    })

    if not indexed_files:
        return "暂无已索引的文件"

    result = f"📚 已索引 {len(indexed_files)} 个文件:\n\n"
    for idx, info in enumerate(indexed_files, 1):
        result += (
            f"{idx}. {info['filename']}\n"
            f"   类型: {info['type']} | ID: {info['file_id']}\n"
            f"   处理时间: {info['processed_at']}\n\n"
        )

    return result


@tool
def get_file_metadata(file_id: str) -> str:
    """
    获取指定文件的元数据信息

    Args:
        file_id: 文件的唯一标识符

    Returns:
        文件的详细元数据
    """
    from langgraph_agentic_rag.config_data import DATA_ROOT
    import json

    meta_path = Path(DATA_ROOT) / file_id / "metadata.json"
    if not meta_path.exists():
        return f"❌ 未找到文件ID为 {file_id} 的元数据"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    result = f"📄 文件元数据 ({file_id}):\n"
    result += f"   文件名: {meta.get('file_name', 'N/A')}\n"
    result += f"   类型: {meta.get('file_type', 'N/A')}\n"
    result += f"   页数/图片数: {meta.get('page_count', len(meta.get('images', [])))}\n"
    result += f"   处理时间: {meta.get('processed_at', 'N/A')}\n"

    return result
