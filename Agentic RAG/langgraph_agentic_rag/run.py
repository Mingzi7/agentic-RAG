import shutil, json, time, tempfile
import config_data as config
from pathlib import Path
from converters.image_markdown import image_to_markdown
from converters.pdf_markdown import pdf_to_markdown
from converters.word_markdown import docx_to_markdown



def run_conversion(file_path: str) -> dict:
    """
    主入口：接收文件路径，创建隔离工作目录，调用对应转换器，保存 Markdown 与元数据。
    返回摘要字典。
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    # 生成唯一 file_id（基于文件名和时间戳）
    file_id = f"{file_path.stem}_{int(time.time())}"
    out_dir = Path(config.DATA_ROOT) / file_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 复制原始文件到工作目录
    original_copy = out_dir / file_path.name
    shutil.copy2(file_path, original_copy)

    suffix = file_path.suffix.lower()
    if suffix == '.pdf':
        md_text, meta = pdf_to_markdown(original_copy, out_dir)
    elif suffix in ('.docx', '.doc'):
        md_text, meta = docx_to_markdown(original_copy, out_dir)
    elif suffix in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
        md_text, meta = image_to_markdown(original_copy, out_dir)
    else:
        raise ValueError(f"暂不支持的文件类型: {suffix}")

    # 保存 Markdown 文件
    md_path = out_dir / "output.md"
    md_path.write_text(md_text, encoding="utf-8")

    # 保存元数据（日志 + 后续 RAG 信息）
    meta_path = out_dir / "metadata.json"
    meta["file_id"] = file_id
    meta["markdown_path"] = str(md_path)
    meta["processed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "file_id": file_id,
        "output_dir": str(out_dir),
        "markdown_path": str(md_path),
        "metadata_path": str(meta_path),
    }


def process_uploaded_file(uploaded_file, filename: str) -> dict:
    """
    处理 Streamlit 上传的文件对象，内部保存为临时文件后调用主流程。
    uploaded_file: 具有 read() / getvalue() 方法的对象
    filename: 原始文件名（含扩展名）
    返回与 run_conversion 完全相同的字典
    """
    # 获取文件字节数据
    if hasattr(uploaded_file, "getvalue"):
        file_bytes = uploaded_file.getvalue()
    else:
        file_bytes = uploaded_file.read()

    # 写入临时文件（流水线内部会自行复制管理）
    tmp_dir = Path(tempfile.mkdtemp())
    tmp_path = tmp_dir / filename
    tmp_path.write_bytes(file_bytes)

    # 调用已有的文件路径流水线
    result = run_conversion(str(tmp_path))

    # 可选：清理临时文件
    # import shutil; shutil.rmtree(tmp_dir, ignore_errors=True)
    return result


def load_metadata(file_id: str) -> dict:
    """后续 RAG 模块通过此函数读取元数据"""
    meta_path = Path(config.DATA_ROOT) / file_id / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------- 命令行入口 ----------
if __name__ == "__main__":
    from pathlib import Path
    import fitz  # 仅用于获取 PDF 页数

    # ---------- 👇 需要处理的文件路径（直接在这里修改）----------
    TEST_FILE_PATH = r"D:\python\Openai\agent_rag\wendang\pdf_page1.png"
    # ----------------------------------------------------------

    test_file = Path(TEST_FILE_PATH)
    if not test_file.exists():
        print(f"❌ 文件不存在: {test_file}")
        exit(1)

    print(f"🚀 开始处理: {test_file.name}")

    try:
        result = run_conversion(str(test_file))
        print("✅ 转换成功！")
        print(f"   文件 ID:       {result['file_id']}")

        # 获取页数（仅 PDF 有意义）
        if test_file.suffix.lower() == ".pdf":
            try:
                with fitz.open(test_file) as doc:
                    pages = doc.page_count
                print(f"   页数:          {pages}")
            except Exception:
                print(f"   页数:          未知（无法读取 PDF）")
        else:
            print(f"   页数:          （非 PDF 文件）")

        print(f"   输出 MD:       {result['markdown_path']}")
        print(f"   元数据日志:    {result['metadata_path']}")

        # 预览 Markdown 前 500 字
        md_content = Path(result["markdown_path"]).read_text(encoding="utf-8")
        print(f"\n--- Markdown 预览（前 500 字）---\n{md_content[:500]}")

    except Exception as e:
        print(f"❌ 转换失败: {e}")
        import traceback
        traceback.print_exc()