from docx import Document
from pathlib import Path
from PIL import Image
import io, os
from langgraph_agentic_rag.VLM_mod import BailianVLMClient
import langgraph_agentic_rag.config_data as config

def docx_to_markdown(docx_path: Path, output_dir: Path) -> tuple[str, dict]:
    client = BailianVLMClient()
    doc = Document(str(docx_path))
    md_parts = [f"# {docx_path.name}\n"]
    img_meta_list = []
    img_counter = 0

    for para in doc.paragraphs:
        # 处理文本
        if para.text.strip():
            md_parts.append(para.text + "\n")

        # 处理内嵌图片
        for rel in para._element.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing'):
            blip = rel.find('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip')
            if blip is None:
                continue
            embed = blip.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
            if not embed:
                continue
            try:
                related_part = doc.part.related_parts[embed]
                img_bytes = related_part.blob
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                continue

            imgs_dir = output_dir / "images"
            imgs_dir.mkdir(parents=True, exist_ok=True)
            img_name = f"docx_img_{img_counter}.png"
            img_path = imgs_dir / img_name
            pil_img.save(img_path)

            vlm_result = client.describe_and_ocr(pil_img)
            desc = vlm_result["description"]
            ocr = vlm_result["ocr_text"]

            img_md = (
                f"### 📷 图片: {img_name}\n\n"
                f"**视觉描述（图搜图）**\n> {desc}\n\n"
                f"**图片内文字（OCR）**\n```\n{ocr}\n```\n\n"
                f"![{img_name}](images/{img_name})\n"
            )
            md_parts.append(img_md)

            img_meta_list.append({
                "image_name": img_name,
                "image_path": str(img_path),
                "description": desc,
                "ocr_text": ocr,
            })
            img_counter += 1

    markdown_text = "\n\n".join(md_parts)
    metadata = {
        "file_name": docx_path.name,
        "file_type": "docx",
        "total_pages": 1,          # Word 不按页处理，统一标记为 1
        "images": img_meta_list,
    }
    return markdown_text, metadata