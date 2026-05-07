import io
import fitz, os, json
from pathlib import Path
from PIL import Image
from langgraph_agentic_rag.VLM_mod import BailianVLMClient
import langgraph_agentic_rag.config_data as config


def pdf_to_markdown(pdf_path: Path, output_dir: Path) -> tuple[str, dict]:
    client = BailianVLMClient()
    md_parts = [f"# {pdf_path.name}\n"]
    pages_meta = []
    all_images_meta = []
    img_counter = 0

    with fitz.open(pdf_path) as doc:
        total_pages = doc.page_count          # 🔧 提前保存总页数

        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text("text").strip()
            if len(page_text) < 20:           # 扫描页：整页 OCR
                mat = fitz.Matrix(config.PDF_RENDER_DPI / 72, config.PDF_RENDER_DPI / 72)
                pix = page.get_pixmap(matrix=mat)
                page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                page_text = client.ocr_image(page_img)

            md_parts.append(f"## 第 {page_num} 页\n\n{page_text}\n")
            page_img_list = []

            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    img_bytes = base_image["image"]
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                except Exception:
                    continue

                imgs_dir = output_dir / "images"
                imgs_dir.mkdir(parents=True, exist_ok=True)
                img_name = f"page{page_num}_img{img_counter}.png"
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

                all_images_meta.append({
                    "page": page_num,
                    "image_name": img_name,
                    "image_path": str(img_path),
                    "description": desc,
                    "ocr_text": ocr,
                })
                page_img_list.append(img_name)
                img_counter += 1

            pages_meta.append({
                "page_number": page_num,
                "text": page_text,
                "images": page_img_list,
            })

    markdown_text = "\n\n".join(md_parts)

    metadata = {
        "file_name": pdf_path.name,
        "file_type": "pdf",
        "total_pages": total_pages,          # 使用之前保存的变量
        "pages": pages_meta,
        "images": all_images_meta,
    }

    return markdown_text, metadata