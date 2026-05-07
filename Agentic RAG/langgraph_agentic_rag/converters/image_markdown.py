from pathlib import Path
from PIL import Image
from langgraph_agentic_rag.VLM_mod import BailianVLMClient

def image_to_markdown(image_path: Path, output_dir: Path) -> tuple[str, dict]:
    client = BailianVLMClient()
    img = Image.open(image_path).convert("RGB")

    vlm_result = client.describe_and_ocr(img)
    desc = vlm_result["description"]
    ocr = vlm_result["ocr_text"]

    # 将原图复制到 images 目录
    imgs_dir = output_dir / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    img_name = image_path.name
    save_path = imgs_dir / img_name
    img.save(save_path)

    md_text = (
        f"# 图片：{img_name}\n\n"
        f"**视觉描述（图搜图）**\n> {desc}\n\n"
        f"**图片内文字（OCR）**\n```\n{ocr}\n```\n\n"
        f"![{img_name}](images/{img_name})\n"
    )

    metadata = {
        "file_name": image_path.name,
        "file_type": "image",
        "images": [
            {
                "image_name": img_name,
                "image_path": str(save_path),
                "description": desc,
                "ocr_text": ocr,
            }
        ],
    }
    return md_text, metadata