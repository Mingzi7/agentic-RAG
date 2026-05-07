import base64, io, time
from typing import Optional
from openai import OpenAI
from PIL import Image
import config_data as config

class BailianVLMClient:
    """百炼 qwen3-vl-flash 客户端，支持图片描述 & OCR"""

    def __init__(self, max_retries: int = 3):
        self.client = OpenAI(
            api_key=config.BAILIAN_API_KEY,
            base_url=config.BAILIAN_BASE_URL,
            timeout=60,
        )
        self.model = config.MODEL_VL
        self.max_retries = max_retries

    def _image_to_data_uri(self, image: Image.Image) -> str:
        """PIL 图片转 base64 data URI"""
        if image.mode != "RGB":
            image = image.convert("RGB")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    def _call_api(self, messages: list, **kwargs) -> str:
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs,
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"百炼 VLM 调用失败: {e}")
                time.sleep(2 ** attempt)
        return ""

    def describe_image(self, image: Image.Image, prompt: str = "请详细描述这张图片的内容，包括物体、文字、图表等信息。") -> str:
        """生成图片的视觉描述"""
        data_uri = self._image_to_data_uri(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self._call_api(messages, temperature=0.7)

    def ocr_image(self, image: Image.Image, languages: str = "中文") -> str:
        """图片 OCR，要求表格以 Markdown 格式输出"""
        prompt = f"请提取图片中的所有文字（语言为{languages}），保持原顺序。表格请严格使用 Markdown 表格语法。"
        data_uri = self._image_to_data_uri(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self._call_api(messages, temperature=0.0)

    def describe_and_ocr(self, image: Image.Image) -> dict:
        """一次调用获取视觉描述 + OCR（顺序调用保证稳定）"""
        try:
            desc = self.describe_image(image)
        except Exception as e:
            desc = f"[描述生成失败: {str(e)}]"

        try:
            ocr = self.ocr_image(image)
        except Exception as e:
            ocr = f"[OCR识别失败: {str(e)}]"

        return {"description": desc, "ocr_text": ocr}
