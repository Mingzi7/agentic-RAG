import os
from dotenv import load_dotenv

load_dotenv()

# 百炼 API 配置
BAILIAN_API_KEY = os.getenv("OCR_VLM_KEY")          # 环境变量中存放 key
BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_VL = "qwen3-vl-flash"        # 视觉语言模型，同时用于 OCR 和图片理解

# 文件存储根目录
DATA_ROOT = "./data"

CHROMA_DB_DIR = "./chroma_db"
CHAT_HISTORY_DIR = "./chat_history"

# 图片渲染 DPI（PDF 转图片用）
PDF_RENDER_DPI = 200


EMBEDDING_MODEL = "text-embedding-v4"        # 百炼文本 Embedding
EMBEDDING_MODEL_KEY = os.getenv("EMBEDDING_KEY")

MODEL_MAX = "qwen3-max"
QWEN_MAX_API_KEY = os.getenv("QWEN_MAX_KEY")

session_config = {
    "configurable": {
        "session_id": "user_001",
    }
}