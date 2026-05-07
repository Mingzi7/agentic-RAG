import hashlib
import json,time
from pathlib import Path
from typing import Optional


class ResponseCache:
    """响应缓存管理器"""

    def __init__(self, cache_dir: str = ".cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def _generate_key(self, question: str, session_id: str) -> str:
        """生成缓存键"""
        content = f"{session_id}:{question}"
        return hashlib.md5(content.encode()).hexdigest()

    def get(self, question: str, session_id: str) -> Optional[dict]:
        """获取缓存"""
        key = self._generate_key(question, session_id)
        cache_file = self.cache_dir / f"{key}.json"

        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def set(self, question: str, session_id: str, response: dict, ttl: int = 3600):
        """设置缓存"""
        key = self._generate_key(question, session_id)
        cache_file = self.cache_dir / f"{key}.json"

        cache_data = {
            "response": response,
            "timestamp": time.time(),
            "ttl": ttl
        }

        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
