import time
from collections import defaultdict
from typing import Dict


class MetricsCollector:
    """性能指标收集器"""

    def __init__(self):
        self.metrics = defaultdict(list)

    def record(self, metric_name: str, value: float):
        """记录指标"""
        self.metrics[metric_name].append({
            "value": value,
            "timestamp": time.time()
        })

    def get_stats(self, metric_name: str) -> Dict:
        """获取指标统计"""
        values = [m["value"] for m in self.metrics[metric_name]]
        if not values:
            return {}

        return {
            "count": len(values),
            "avg": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "p95": sorted(values)[int(len(values) * 0.95)]
        }
