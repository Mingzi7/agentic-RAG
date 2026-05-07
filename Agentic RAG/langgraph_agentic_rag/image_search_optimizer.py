from typing import List, Dict, Any, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
import config_data as config
from query_rewriter import QueryRewriter
from hybrid_retriever import HybridRetriever


class ImageQueryRewriter:
    """
    专用的图片查询改写器

    与通用查询改写的区别：
    - 更注重视觉特征的描述（颜色、形状、布局）
    - 强调图片类型（表格、图表、照片、截图等）
    - 补充 OCR 相关的关键词
    """

    def __init__(self):
        self.llm = ChatTongyi(
            model=config.MODEL_MAX,
            dashscope_api_key=config.QWEN_MAX_API_KEY,
            temperature=0.1,
            max_tokens=80,
        )

        self.rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的图片检索查询优化专家。请将用户的自然语言描述改写为更适合图片检索的形式。

优化原则：
1. 提取视觉特征关键词（颜色、形状、位置、布局）
2. 识别图片类型（表格、图表、照片、截图、印章、签名等）
3. 补充 OCR 相关词汇（文字、标题、标签、数值等）
4. 保留关键对象和场景描述
5. 控制在 40 字以内

示例：
- 输入："带红色印章的合同页"
  输出："红色圆形公章 合同页面 印章文字"

- 输入："LangChain 的架构图"
  输出："LangChain 框架结构图 组件关系 流程图"

- 输入："第二页的表格"
  输出："第二页 数据表格 行列结构"

- 输入："有签名的地方"
  输出："手写签名 签署区域 签字栏"

请只输出改写后的查询文本，不要有任何解释。"""),
            ("user", "{input}")
        ])

        self.chain = self.rewrite_prompt | self.llm

    def rewrite(self, query: str) -> str:
        """改写图片搜索查询"""
        try:
            result = self.chain.invoke({"input": query})
            rewritten = result.content.strip()

            if len(rewritten) < 3:
                return query

            if len(rewritten) > 80:
                rewritten = rewritten[:80]

            return rewritten
        except Exception as e:
            print(f"⚠️ 图片查询改写失败: {e}，使用原始查询")
            return query


class ImageSearchOptimizer:
    """
    以文搜图优化器

    功能：
    1. 专用查询改写
    2. 混合检索（稠密 + 稀疏）
    3. 多维度评分融合
    4. 智能重排序
    """

    def __init__(self, hybrid_retriever: HybridRetriever):
        """
        初始化优化器

        Args:
            hybrid_retriever: 已初始化的混合检索器实例
        """
        self.hybrid_retriever = hybrid_retriever
        self.image_query_rewriter = ImageQueryRewriter()
        self.generic_query_rewriter = QueryRewriter()

        # 评分权重配置
        self.weights = {
            "vector_similarity": 0.4,  # 向量相似度权重
            "bm25_score": 0.3,  # BM25 关键词匹配权重
            "ocr_match": 0.2,  # OCR 文本匹配权重
            "description_match": 0.1  # 图片描述匹配权重
        }

    def search_images_optimized(
            self,
            query: str,
            top_k: int = 5,
            filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict]:
        """
        优化的以文搜图主入口

        Args:
            query: 用户输入的图片描述
            top_k: 返回结果数量
            filters: 可选的过滤条件，如 {"file_id": "xxx", "page": 3}

        Returns:
            排序后的图片列表，每个元素包含完整元数据和评分信息
        """
        print(f"\n🖼️ 开始优化以文搜图: '{query}'")

        # 步骤1：双重查询改写（通用 + 图片专用）
        generic_rewritten = self.generic_query_rewriter.rewrite(query)
        image_rewritten = self.image_query_rewriter.rewrite(query)

        print(f"   📝 通用改写: {generic_rewritten}")
        print(f"   🎨 图片专用改写: {image_rewritten}")

        # 步骤2：使用两种改写查询进行混合检索（取并集）
        results_generic = self.hybrid_retriever.hybrid_search(generic_rewritten, top_k=top_k * 2)
        results_image = self.hybrid_retriever.hybrid_search(image_rewritten, top_k=top_k * 2)

        # 合并结果（去重）
        merged_results = self._merge_results(results_generic, results_image)

        # 步骤3：过滤出图片类型的结果
        image_results = [r for r in merged_results if r["metadata"].get("chunk_type") == "image"]

        print(f"   📊 候选图片数量: {len(image_results)}")

        if not image_results:
            print("   ⚠️  未找到相关图片")
            return []

        # 步骤4：多维度评分和重排序
        scored_results = self._score_and_rerank(image_results, query, generic_rewritten, image_rewritten)

        # 步骤5：应用元数据过滤
        if filters:
            scored_results = self._apply_filters(scored_results, filters)

        # 步骤6：返回 Top-K
        final_results = scored_results[:top_k]

        print(f"   ✨ 最终返回: {len(final_results)} 张图片\n")

        # 格式化输出
        return self._format_results(final_results)

    def _merge_results(self, results1: List[Dict], results2: List[Dict]) -> List[Dict]:
        """
        合并两次检索的结果（去重）

        使用文本前 50 字符作为唯一标识
        """
        seen_texts = set()
        merged = []

        # 优先保留第一次检索的结果
        for result in results1 + results2:
            text_id = result.get("text", "")[:50]
            if text_id not in seen_texts:
                seen_texts.add(text_id)
                merged.append(result)

        return merged

    def _score_and_rerank(
            self,
            images: List[Dict],
            original_query: str,
            generic_rewritten: str,
            image_rewritten: str
    ) -> List[Dict]:
        """
        多维度评分和重排序

        评分维度：
        1. 向量相似度（来自稠密检索）
        2. BM25 关键词匹配分数
        3. OCR 文本匹配度
        4. 图片描述匹配度
        """
        import jieba

        scored_images = []

        for img in images:
            meta = img["metadata"]

            # 维度1：向量相似度（ChromaDB 返回的是 distance，转换为 similarity）
            distance = img.get("distance")
            vector_score = 1 - distance if distance is not None else 0.5

            # 维度2：BM25 分数
            bm25_score = img.get("score", 0)
            # 归一化 BM25 分数到 0-1 范围
            bm25_normalized = min(bm25_score / 10.0, 1.0) if bm25_score > 0 else 0

            # 维度3：OCR 文本匹配度
            ocr_text = meta.get("ocr_text", "")
            ocr_score = self._calculate_text_match(original_query, ocr_text)

            # 维度4：图片描述匹配度
            description = meta.get("description", "")
            desc_score = self._calculate_text_match(original_query, description)

            # 综合评分
            final_score = (
                    self.weights["vector_similarity"] * vector_score +
                    self.weights["bm25_score"] * bm25_normalized +
                    self.weights["ocr_match"] * ocr_score +
                    self.weights["description_match"] * desc_score
            )

            scored_images.append({
                **img,
                "final_score": final_score,
                "score_details": {
                    "vector_similarity": vector_score,
                    "bm25_score": bm25_normalized,
                    "ocr_match": ocr_score,
                    "description_match": desc_score
                }
            })

        # 按综合评分降序排序
        scored_images.sort(key=lambda x: x["final_score"], reverse=True)

        return scored_images

    def _calculate_text_match(self, query: str, text: str) -> float:
        """
        计算查询文本和目标文本的匹配度

        使用简单的关键词重叠率
        """
        if not query or not text:
            return 0.0

        import jieba

        # 分词
        query_tokens = set([t for t in jieba.cut(query) if t.strip() and len(t) > 1])
        text_tokens = set([t for t in jieba.cut(text) if t.strip() and len(t) > 1])

        if not query_tokens or not text_tokens:
            return 0.0

        # 计算交集
        intersection = query_tokens.intersection(text_tokens)

        # Jaccard 相似度
        union = query_tokens.union(text_tokens)
        jaccard = len(intersection) / len(union) if union else 0

        # 召回率（查询中有多少词在文本中出现）
        recall = len(intersection) / len(query_tokens) if query_tokens else 0

        # 综合得分（更看重召回率）
        match_score = 0.3 * jaccard + 0.7 * recall

        return min(match_score, 1.0)

    def _apply_filters(self, images: List[Dict], filters: Dict[str, Any]) -> List[Dict]:
        """
        应用元数据过滤

        支持的过滤条件：
        - file_id: 精确匹配文件 ID
        - page: 精确匹配页码
        - original_file: 模糊匹配原始文件名
        - chunk_type: 精确匹配类型
        """
        filtered = []

        for img in images:
            meta = img["metadata"]
            match = True

            # 文件 ID 过滤
            if "file_id" in filters:
                if meta.get("file_id") != filters["file_id"]:
                    match = False

            # 页码过滤
            if "page" in filters:
                if meta.get("page") != filters["page"]:
                    match = False

            # 原始文件名过滤（模糊匹配）
            if "original_file" in filters:
                original_file = meta.get("original_file", "")
                if filters["original_file"].lower() not in original_file.lower():
                    match = False

            # 类型过滤
            if "chunk_type" in filters:
                if meta.get("chunk_type") != filters["chunk_type"]:
                    match = False

            if match:
                filtered.append(img)

        return filtered

    def _format_results(self, images: List[Dict]) -> List[Dict]:
        """
        格式化输出结果（保持与原接口兼容）
        """
        formatted = []

        for img in images:
            meta = img["metadata"]

            formatted.append({
                "image_path": meta.get("image_path"),
                "image_name": meta.get("image_name", ""),
                "description": meta.get("description", ""),
                "ocr_text": meta.get("ocr_text", ""),
                "page": meta.get("page"),
                "file_id": meta.get("file_id"),
                "distance": img.get("distance"),
                "final_score": img.get("final_score"),
                "score_details": img.get("score_details", {})
            })

        return formatted
