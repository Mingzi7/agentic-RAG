from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
import jieba
import numpy as np
from chunk_Vector_data import VectorStore


class HybridRetriever:
    """混合检索器：结合稠密检索和稀疏检索"""

    def __init__(self, vector_store: VectorStore, top_k: int = 5):

        self.vector_store = vector_store
        self.top_k = top_k

        # BM25 索引（延迟初始化）
        self.bm25 = None
        self.documents = []
        self.doc_metadata = []

        # RRF 参数
        self.k = 60  # RRF 平滑常数，通常取 60

    def add_documents_for_bm25(self, texts: List[str], metadatas: List[Dict]):

        if not texts:
            print("⚠️  没有文档可添加到 BM25 索引")
            return

        print(f"🔨 正在构建 BM25 索引... ({len(texts)} 个文档)")

        # 中文分词
        tokenized_docs = []
        for text in texts:
            # 使用 jieba 进行中文分词
            tokens = list(jieba.cut(text))
            # 过滤空白字符
            filtered_tokens = [t for t in tokens if t.strip()]
            tokenized_docs.append(filtered_tokens)

        # 构建 BM25 索引
        self.bm25 = BM25Okapi(tokenized_docs)
        self.documents = texts
        self.doc_metadata = metadatas

        print(f"✅ BM25 索引构建完成: {len(texts)} 个文档, {len(tokenized_docs)} 个分词文档")

    def dense_search(self, query: str, top_k: int = None) -> List[Dict]:

        if top_k is None:
            top_k = self.top_k * 2

        results = self.vector_store.search(query, top_k=top_k)
        return results

    def sparse_search(self, query: str, top_k: int = None) -> List[Dict]:

        if top_k is None:
            top_k = self.top_k * 2

        if self.bm25 is None:
            print("⚠️  BM25 索引未初始化，返回空结果")
            return []

        # 中文分词
        query_tokens = list(jieba.cut(query))
        query_tokens = [t for t in query_tokens if t.strip()]

        if not query_tokens:
            print("⚠️  查询分词结果为空")
            return []

        # BM25 评分
        scores = self.bm25.get_scores(query_tokens)

        # 获取 Top-K 索引
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有评分的文档
                results.append({
                    "id": f"bm25_{idx}",
                    "text": self.documents[idx],
                    "metadata": self.doc_metadata[idx],
                    "score": float(scores[idx])
                })

        return results

    def rrf_fusion(self,
                   dense_results: List[Dict],
                   sparse_results: List[Dict],
                   top_k: int = None) -> List[Dict]:

        if top_k is None:
            top_k = self.top_k

        # 用于存储每个文档的 RRF 分数
        doc_scores = {}

        # 处理稠密检索结果
        for rank, doc in enumerate(dense_results, 1):

            doc_id = doc.get("text", "")[:50]

            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    "doc": doc,
                    "score": 0,
                    "dense_rank": rank,
                    "sparse_rank": None
                }

            # RRF 公式：1 / (k + rank)
            doc_scores[doc_id]["score"] += 1 / (self.k + rank)
            doc_scores[doc_id]["dense_rank"] = rank

        # 处理稀疏检索结果
        for rank, doc in enumerate(sparse_results, 1):
            doc_id = doc.get("text", "")[:50]

            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    "doc": doc,
                    "score": 0,
                    "dense_rank": None,
                    "sparse_rank": rank
                }

            doc_scores[doc_id]["score"] += 1 / (self.k + rank)
            doc_scores[doc_id]["sparse_rank"] = rank

        # 按 RRF 分数降序排序
        sorted_docs = sorted(
            doc_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        # 提取最终的文档列表
        final_results = [item["doc"] for item in sorted_docs[:top_k]]

        return final_results

    def hybrid_search(self, query: str, top_k: int = None) -> List[Dict]:

        if top_k is None:
            top_k = self.top_k

        print(f"\n🔍 开始混合检索: '{query}'")

        # 执行两种检索
        dense_results = self.dense_search(query, top_k=top_k)
        sparse_results = self.sparse_search(query, top_k=top_k)

        print(f"   📊 稠密检索结果: {len(dense_results)} 条")
        print(f"   📊 稀疏检索结果: {len(sparse_results)} 条")

        # RRF 融合
        fused_results = self.rrf_fusion(dense_results, sparse_results, top_k=top_k)

        print(f"   ✨ 融合后结果: {len(fused_results)} 条\n")

        return fused_results

    def update_index(self, new_texts: List[str], new_metadatas: List[Dict]):

        if not new_texts:
            return

        print(f"🔄 增量更新 BM25 索引: +{len(new_texts)} 个文档")

        # 合并文档
        self.documents.extend(new_texts)
        self.doc_metadata.extend(new_metadatas)

        # 重新构建索引
        tokenized_docs = []
        for text in self.documents:
            tokens = list(jieba.cut(text))
            filtered_tokens = [t for t in tokens if t.strip()]
            tokenized_docs.append(filtered_tokens)

        self.bm25 = BM25Okapi(tokenized_docs)
        print(f"✅ BM25 索引更新完成: 总计 {len(self.documents)} 个文档")
