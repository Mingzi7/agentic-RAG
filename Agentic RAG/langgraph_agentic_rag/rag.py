import json, base64, time
from pathlib import Path
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict
from langchain_community.chat_models.tongyi import ChatTongyi
import dashscope
from chunk_Vector_data import VectorStore
from query_rewriter import QueryRewriter
from hybrid_retriever import HybridRetriever
from image_search_optimizer import ImageSearchOptimizer
from image_intent_classifier import ImageIntentClassifier
import config_data as config


# ==================== 长期记忆 ====================
class FileChatMessageHistory(BaseChatMessageHistory):
    """持久化到 JSON 文件的对话历史"""

    def __init__(self, session_id: str, base_dir: str = config.CHAT_HISTORY_DIR):
        self.session_id = session_id
        self.file_path = Path(base_dir) / f"{session_id}.json"
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._messages: list[BaseMessage] = self._load()

    def _load(self) -> list[BaseMessage]:
        if self.file_path.exists():
            with open(self.file_path, "r", encoding="utf-8") as f:
                try:
                    return messages_from_dict(json.load(f))
                except Exception:
                    return []
        return []

    def _save(self):
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(messages_to_dict(self._messages), f, ensure_ascii=False, indent=2)

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)
        self._save()

    def clear(self) -> None:
        self._messages = []
        self._save()

    @property
    def messages(self) -> list[BaseMessage]:
        return self._messages


def get_session_history(session_id: str) -> FileChatMessageHistory:
    return FileChatMessageHistory(session_id)


# ==================== VLM 处理器 (用于理解图片) ====================
class VLMImageDescriber:
    """使用 qwen-vl 系列模型为图片生成详细描述"""

    def __init__(self):
        dashscope.api_key = config.BAILIAN_API_KEY

    def describe(self, image_path: str) -> str:
        if not Path(image_path).exists():
            return "[图片缺失]"

        image_uri = f"file://{Path(image_path).absolute().as_posix()}"

        messages = [
            {
                "role": "system",
                "content": [{"text": "你是一个图片分析专家，请用一段中文详细描述图片内容，包括物体、文字、图表等信息。"}]
            },
            {
                "role": "user",
                "content": [
                    {"image": image_uri},
                    {"text": "请详细描述这张图片。"}
                ]
            }
        ]

        try:
            response = dashscope.MultiModalConversation.call(
                model=config.MODEL_VL,
                messages=messages
            )

            if response.status_code == 200:
                return response.output.choices[0].message.content[0]['text']
            else:
                return f"[图片分析失败: {response.code} - {response.message}]"
        except Exception as e:
            return f"[VLM调用异常: {str(e)}]"


# ==================== RAG 服务 ====================
class RagService:
    def __init__(self):
        self.vector_store = VectorStore()
        self.query_rewriter = QueryRewriter()

        self.hybrid_retriever = HybridRetriever(self.vector_store, top_k=5)

        self._initialize_bm25()

        self.image_search_optimizer = ImageSearchOptimizer(self.hybrid_retriever)

        self.image_intent_classifier = ImageIntentClassifier()

        self.vlm_describer = VLMImageDescriber()

        self.max_llm = ChatTongyi(
            model=config.MODEL_MAX,
            dashscope_api_key=config.QWEN_MAX_API_KEY,
            temperature=0.1,
            max_tokens=2000,
        )

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个严谨的文档助手。请严格根据以下参考资料回答用户问题，"
                       "资料中可能包含图片描述。如果参考资料无法回答问题，请如实告知。\n\n参考资料:\n{context}"),
            MessagesPlaceholder("history"),
            ("user", "请回答用户提问:{input}")
        ])

        self.base_chain = (
                RunnablePassthrough.assign(
                    context=lambda x: self._build_context_with_hybrid_search(x)
                )
                | self.prompt
                | self.max_llm
                | StrOutputParser()
        )

        self.conversation_chain = RunnableWithMessageHistory(
            self.base_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def _initialize_bm25(self):
        """初始化 BM25 索引"""
        try:
            texts, metadatas = self.vector_store.get_all_documents()
            if texts:
                self.hybrid_retriever.add_documents_for_bm25(texts, metadatas)
                print(f"✅ BM25 索引初始化完成: {len(texts)} 个文档")
            else:
                print("ℹ️  暂无文档，BM25 索引将在添加文档时构建")
        except Exception as e:
            print(f"⚠️  BM25 索引初始化失败: {e}")

    def ask_stream(self, query: str, session_id: str = "default"):
        """流式返回回答的每个 token"""
        conf = {"configurable": {"session_id": session_id}}
        for chunk in self.conversation_chain.stream({"input": query}, config=conf):
            yield chunk

    def ask(self, query: str, session_id: str = "default") -> str:
        """普通调用：内部调用流式并拼接为完整字符串"""
        full = ""
        for chunk in self.ask_stream(query, session_id):
            full += chunk
        return full

    def _build_context_with_hybrid_search(self, data: dict) -> str:
        """
        带查询改写和混合检索的上下文构建

        Args:
            data: 包含 'input'（原始用户问题）和 'history'（对话历史）的字典

        Returns:
            检索到的上下文文本
        """
        original_query = data["input"]
        history = data.get("history", [])

        context_text = ""
        if history and len(history) > 0:
            recent_history = history[-6:]
            context_parts = []
            for msg in recent_history:
                role = "用户" if msg.type == "human" else "助手"
                context_parts.append(f"{role}: {msg.content[:100]}")
            context_text = "\n".join(context_parts)

        rewritten_query = self.query_rewriter.rewrite(original_query, context_text)
        print(f"🔍 原始查询: {original_query}")
        print(f"✨ 改写查询: {rewritten_query}")

        docs_data = self.hybrid_retriever.hybrid_search(rewritten_query, top_k=5)

        parts = []
        for doc_data in docs_data:
            meta = doc_data["metadata"]
            text = doc_data["text"]

            if meta.get("chunk_type") == "image":
                image_path = meta.get("image_path", "")
                vlm_desc = self.vlm_describer.describe(image_path)
                original_info = meta.get("original_text", "")
                parts.append(f"[图片: {meta.get('image_name', '')}]\nVLM理解: {vlm_desc}\n附加上下文: {original_info}")
            else:
                parts.append(text)

        return "\n\n".join(parts)

    def add_document(self, file_path: str) -> str:
        """处理任意文件，转换并索引，返回 file_id"""
        from run import run_conversion
        from chunk_Vector_data import index_file

        if not file_path.endswith(".md"):
            result = run_conversion(file_path)
            file_id = result["file_id"]
        else:
            path = Path(file_path)
            file_id = path.parent.name
            meta_path = path.parent / "metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"缺少 metadata.json: {meta_path}")

        index_file(file_id)

        self._initialize_bm25()

        return file_id

    def search_images(self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[dict]:
        """
        以文搜图（优化版）：用自然语言描述搜索相关图片

        Args:
            query: 图片描述文本
            top_k: 返回结果数量
            filters: 可选的过滤条件，如 {"file_id": "xxx", "page": 3}

        Returns:
            图片元数据列表，包含评分信息
        """
        return self.image_search_optimizer.search_images_optimized(
            query=query,
            top_k=top_k,
            filters=filters
        )

    def search_images_by_image(self, image_path: str, top_k: int = 5) -> dict:
        """
        以图搜图：上传图片，用 VLM 生成描述后检索相似图片
        """
        query_description = self.vlm_describer.describe(image_path)
        print(f"🖼️ 图搜图 - VLM 描述长度: {len(query_description)} 字符")

        raw_results = self.vector_store.search(query_description, top_k=top_k * 2)

        images = []
        for res in raw_results:
            meta = res["metadata"]
            if meta.get("chunk_type") == "image":
                images.append({
                    "image_path": meta.get("image_path"),
                    "image_name": meta.get("image_name", ""),
                    "description": meta.get("description", ""),
                    "ocr_text": meta.get("ocr_text", ""),
                    "page": meta.get("page"),
                    "file_id": meta.get("file_id"),
                    "distance": res.get("distance")
                })

        return {
            "query_description": query_description,
            "results": images[:top_k]
        }

    def get_relevant_images_for_answer(self, query: str, top_k: int = 3) -> List[dict]:
        """
        为问答获取相关图片（用于聊天界面展示）
        只有当问题确实需要图片时才进行搜索
        """
        needs_image = self.image_intent_classifier.classify(query)
        if needs_image:
            return self.search_images(query, top_k=top_k)
        else:
            print(f"💡 问题 '{query}' 不需要图片搜索，跳过图片检索")
            return []


# ==================== 命令行测试 ====================
if __name__ == "__main__":
    test_queries = [
        "第一个图片是什么？",
    ]
    session_id = "user_001"

    service = RagService()
    print("🧪 开始 RAG 流式测试（session_id =", session_id, "）\n")

    for i, question in enumerate(test_queries, 1):
        print(f"👤 第{i}轮提问: {question}")
        print("🤖 回答: ", end="", flush=True)
        for chunk in service.ask_stream(question, session_id):
            print(chunk, end="", flush=True)
        print("\n" + "-" * 50 + "\n")

    print("✅ 测试完成！历史记录已保存到 chat_history/{}.json".format(session_id))

