import json, re, uuid, os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import chromadb
from openai import OpenAI
import config_data as config


# ===================== 通用文本重叠切分工具 =====================
def split_text_with_overlap(
    text: str,
    chunk_size: int = 500,
    overlap_tokens: int = 150,
) -> List[str]:
    sentences = re.split(r'(?<=[。！？.!?\n])', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [text] if text.strip() else []

    def char_to_token_approx(s: str) -> int:
        chinese = len(re.findall(r'[\u4e00-\u9fff]', s))
        other = len(s) - chinese
        return int(chinese * 1.2 + other)

    chunks = []
    current_chunk = ""
    current_tokens = 0

    for sent in sentences:
        sent_tokens = char_to_token_approx(sent)
        if current_tokens + sent_tokens > chunk_size and current_tokens > 0:
            chunks.append(current_chunk.strip())
            if overlap_tokens > 0:
                tail = current_chunk[-int(overlap_tokens * 2):]
                tail_sents = re.split(r'(?<=[。！？.!?\n])', tail)
                overlap_sents = []
                token_count = 0
                for ts in reversed(tail_sents):
                    t = char_to_token_approx(ts)
                    if token_count + t > overlap_tokens:
                        break
                    overlap_sents.insert(0, ts)
                    token_count += t
                overlap_text = "".join(overlap_sents).strip()
                current_chunk = overlap_text + sent
                current_tokens = char_to_token_approx(current_chunk)
            else:
                current_chunk = sent
                current_tokens = sent_tokens
        else:
            current_chunk += sent
            current_tokens += sent_tokens

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# ===================== 百炼 Embedding 客户端 =====================
class BailianEmbedding:
    def __init__(self):
        self.client = OpenAI(
            api_key=config.EMBEDDING_MODEL_KEY,
            base_url=config.BAILIAN_BASE_URL,
        )
        self.model = config.EMBEDDING_MODEL

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量文本转向量（自动分批，每批最多10条）"""
        all_embeddings = []
        batch_size = 10  # 百炼限制
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = self.client.embeddings.create(
                model=self.model,
                input=batch,
                encoding_format="float",
            )
            all_embeddings.extend([d.embedding for d in resp.data])
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


# ===================== Chunk 构造 =====================
def build_chunks_from_metadata(meta: dict, markdown_path: Path) -> List[Dict[str, Any]]:
    chunks = []
    file_id = meta["file_id"]
    file_type = meta["file_type"]
    md_text = markdown_path.read_text(encoding="utf-8")

    if file_type == "pdf":
        page_sections = md_text.split("## 第 ")
        for section in page_sections[1:]:
            lines = section.split("\n", 1)
            if len(lines) < 2:
                continue
            page_num_str = lines[0].strip()
            content = lines[1].strip()
            try:
                page_num = int(page_num_str.split()[0])
            except:
                continue

            parts = content.split("### 📷 图片:")
            page_text = parts[0].strip()

            text_chunks = split_text_with_overlap(
                page_text,
                chunk_size=500,
                overlap_tokens=150,
            )
            for chunk_text in text_chunks:
                if chunk_text:
                    chunks.append({
                        "text": chunk_text,
                        "metadata": {
                            "file_id": file_id,
                            "page": page_num,
                            "chunk_type": "text",
                            "original_file": meta.get("file_name", ""),
                        }
                    })

            for img_block in parts[1:]:
                img_lines = img_block.strip().split("\n")
                if not img_lines:
                    continue
                img_name = img_lines[0].strip()
                desc, ocr = "", ""
                in_desc = in_ocr = False
                for line in img_lines[1:]:
                    if line.startswith("**视觉描述（图搜图）**"):
                        in_desc = True
                        continue
                    if line.startswith("**图片内文字（OCR）**"):
                        in_desc = False
                        in_ocr = True
                        continue
                    if line.startswith("![]"):
                        in_ocr = False
                        continue
                    if in_desc and line.startswith("> "):
                        desc += line[2:].strip() + " "
                    if in_ocr and line.strip().startswith("```"):
                        continue
                    if in_ocr and not line.startswith("```"):
                        ocr += line.strip() + " "
                desc = desc.strip()
                ocr = ocr.strip()

                context_prefix = page_text[-150:] if len(page_text) > 150 else page_text
                search_text = f"上下文：{context_prefix}\n图片描述：{desc}\n图片文字：{ocr}"

                image_path = str(Path(config.DATA_ROOT) / file_id / "images" / img_name)
                chunks.append({
                    "text": search_text,
                    "metadata": {
                        "file_id": file_id,
                        "page": page_num,
                        "chunk_type": "image",
                        "image_name": img_name,
                        "description": desc,
                        "ocr_text": ocr,
                        "image_path": image_path,
                        "original_file": meta.get("file_name", ""),
                    }
                })

    elif file_type in ("docx", "image"):
        text_chunks = split_text_with_overlap(
            md_text,
            chunk_size=500,
            overlap_tokens=150,
        )
        for chunk_text in text_chunks:
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "file_id": file_id,
                        "chunk_type": "text",
                        "original_file": meta.get("file_name", ""),
                    }
                })
        for img in meta.get("images", []):
            desc = img.get("description", "")
            ocr = img.get("ocr_text", "")
            search_text = f"图片描述：{desc}\n图片文字：{ocr}"
            chunks.append({
                "text": search_text,
                "metadata": {
                    "file_id": file_id,
                    "chunk_type": "image",
                    "image_name": img["image_name"],
                    "description": desc,
                    "ocr_text": ocr,
                    "image_path": img["image_path"],
                    "original_file": meta.get("file_name", ""),
                }
            })

    return chunks


# ===================== 向量数据库管理（含索引日志） =====================
class VectorStore:
    def __init__(self, persist_dir: str = config.CHROMA_DB_DIR):
        self.persist_dir = persist_dir
        self.embedder = BailianEmbedding()
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="rag_multimodal",
            metadata={"hnsw:space": "cosine"}
        )
        self.log_file = Path(persist_dir) / "index_log.json"

        self.bm25_texts = []
        self.bm25_metadatas = []

    def _write_index_log(self, operation_id: str, file_id: str, chunks: List[Dict[str, Any]]):
        if self.log_file.exists():
            with open(self.log_file, "r", encoding="utf-8") as f:
                try:
                    log = json.load(f)
                except json.JSONDecodeError:
                    log = []
        else:
            log = []

        entry = {
            "operation_id": operation_id,
            "file_id": file_id,
            "timestamp": datetime.now().isoformat(),
            "num_chunks": len(chunks),
            "chunks": []
        }
        for i, chunk in enumerate(chunks):
            chunk_summary = {
                "chunk_index": i,
                "chunk_type": chunk["metadata"].get("chunk_type"),
                "original_file": chunk["metadata"].get("original_file", ""),
            }
            if chunk["metadata"].get("chunk_type") == "image":
                chunk_summary["image_path"] = chunk["metadata"].get("image_path", "")
            entry["chunks"].append(chunk_summary)

        log.append(entry)
        with open(self.log_file, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)

    def add_chunks(self, chunks: List[Dict[str, Any]], operation_id: str, file_id: str):
        """批量插入向量并记录索引日志"""
        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        ids = [f"{file_id}_{i}" for i, chunk in enumerate(chunks)]

        embeddings = self.embedder.embed_texts(texts)
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )

        self.bm25_texts.extend(texts)
        self.bm25_metadatas.extend(metadatas)

        self._write_index_log(operation_id, file_id, chunks)

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """检索接口"""
        query_emb = self.embedder.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
        )
        output = []
        if results and results['ids']:
            for i in range(len(results['ids'][0])):
                output.append({
                    "id": results['ids'][0][i],
                    "text": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "distance": results['distances'][0][i] if results.get('distances') else None,
                })
        return output

    def get_all_documents(self) -> tuple:
        return self.bm25_texts, self.bm25_metadatas

# ===================== 文件级索引入口 =====================
def index_file(file_id: str) -> int:
    """
    对已转换的文件进行索引：切分、向量化、存储，并写入索引日志。
    返回入库的 Chunk 数量。
    """
    meta_path = Path(config.DATA_ROOT) / file_id / "metadata.json"
    md_path = Path(config.DATA_ROOT) / file_id / "output.md"
    if not meta_path.exists() or not md_path.exists():
        raise FileNotFoundError(f"文件 {file_id} 的元数据或 Markdown 不存在")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    chunks = build_chunks_from_metadata(meta, md_path)

    # 生成唯一的操作 ID
    operation_id = f"idx_{uuid.uuid4().hex[:12]}"
    store = VectorStore()
    store.add_chunks(chunks, operation_id, file_id)
    print(f"✅ 索引完成：{len(chunks)} 个 Chunk 已存入向量库，操作 ID: {operation_id}")
    return len(chunks)


if __name__ == "__main__":
    # ========== 👇 只需修改这一行：你的 output.md 路径 ==========
    TEST_MD_PATH = r"D:\python\Openai\Multimodal_rag\data\多模态测试文档_1777797353\output.md"
    # =========================================================

    md_path = Path(TEST_MD_PATH)
    if not md_path.exists():
        print(f"❌ Markdown 文件不存在: {md_path}")
        exit(1)

    # 自动读取同目录下的 metadata.json
    meta_path = md_path.parent / "metadata.json"
    if not meta_path.exists():
        print(f"❌ 元数据文件不存在: {meta_path}")
        print("   请确保 pipeline 已正常生成 metadata.json")
        exit(1)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    original_name = meta.get("file_name", "unknown")
    file_type = meta.get("file_type", "pdf")

    print(f"🚀 开始索引 Markdown 文件")
    print(f"   Markdown文件: {md_path}")
    print(f"   原始文件: {original_name}  类型: {file_type}")

    chunks = build_chunks_from_metadata(meta, md_path)
    print(f"   生成 {len(chunks)} 个 Chunk（文本块 + 图片块）")

    store = VectorStore()
    operation_id = f"idx_{uuid.uuid4().hex[:12]}"
    store.add_chunks(chunks, operation_id, meta["file_id"])
    print(f"✅ 索引完成！")
    print(f"   操作 ID: {operation_id}")
    print(f"   向量库路径: {config.CHROMA_DB_DIR}")
    print(f"   索引日志: {config.CHROMA_DB_DIR}/index_log.json")