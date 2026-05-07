import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import os
import json
import time
from pathlib import Path
from rag import RagService
from run import process_uploaded_file
from chunk_Vector_data import index_file
import config_data as config
from langgraph_agentic_rag.React_Graph.graph import AgenticRAGApp
from langgraph_agentic_rag.React_Graph.hybrid_router import HybridRouterApp

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="多模态 RAG 智能助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🤖 多模态 RAG 智能助手")
st.caption("基于 LangGraph Agent 架构 · 支持 PDF、Word、图片等多种格式")
st.divider()

# ==================== 初始化 Session State ====================
if "rag_service" not in st.session_state:
    st.session_state.rag_service = RagService()

if "agent_app" not in st.session_state:
    with st.spinner("🚀 正在初始化 Agent 系统..."):
        st.session_state.agent_app = AgenticRAGApp()

if "hybrid_router" not in st.session_state:
    with st.spinner("🚀 正在初始化混合路由引擎..."):
        st.session_state.hybrid_router = HybridRouterApp()

if "use_agent_mode" not in st.session_state:
    st.session_state.use_agent_mode = True

if "agent_engine_type" not in st.session_state:
    st.session_state.agent_engine_type = "auto"

if "session_id" not in st.session_state:
    st.session_state.session_id = "user_001"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files_info" not in st.session_state:
    st.session_state.uploaded_files_info = []

if "search_results" not in st.session_state:
    st.session_state.search_results = None

if "image_search_results" not in st.session_state:
    st.session_state.image_search_results = None


# ==================== 辅助函数 ====================
def load_chat_history():
    """从 JSON 文件加载聊天历史"""
    history_path = Path(config.CHAT_HISTORY_DIR) / f"{st.session_state.session_id}.json"
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            try:
                messages = json.load(f)
                return messages
            except:
                return []
    return []


def save_message(role, content):
    """保存消息到 session state"""
    st.session_state.messages.append({"role": role, "content": content})


def clear_chat():
    """清空当前会话的聊天记录"""
    st.session_state.messages = []
    history_path = Path(config.CHAT_HISTORY_DIR) / f"{st.session_state.session_id}.json"
    if history_path.exists():
        history_path.unlink()


def format_file_size(size_bytes):
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def display_image_with_score(img_info, col, show_details=False):
    """
    增强的图片展示组件（显示评分信息）

    Args:
        img_info: 图片信息字典
        col: Streamlit 列对象
        show_details: 是否显示详细评分
    """
    img_path = img_info.get('image_path', '')
    if os.path.exists(img_path):
        try:
            # 构建标题（包含评分）
            final_score = img_info.get('final_score')
            if final_score:
                caption = f"{img_info.get('image_name', '')}\n综合评分: {final_score:.3f}"
            else:
                similarity = 1 - img_info['distance'] if img_info.get('distance') else 0
                caption = f"{img_info.get('image_name', '')}\n相似度: {similarity:.2%}"

            col.image(img_path, use_column_width=True, caption=caption)

            if show_details:
                with col.expander("📊 查看详情", expanded=False):
                    col.write(f"**所属文件**: `{img_info.get('file_id', 'N/A')}`")
                    col.write(f"**页码**: {img_info.get('page', 'N/A')}")

                    # 显示评分详情
                    score_details = img_info.get('score_details', {})
                    if score_details:
                        col.markdown("**评分详情**:")
                        col.progress(score_details.get('vector_similarity', 0),
                                     text=f"向量相似度: {score_details.get('vector_similarity', 0):.3f}")
                        col.progress(score_details.get('bm25_score', 0),
                                     text=f"关键词匹配: {score_details.get('bm25_score', 0):.3f}")
                        col.progress(score_details.get('ocr_match', 0),
                                     text=f"OCR 匹配: {score_details.get('ocr_match', 0):.3f}")
                        col.progress(score_details.get('description_match', 0),
                                     text=f"描述匹配: {score_details.get('description_match', 0):.3f}")

                    desc = img_info.get('description', '')
                    if desc:
                        col.write(f"**视觉描述**: {desc[:200]}...")

                    ocr = img_info.get('ocr_text', '')
                    if ocr:
                        col.write(f"**OCR 文字**: {ocr[:200]}...")
        except Exception as e:
            col.error(f"加载图片失败: {str(e)}")
    else:
        col.warning(f"图片不存在")


# ==================== 侧边栏 ====================
with st.sidebar:
    st.header("⚙️ 系统设置")

    # Agent 模式切换
    st.subheader("🤖 Agent 模式")
    use_agent = st.toggle(
        "启用 Agent 智能模式",
        value=st.session_state.use_agent_mode,
        help="开启后系统将自动识别意图并选择最优策略"
    )
    st.session_state.use_agent_mode = use_agent

    if use_agent:
        engine_type = st.radio(
            "选择 Agent 引擎",
            options=["auto", "workflow", "react"],
            format_func=lambda x: {
                "auto": "🔀 自动路由（推荐）",
                "workflow": "⚡ 工作流模式",
                "react": "🧠 ReAct Agent"
            }[x],
            help="自动路由会根据问题复杂度智能选择引擎"
        )
        st.session_state.agent_engine_type = engine_type

        if engine_type == "auto":
            st.info("""
            **自动路由模式：**
            - 🔀 智能判断问题复杂度
            - ⚡ 简单问题使用工作流（快速）
            - 🧠 复杂问题使用ReAct（强大）
            """)
        elif engine_type == "workflow":
            st.info("""
            **工作流模式特性：**
            - 🎯 智能意图识别
            - 🔀 自主决策检索策略
            - 🖼️ 自动判断是否需要图片
            - ✨ 查询自动优化改写
            """)
        else:
            st.info("""
            **ReAct Agent 特性：**
            - 🧠 深度推理能力
            - 🛠️ 动态工具调用
            - 🔄 迭代优化答案
            - 📊 多步任务处理
            """)
    else:
        st.info("""
        **传统 RAG 模式：**
        - ⚡ 响应速度更快
        - 📊 流程稳定可控
        - 🔍 固定混合检索
        """)

    st.divider()

    st.header("📁 知识库管理")

    # 🔥 改进1：支持多文件批量上传
    uploaded_files = st.file_uploader(
        "上传文档到知识库",
        type=['pdf', 'docx', 'doc', 'png', 'jpg', 'jpeg', 'bmp', 'webp'],
        accept_multiple_files=True,
        help="支持 PDF、Word 文档和常见图片格式，可多选"
    )

    if uploaded_files:
        st.info(f"已选择 {len(uploaded_files)} 个文件")

        #  改进2：批量处理按钮 + 进度显示
        if st.button("🚀 开始处理并索引", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()

            success_count = 0
            failed_files = []

            for idx, uploaded_file in enumerate(uploaded_files):
                try:
                    file_name = uploaded_file.name
                    file_size = uploaded_file.size / 1024

                    status_text.text(f"正在处理: {file_name} ({file_size:.2f} KB)")

                    # 调用处理流程
                    result = process_uploaded_file(uploaded_file, file_name)

                    with st.spinner("正在建立向量索引..."):
                        file_id = result["file_id"]
                        num_chunks = index_file(file_id)

                    file_info = {
                        "file_id": file_id,
                        "filename": file_name,
                        "markdown_path": result["markdown_path"],
                        "metadata_path": result["metadata_path"],
                        "num_chunks": num_chunks,
                        "processed_at": "刚刚"
                    }
                    st.session_state.uploaded_files_info.append(file_info)

                    success_count += 1
                    progress_bar.progress((idx + 1) / len(uploaded_files))

                except Exception as e:
                    failed_files.append(f"{file_name}: {str(e)}")

            progress_bar.progress(1.0)

            # 🔥 改进3：详细的处理结果统计
            if success_count > 0:
                st.success(f"✅ 成功处理 {success_count} 个文件！")

            if failed_files:
                st.error("❌ 以下文件处理失败：")
                for fail_msg in failed_files:
                    st.warning(fail_msg)

            status_text.text("所有文件处理完成！")
            time.sleep(2)
            progress_bar.empty()
            status_text.empty()

    st.divider()

    # 搜索功能
    st.header("🔍 图片搜索")
    search_mode = st.radio("搜索模式", ["以文搜图", "以图搜图"])

    if search_mode == "以文搜图":
        text_query = st.text_input("输入图片描述", placeholder="例如：带红色印章的合同页面")
        top_k_images = st.slider("返回结果数量", 1, 10, 5)

        # 🔥 新增：高级过滤选项（折叠显示）
        with st.expander("⚙️ 高级过滤选项", expanded=False):
            # 从已上传文件中选择
            file_options = ["全部文件"] + [info['filename'] for info in st.session_state.uploaded_files_info]
            selected_file = st.selectbox("限定文件", file_options)

            page_filter = st.number_input("限定页码（0表示不限）", min_value=0, max_value=100, value=0, step=1)

        # 构建过滤条件
        filters = {}
        if selected_file != "全部文件":
            # 查找对应的 file_id
            for info in st.session_state.uploaded_files_info:
                if info['filename'] == selected_file:
                    filters['file_id'] = info['file_id']
                    break

        if page_filter > 0:
            filters['page'] = page_filter

        if st.button("🔎 搜索图片", type="primary", use_container_width=True):
            if text_query.strip():
                with st.spinner("正在搜索..."):
                    results = st.session_state.rag_service.search_images(
                        text_query,
                        top_k=top_k_images,
                        filters=filters if filters else None
                    )
                    st.session_state.search_results = results

                    if results:
                        st.success(f"找到 {len(results)} 张相关图片")
                    else:
                        st.warning("未找到相关图片")
            else:
                st.warning("请输入搜索描述")

    else:
        image_query = st.file_uploader("上传图片进行搜索", type=['png', 'jpg', 'jpeg', 'bmp', 'webp'], key="img_search")
        top_k_images = st.slider("返回结果数", 1, 10, 5, key="img_slider")

        if image_query and st.button("🔎 以图搜图", type="primary", use_container_width=True, key="img_search_btn"):
            import tempfile

            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(image_query.name).suffix) as tmp:
                tmp.write(image_query.getvalue())
                tmp_path = tmp.name

            with st.spinner("正在分析图片并搜索..."):
                try:
                    result_dict = st.session_state.rag_service.search_images_by_image(tmp_path, top_k=top_k_images)
                    st.session_state.image_search_results = result_dict

                    os.unlink(tmp_path)

                    if result_dict['results']:
                        st.success(f"查询描述: {result_dict['query_description'][:100]}...")
                        st.success(f"找到 {len(result_dict['results'])} 张相似图片")
                    else:
                        st.warning("未找到相似图片")
                except Exception as e:
                    st.error(f"搜索失败: {str(e)}")
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

    st.divider()

    # 会话管理
    st.header("💬 会话设置")
    new_session_id = st.text_input(
        "会话 ID",
        value=st.session_state.session_id,
        help="不同会话ID可以隔离对话历史"
    )
    if new_session_id != st.session_state.session_id:
        st.session_state.session_id = new_session_id
        st.session_state.messages = load_chat_history()
        st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ 清空对话", use_container_width=True):
            clear_chat()
            if "messages" in st.session_state:
                del st.session_state.messages
            st.success("会话历史已清空！")
    with col2:
        if st.button("🔄 刷新历史", use_container_width=True):
            st.session_state.messages = load_chat_history()
            st.rerun()

    st.divider()

    # 已上传文件列表
    if st.session_state.uploaded_files_info:
        st.header("📚 已索引文件")
        for idx, info in enumerate(st.session_state.uploaded_files_info):
            with st.expander(f"📄 {info['filename']}", expanded=False):
                st.write(f"**File ID**: `{info['file_id']}`")
                st.write(f"**知识块数**: {info['num_chunks']}")
                st.write(f"**处理时间**: {info['processed_at']}")
                if st.button(f"删除", key=f"del_{idx}"):
                    st.session_state.uploaded_files_info.pop(idx)
                    st.rerun()

    st.divider()

    # 系统信息
    st.header("ℹ️ 系统信息")
    st.caption(f"**向量模型**: {config.EMBEDDING_MODEL}")
    st.caption(f"**对话模型**: {config.MODEL_MAX}")
    st.caption(f"**视觉模型**: {config.MODEL_VL}")

    mode_text = {
        "auto": "🔀 混合路由",
        "workflow": "⚡ 工作流",
        "react": "🧠 ReAct"
    }
    current_mode = mode_text.get(st.session_state.agent_engine_type, "⚡ RAG")
    st.caption(f"**运行模式**: {current_mode if st.session_state.use_agent_mode else '⚡ RAG'}")
    st.caption(f"**知识库路径**: {config.DATA_ROOT}")

# ==================== 主界面 ====================
st.markdown("""
> **核心功能**:
> - 📄 **多格式支持**: PDF、Word、图片等文档智能解析
> - 🔍 **混合检索**: 稠密向量 + 稀疏 BM25，RRF 融合排序
> - 🖼️ **多模态理解**: VLM 视觉分析 + OCR 文字提取
> - 🤖 **Agent 智能**: 意图识别、自主决策、动态工具调用
> - 💬 **长期记忆**: 会话历史持久化，支持上下文对话
""")

# ==================== 聊天界面 ====================
st.subheader("💬 智能对话")

# 显示当前模式提示
if st.session_state.use_agent_mode:
    engine_labels = {
        "auto": "🔀 自动路由",
        "workflow": "⚡ 工作流",
        "react": "🧠 ReAct Agent"
    }
    current_engine = engine_labels.get(st.session_state.agent_engine_type, "未知")
    st.info(f"🤖 **Agent 模式已启用** - 当前引擎: {current_engine}")
else:
    st.info("⚡ **传统 RAG 模式** - 使用固定的混合检索流程")

# 显示聊天历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请输入您的问题..."):
    # 显示用户消息
    st.chat_message("user").markdown(prompt)
    save_message("user", prompt)

    # 生成 AI 回复
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        if st.session_state.use_agent_mode:
            status_text = st.empty()
            status_text.info("🎯 Agent 正在分析意图...")

            try:
                # 根据选择的引擎类型执行
                engine_type = st.session_state.agent_engine_type

                if engine_type == "auto":
                    # 使用混合路由（自动选择引擎）
                    full_response = ""
                    status_info = []

                    for chunk in st.session_state.hybrid_router.ask_stream(
                            prompt,
                            session_id=st.session_state.session_id
                    ):
                        if chunk.startswith("🔀 路由决策:") or chunk.startswith("🚀 启动"):
                            status_info.append(chunk.strip())
                            status_text.info("\n".join(status_info[-2:]))
                        else:
                            full_response += chunk
                            message_placeholder.markdown(full_response + "▌")

                    status_text.empty()

                    if full_response:
                        message_placeholder.markdown(full_response)
                        save_message("assistant", full_response)
                    else:
                        error_msg = "❌ Agent 未能生成有效回答"
                        message_placeholder.error(error_msg)
                        save_message("assistant", error_msg)

                elif engine_type == "workflow":
                    # 使用工作流模式
                    full_response = ""
                    status_info = []

                    for chunk in st.session_state.agent_app.ask_stream(
                            prompt,
                            session_id=st.session_state.session_id
                    ):
                        if chunk.startswith("🎯 意图识别:") or chunk.startswith("✏️ 查询改写:"):
                            status_info.append(chunk.strip())
                            status_text.info("\n".join(status_info[-2:]))
                        else:
                            full_response += chunk
                            message_placeholder.markdown(full_response + "▌")

                    status_text.empty()

                    if full_response:
                        message_placeholder.markdown(full_response)
                        save_message("assistant", full_response)
                    else:
                        error_msg = "❌ Agent 未能生成有效回答"
                        message_placeholder.error(error_msg)
                        save_message("assistant", error_msg)

                else:
                    # 使用 ReAct Agent 模式
                    from langgraph_agentic_rag.React_Graph.react_agent import ReActAgentApp

                    react_app = st.session_state.get("react_app")
                    if react_app is None:
                        with st.spinner("🧠 初始化 ReAct Agent..."):
                            react_app = ReActAgentApp()
                            st.session_state.react_app = react_app

                    full_response = ""
                    status_text.info("🧠 ReAct Agent 正在思考...")

                    for chunk in react_app.ask_stream(prompt, session_id=st.session_state.session_id):
                        if chunk.startswith("🤔") or chunk.startswith("📋"):
                            status_text.info(chunk.strip())
                        else:
                            full_response += chunk
                            message_placeholder.markdown(full_response + "▌")

                    status_text.empty()

                    if full_response:
                        message_placeholder.markdown(full_response)
                        save_message("assistant", full_response)
                    else:
                        error_msg = "❌ ReAct Agent 处理失败"
                        message_placeholder.error(error_msg)
                        save_message("assistant", error_msg)

            except Exception as e:
                status_text.empty()
                error_msg = f"❌ Agent 处理错误: {str(e)}"
                message_placeholder.error(error_msg)
                full_response = error_msg
                save_message("assistant", full_response)
        else:
            # 使用传统 RAG 模式
            with st.spinner("AI 正在思考..."):
                try:
                    for chunk in st.session_state.rag_service.ask_stream(
                            prompt,
                            session_id=st.session_state.session_id
                    ):
                        full_response += chunk
                        message_placeholder.markdown(full_response + "▌")

                    message_placeholder.markdown(full_response)
                    save_message("assistant", full_response)

                except Exception as e:
                    error_msg = f"❌ 发生错误: {str(e)}"
                    message_placeholder.error(error_msg)
                    full_response = error_msg
                    save_message("assistant", full_response)

    # 🔥 改进4：回答后展示相关图片（折叠显示，不干扰对话）
    with st.expander("📷 查看相关图片", expanded=False):
        try:
            relevant_images = st.session_state.rag_service.get_relevant_images_for_answer(prompt, top_k=3)
            if relevant_images:
                cols = st.columns(min(len(relevant_images), 3))
                for idx, img_info in enumerate(relevant_images):
                    with cols[idx % 3]:
                        display_image_with_score(img_info, cols[idx % 3], show_details=False)
            else:
                st.caption("未找到相关图片或问题不需要图片搜索")
        except Exception as e:
            st.caption(f"加载图片失败: {str(e)}")

# ==================== 显示搜索结果 ====================
if st.session_state.search_results:
    st.divider()
    st.subheader("🖼️ 图片搜索结果")

    # 🔥 新增：显示搜索统计信息
    if st.session_state.search_results:
        first_result = st.session_state.search_results[0]
        if 'final_score' in first_result:
            st.info(f"📊 使用优化检索引擎 | 最高评分: {first_result.get('final_score', 0):.3f}")

    cols = st.columns(min(3, len(st.session_state.search_results)))
    for idx, img_info in enumerate(st.session_state.search_results):
        with cols[idx % 3]:
            display_image_with_score(img_info, cols[idx % 3], show_details=True)

if st.session_state.image_search_results:
    st.divider()
    st.subheader("🖼️ 以图搜图结果")

    query_desc = st.session_state.image_search_results.get('query_description', '')
    st.info(f"**查询图片的描述**: {query_desc}")

    results = st.session_state.image_search_results.get('results', [])
    if results:
        cols = st.columns(min(3, len(results)))
        for idx, img_info in enumerate(results):
            with cols[idx % 3]:
                display_image_with_score(img_info, cols[idx % 3], show_details=True)

# ==================== 底部信息 ====================
st.divider()
st.caption(
    "💡 **使用提示**：上传包含图片和文字的文档后，我可以理解并回答相关问题。使用左侧的图片搜索功能可以快速查找特定图片！")
st.caption("🤖 多模态 RAG 系统 | 基于 LangGraph Agent + ChromaDB + 百炼大模型")
