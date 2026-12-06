"""MyTravelHelper — Streamlit Travel Assistant Application powered by local Hugging Face models."""

import gc
from typing import List

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analyzers import (
    analyze_review_sentiment,
    analyze_user_request,
    detect_review_topics,
)
from src.config import (
    ASPECT_THRESHOLD,
    DEFAULT_ASPECTS,
    DEFAULT_INTENTS,
    DEFAULT_TOPICS,
    INTENT_CONFIDENCE_THRESHOLD,
    MODEL_REGISTRY,
    SAMPLE_REQUESTS,
    SAMPLE_REVIEWS,
    SENTIMENT_NEUTRAL_THRESHOLD,
    TOPIC_THRESHOLD,
)
from src.models import _build_pipeline, search_hub_models
from src.preprocessing import detect_language

st.set_page_config(
    page_title="MyTravelHelper — AI Travel Assistant",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Đang tải & nạp mô hình từ Hugging Face Hub...")
def load_st_pipeline(model_key: str):
    """Cache Hugging Face pipelines across Streamlit reruns so models load only once."""
    spec = MODEL_REGISTRY[model_key]
    return _build_pipeline(spec, local_files_only=False)


def get_pipeline_with_memory_guard(model_key: str, low_memory_mode: bool):
    """Optionally clear previously cached models on tight-RAM hosts (e.g., Streamlit Community Cloud)."""
    if low_memory_mode:
        active_key = st.session_state.get("active_model_key")
        if active_key and active_key != model_key:
            load_st_pipeline.clear()
            gc.collect()
    st.session_state["active_model_key"] = model_key
    return load_st_pipeline(model_key)


def sentiment_badge(label: str) -> str:
    mapping = {
        "positive": "🟢 POSITIVE (Tích cực)",
        "negative": "🔴 NEGATIVE (Tiêu cực)",
        "neutral": "🟡 NEUTRAL (Trung lập)",
    }
    return mapping.get(label.lower(), label)


# --- Sidebar Configuration ---
with st.sidebar:
    st.title("✈️ MyTravelHelper")
    st.caption("Trợ lý phân tích du lịch chạy mô hình Hugging Face cục bộ (100% miễn phí)")

    lang_choice = st.selectbox(
        "Ngôn ngữ phân tích (Language)",
        options=["auto", "vi", "en"],
        format_func=lambda x: {
            "auto": "🌐 Tự động nhận diện (Auto)",
            "vi": "🇻🇳 Tiếng Việt (PhoBERT + ELECTRA + mDeBERTa)",
            "en": "🇬🇧 English (RoBERTa + BERT-NER + mDeBERTa)",
        }[x],
        key="sidebar_lang_select",
    )

    low_memory_mode = st.toggle(
        "Chế độ tiết kiệm RAM (Memory Saver)",
        value=False,
        help=(
            "Bật tùy chọn này khi triển khai trên Streamlit Community Cloud (~1-2.7 GB RAM) "
            "để giải phóng mô hình cũ trước khi nạp mô hình mới."
        ),
        key="sidebar_low_mem",
    )

    if st.button("🧹 Giải phóng bộ nhớ Cache mô hình", key="sidebar_clear_cache"):
        load_st_pipeline.clear()
        gc.collect()
        st.success("Đã dọn bộ nhớ RAM của các pipeline!")

    st.divider()
    st.subheader("📦 Mô hình sử dụng")
    for spec in MODEL_REGISTRY.values():
        with st.expander(f"{spec.model_id.split('/')[-1]} ({spec.disk_size})"):
            st.markdown(f"- **Repo:** `{spec.model_id}`")
            st.markdown(f"- **Task:** `{spec.task}`")
            st.markdown(f"- **Ngôn ngữ:** {spec.languages}")
            st.markdown(f"- **Tham số:** {spec.params}")
            st.caption(spec.description)


# --- Main Header ---
st.title("✈️ MyTravelHelper — Smart Travel Text Analyzer")
st.markdown(
    "Ứng dụng trợ lý du lịch phân tích đánh giá chuyến đi và hiểu yêu cầu người dùng "
    "sử dụng **Hugging Face `transformers`** chạy trực tiếp trên máy (CPU/GPU, không cần API trả phí)."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "💬 1. Cảm xúc & Khía cạnh Review",
        "🧭 2. Ý định & Thực thể Yêu cầu",
        "🏷️ 3. Chủ đề Đánh giá (Multi-label)",
        "🔎 4. Khám phá Mô hình Hub",
    ]
)

# ==============================================================================
# TAB 1: REVIEW SENTIMENT & ASPECT-BASED SENTIMENT ANALYSIS
# ==============================================================================
with tab1:
    st.subheader("Phân tích cảm xúc đánh giá chuyến đi (kèm phân tích theo khía cạnh)")
    st.caption(
        "Luồng xử lý: Tách câu & mệnh đề đối lập → Phân loại cảm xúc từng câu (PhoBERT / RoBERTa) "
        "→ Tổng hợp cảm xúc chung → Gắn cảm xúc theo khía cạnh (mDeBERTa Zero-Shot)."
    )

    col_sample, col_opt = st.columns([2, 1])
    with col_sample:
        sample_lang = "en" if lang_choice == "en" else "vi"
        chosen_review = st.selectbox(
            "Chọn câu đánh giá mẫu:",
            options=["(Tự nhập bên dưới)"] + SAMPLE_REVIEWS[sample_lang],
            key="t1_sample_select",
        )
    with col_opt:
        include_aspects = st.checkbox("Bật phân tích theo khía cạnh (ABSA)", value=True, key="t1_absa_chk")
        neutral_thr = st.slider("Ngưỡng Neutral", 0.30, 0.75, SENTIMENT_NEUTRAL_THRESHOLD, 0.05, key="t1_neu_slider")

    default_text = (
        SAMPLE_REVIEWS["vi"][0]
        if chosen_review == "(Tự nhập bên dưới)"
        else chosen_review
    )
    review_input = st.text_area(
        "Nhập nội dung đánh giá chuyến đi / khách sạn / nhà hàng:",
        value=default_text,
        height=110,
        key="t1_review_textarea",
    )

    eff_lang_t1 = detect_language(review_input) if lang_choice == "auto" else lang_choice
    custom_aspects_str = st.text_input(
        "Danh sách khía cạnh cần đánh giá (phân cách bằng dấu phẩy):",
        value=", ".join(DEFAULT_ASPECTS[eff_lang_t1]),
        disabled=not include_aspects,
        key=f"t1_aspects_input_{eff_lang_t1}",
    )
    aspect_thr = st.slider(
        "Ngưỡng nhận diện khía cạnh",
        0.30,
        0.85,
        ASPECT_THRESHOLD,
        0.05,
        disabled=not include_aspects,
        key="t1_aspect_slider",
    )

    if st.button("🚀 Phân tích cảm xúc & khía cạnh", type="primary", key="t1_btn_run"):
        if not review_input.strip():
            st.warning("Vui lòng nhập nội dung đánh giá.")
        else:
            aspects_list: List[str] = [a.strip() for a in custom_aspects_str.split(",") if a.strip()]
            res = analyze_review_sentiment(
                review_text=review_input,
                language=eff_lang_t1,
                include_aspects=include_aspects,
                aspects=aspects_list,
                neutral_threshold=neutral_thr,
                aspect_threshold=aspect_thr,
                pipeline_loader=lambda k: get_pipeline_with_memory_guard(k, low_memory_mode),
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Cảm xúc tổng thể", sentiment_badge(res["sentiment"]))
            m2.metric("Độ tin cậy trung bình", f"{res['score'] * 100:.1f}%")
            m3.metric("Ngôn ngữ / Mô hình", f"{res['language'].upper()} • {res['model_used'].split('/')[-1]}")

            prob_df = pd.DataFrame(
                [
                    {"Cảm xúc": "Positive (Tích cực)", "Xác suất": res["average_probabilities"]["positive"]},
                    {"Cảm xúc": "Neutral (Trung lập)", "Xác suất": res["average_probabilities"]["neutral"]},
                    {"Cảm xúc": "Negative (Tiêu cực)", "Xác suất": res["average_probabilities"]["negative"]},
                ]
            )
            fig = px.bar(
                prob_df,
                x="Cảm xúc",
                y="Xác suất",
                color="Cảm xúc",
                color_discrete_map={
                    "Positive (Tích cực)": "#16a34a",
                    "Neutral (Trung lập)": "#eab308",
                    "Negative (Tiêu cực)": "#dc2626",
                },
                range_y=[0, 1],
                title="Phân bố xác suất cảm xúc trung bình",
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

            if include_aspects:
                st.markdown("#### 🎯 Kết quả phân tích cảm xúc theo khía cạnh (Aspect-Based Sentiment)")
                if res["aspects"]:
                    asp_rows = [
                        {
                            "Khía cạnh (Aspect)": item["aspect"],
                            "Cảm xúc": sentiment_badge(item["sentiment"]),
                            "Độ tin cậy": f"{item['confidence'] * 100:.1f}%",
                            "Số câu đề cập": item["mentions_count"],
                            "Trích dẫn minh chứng": " | ".join(item["evidence"]),
                        }
                        for item in res["aspects"]
                    ]
                    st.dataframe(pd.DataFrame(asp_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("Chưa phát hiện khía cạnh nào vượt ngưỡng tin cậy đã chọn.")

            st.markdown("#### 📝 Chi tiết từng câu / mệnh đề")
            sent_rows = [
                {
                    "Câu / Mệnh đề": s["text"],
                    "Cảm xúc": sentiment_badge(s["sentiment"]),
                    "Điểm tin cậy": f"{s['score'] * 100:.1f}%",
                    "Khía cạnh phát hiện": ", ".join(
                        f"{a['aspect']} ({a['aspect_score']:.2f})" for a in s["aspects"]
                    )
                    or "—",
                }
                for s in res["sentences"]
            ]
            st.dataframe(pd.DataFrame(sent_rows), use_container_width=True, hide_index=True)

            with st.expander("Xem dữ liệu JSON đầu ra"):
                st.json(res)


# ==============================================================================
# TAB 2: INTENT CLASSIFICATION & ENTITY EXTRACTION (USER REQUESTS)
# ==============================================================================
with tab2:
    st.subheader("Phân loại ý định & Trích xuất thực thể từ yêu cầu người dùng")
    st.caption(
        "Luồng xử lý: Chuẩn hóa giữ nguyên chữ hoa/dấu → Phân loại ý định (mDeBERTa Zero-Shot) "
        "→ Trích xuất địa điểm/tổ chức/người (NER + Gazetteer) + thời gian/thời lượng/ngân sách (Regex) → Gợi ý trợ lý."
    )

    sample_req_lang = "en" if lang_choice == "en" else "vi"
    chosen_req = st.selectbox(
        "Chọn câu yêu cầu mẫu:",
        options=["(Tự nhập bên dưới)"] + SAMPLE_REQUESTS[sample_req_lang],
        key="t2_sample_select",
    )
    default_req = (
        SAMPLE_REQUESTS["vi"][0]
        if chosen_req == "(Tự nhập bên dưới)"
        else chosen_req
    )
    user_req_input = st.text_input(
        "Nhập yêu cầu du lịch của người dùng:",
        value=default_req,
        key="t2_user_req_input",
    )

    eff_lang_t2 = detect_language(user_req_input) if lang_choice == "auto" else lang_choice
    intents_str = st.text_input(
        "Danh sách ý định ứng viên (candidate_labels):",
        value=", ".join(DEFAULT_INTENTS[eff_lang_t2]),
        key=f"t2_intents_input_{eff_lang_t2}",
    )
    intent_thr = st.slider(
        "Ngưỡng tin cậy ý định",
        0.25,
        0.80,
        INTENT_CONFIDENCE_THRESHOLD,
        0.05,
        key="t2_intent_slider",
    )

    if st.button("🧭 Phân tích yêu cầu người dùng", type="primary", key="t2_btn_run"):
        if not user_req_input.strip():
            st.warning("Vui lòng nhập yêu cầu của người dùng.")
        else:
            intent_list = [i.strip() for i in intents_str.split(",") if i.strip()]
            req_res = analyze_user_request(
                user_query=user_req_input,
                language=eff_lang_t2,
                candidate_intents=intent_list,
                intent_threshold=intent_thr,
                pipeline_loader=lambda k: get_pipeline_with_memory_guard(k, low_memory_mode),
            )

            if req_res["needs_clarification"] or req_res["missing_slots"]:
                st.warning(req_res["assistant_reply"])
            else:
                st.success(req_res["assistant_reply"])

            c1, c2, c3 = st.columns(3)
            c1.metric("Ý định dự đoán (Intent)", req_res["intent"])
            c2.metric("Độ tin cậy Intent", f"{req_res['intent_score'] * 100:.1f}%")
            c3.metric(
                "Địa điểm (LOC)",
                ", ".join(x["text"] for x in req_res["entities"]["locations"]) or "Chưa xác định",
            )

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("#### 📊 Xác suất các ý định")
                intent_df = pd.DataFrame(req_res["all_intents"])
                fig_int = px.bar(
                    intent_df,
                    x="score",
                    y="intent",
                    orientation="h",
                    range_x=[0, 1],
                    color="score",
                    color_continuous_scale="Blues",
                    height=280,
                )
                fig_int.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_int, use_container_width=True)

            with col_right:
                st.markdown("#### 🧩 Thực thể trích xuất được (Entities)")
                ents = req_res["entities"]
                ent_table = [
                    {"Loại thực thể": "📍 Địa điểm (LOC)", "Giá trị": ", ".join(x["text"] for x in ents["locations"]) or "—"},
                    {"Loại thực thể": "🏢 Tổ chức / Cơ sở (ORG)", "Giá trị": ", ".join(x["text"] for x in ents["organizations"]) or "—"},
                    {"Loại thực thể": "👤 Tên người (PER)", "Giá trị": ", ".join(x["text"] for x in ents["persons"]) or "—"},
                    {"Loại thực thể": "🗓️ Thời gian (Regex)", "Giá trị": ", ".join(ents["times"]) or "—"},
                    {"Loại thực thể": "⏳ Thời lượng (Regex)", "Giá trị": ", ".join(ents["durations"]) or "—"},
                    {"Loại thực thể": "💰 Ngân sách (Regex)", "Giá trị": ", ".join(ents["budgets"]) or "—"},
                ]
                st.dataframe(pd.DataFrame(ent_table), use_container_width=True, hide_index=True)

            with st.expander("Xem cấu trúc JSON Slot-Filling"):
                st.json(req_res)


# ==============================================================================
# TAB 3: MULTI-LABEL TOPIC DETECTION IN TRAVEL REVIEWS
# ==============================================================================
with tab3:
    st.subheader("Xác định các chủ đề được nhắc đến trong đánh giá (Multi-Label Zero-Shot)")
    st.caption(
        "Luồng xử lý: Tách câu đánh giá → Chạy Zero-Shot Classification chế độ multi_label=True "
        "trên từng câu → Lọc các chủ đề đạt ngưỡng tin cậy."
    )

    chosen_topic_rev = st.selectbox(
        "Chọn review mẫu:",
        options=["(Tự nhập bên dưới)"] + SAMPLE_REVIEWS["vi"] + SAMPLE_REVIEWS["en"],
        key="t3_sample_select",
    )
    default_topic_rev = (
        SAMPLE_REVIEWS["vi"][1]
        if chosen_topic_rev == "(Tự nhập bên dưới)"
        else chosen_topic_rev
    )
    topic_review_input = st.text_area(
        "Nhập nội dung đánh giá cần nhận diện chủ đề:",
        value=default_topic_rev,
        height=110,
        key="t3_review_textarea",
    )

    eff_lang_t3 = detect_language(topic_review_input) if lang_choice == "auto" else lang_choice
    topics_str = st.text_input(
        "Danh sách chủ đề cần kiểm tra (phân cách bằng dấu phẩy):",
        value=", ".join(DEFAULT_TOPICS[eff_lang_t3]),
        key=f"t3_topics_input_{eff_lang_t3}",
    )
    topic_thr = st.slider(
        "Ngưỡng xác nhận chủ đề (đề xuất 0.60)",
        0.30,
        0.90,
        TOPIC_THRESHOLD,
        0.05,
        key="t3_topic_slider",
    )

    if st.button("🏷️ Nhận diện chủ đề", type="primary", key="t3_btn_run"):
        if not topic_review_input.strip():
            st.warning("Vui lòng nhập nội dung đánh giá.")
        else:
            topic_list = [t.strip() for t in topics_str.split(",") if t.strip()]
            topic_res = detect_review_topics(
                review_text=topic_review_input,
                language=eff_lang_t3,
                candidate_topics=topic_list,
                topic_threshold=topic_thr,
                pipeline_loader=lambda k: get_pipeline_with_memory_guard(k, low_memory_mode),
            )

            if topic_res["detected_topics"]:
                st.success(
                    "✅ **Các chủ đề được nhắc đến:** "
                    + ", ".join(f"`{t}`" for t in topic_res["detected_topics"])
                )
            else:
                st.info("Không có chủ đề nào vượt ngưỡng tin cậy đã đặt.")

            score_df = pd.DataFrame(topic_res["all_topic_scores"])
            score_df["Trạng thái"] = score_df["detected"].map(
                {True: "Đạt ngưỡng (Có nhắc đến)", False: "Dưới ngưỡng"}
            )
            fig_top = px.bar(
                score_df,
                x="topic",
                y="max_score",
                color="Trạng thái",
                color_discrete_map={
                    "Đạt ngưỡng (Có nhắc đến)": "#2563eb",
                    "Dưới ngưỡng": "#94a3b8",
                },
                range_y=[0, 1],
                title="Điểm tin cậy cao nhất của từng chủ đề trên toàn bộ đánh giá",
                height=320,
            )
            fig_top.add_hline(y=topic_thr, line_dash="dash", line_color="red", annotation_text="Ngưỡng")
            st.plotly_chart(fig_top, use_container_width=True)

            if topic_res["detected_details"]:
                st.markdown("#### 📌 Câu minh chứng cho từng chủ đề")
                det_rows = [
                    {
                        "Chủ đề": d["topic"],
                        "Điểm cao nhất": f"{d['max_score'] * 100:.1f}%",
                        "Câu đề cập": " | ".join(d["evidence"]),
                    }
                    for d in topic_res["detected_details"]
                ]
                st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

            with st.expander("Xem dữ liệu JSON đầu ra"):
                st.json(topic_res)


# ==============================================================================
# TAB 4: HUGGING FACE HUB MODEL EXPLORER (HfApi.list_models)
# ==============================================================================
with tab4:
    st.subheader("Tìm kiếm mô hình trên Hugging Face Hub bằng `HfApi.list_models()`")
    st.caption("Minh họa trực tiếp tính năng tìm kiếm mô hình qua thư viện `huggingface_hub` (không cần token với repo công khai).")

    c_search, c_task, c_sort, c_limit = st.columns([2, 2, 1.5, 1])
    with c_search:
        hub_query = st.text_input("Từ khóa tìm kiếm (search):", value="vietnamese", key="t4_search_input")
    with c_task:
        hub_task = st.selectbox(
            "Task (pipeline_tag):",
            options=["text-classification", "zero-shot-classification", "token-classification"],
            key="t4_task_select",
        )
    with c_sort:
        hub_sort = st.selectbox("Sắp xếp theo:", options=["downloads", "likes", "trending_score"], key="t4_sort_select")
    with c_limit:
        hub_limit = st.number_input("Số lượng (limit):", min_value=1, max_value=20, value=5, key="t4_limit_input")

    if st.button("🔎 Tìm mô hình trên Hub", key="t4_btn_run"):
        with st.spinner("Đang truy vấn Hugging Face Hub API..."):
            found_models = search_hub_models(
                search=hub_query.strip() or None,
                pipeline_tag=hub_task,
                sort=hub_sort,
                limit=int(hub_limit),
            )
        if found_models:
            df_hub = pd.DataFrame(found_models)
            df_hub["tags"] = df_hub["tags"].apply(lambda x: ", ".join(x))
            st.dataframe(df_hub, use_container_width=True, hide_index=True)
        else:
            st.info("Không tìm thấy mô hình phù hợp với bộ lọc hiện tại.")
