"""Core NLP pipelines for MyTravelHelper (aligned with Report Section 6 & Advanced Tasks)."""

from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote_plus

from .config import (
    ASPECT_THRESHOLD,
    DEFAULT_ASPECTS,
    DEFAULT_INTENTS,
    DEFAULT_TOPICS,
    HYPOTHESIS_TEMPLATES,
    INTENT_CONFIDENCE_THRESHOLD,
    LOCAL_FOOD_GUIDE,
    MODEL_REGISTRY,
    SENTIMENT_NEUTRAL_THRESHOLD,
    TOPIC_THRESHOLD,
)
from .models import get_cached_pipeline
from .preprocessing import (
    detect_language,
    extract_fallback_locations,
    extract_rule_based_entities,
    normalize_whitespace,
    segment_vietnamese_words,
    split_sentences,
)

# Normalize diverse model label formats into canonical ('positive', 'negative', 'neutral')
LABEL_NORMALIZATION_MAP = {
    "pos": "positive",
    "positive": "positive",
    "label_2": "positive",
    "neg": "negative",
    "negative": "negative",
    "label_0": "negative",
    "neu": "neutral",
    "neutral": "neutral",
    "label_1": "neutral",
}


def _normalize_sentiment_label(raw_label: str) -> str:
    return LABEL_NORMALIZATION_MAP.get(raw_label.strip().lower(), "neutral")


def analyze_review_sentiment(
    review_text: str,
    language: Optional[str] = None,
    include_aspects: bool = True,
    aspects: Optional[List[str]] = None,
    neutral_threshold: float = SENTIMENT_NEUTRAL_THRESHOLD,
    aspect_threshold: float = ASPECT_THRESHOLD,
    pipeline_loader: Callable[[str], Any] = get_cached_pipeline,
) -> Dict[str, Any]:
    """Pipeline 6.1 + Extended Feature: Overall & Aspect-Based Sentiment Analysis of Travel Reviews.

    Steps:
      A1. Preprocess & split review into sentences / contrastive clauses; apply Vietnamese word segmentation.
      A2. Run Text Classification (PhoBERT for VI, RoBERTa for EN) per segment.
      A3. Aggregate probabilities across segments; fallback to 'neutral' if max confidence < neutral_threshold.
      A4. (Optional) Run Zero-Shot multi-label classification per segment to map sentiment onto aspects
          (e.g., food, rooms, price, service, transportation).
    """
    cleaned = normalize_whitespace(review_text)
    if not cleaned:
        return {"error": "Empty review text."}

    lang = language if language in ("vi", "en") else detect_language(cleaned)
    sentiment_key = "sentiment_vi" if lang == "vi" else "sentiment_en"
    spec = MODEL_REGISTRY[sentiment_key]
    clf = pipeline_loader(sentiment_key)
    zs = pipeline_loader("zero_shot") if include_aspects else None

    target_aspects = aspects or DEFAULT_ASPECTS[lang]
    aspect_template = HYPOTHESIS_TEMPLATES[lang]["aspect"]

    segments = split_sentences(cleaned, split_contrast_clauses=True)
    sentence_results: List[Dict[str, Any]] = []
    prob_sums = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    # Track aspect-level sentiment scores
    aspect_buckets: Dict[str, List[Dict[str, Any]]] = {asp: [] for asp in target_aspects}

    for seg in segments:
        model_input = segment_vietnamese_words(seg) if spec.requires_word_segmentation else seg
        raw_preds = clf(model_input, top_k=None, truncation=True, max_length=256)
        if raw_preds and isinstance(raw_preds[0], list):
            raw_preds = raw_preds[0]

        seg_probs = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
        for item in raw_preds:
            norm_lbl = _normalize_sentiment_label(item["label"])
            seg_probs[norm_lbl] += float(item["score"])

        best_label = max(seg_probs, key=seg_probs.get)
        best_score = seg_probs[best_label]
        if best_score < neutral_threshold:
            best_label = "neutral"

        for k in prob_sums:
            prob_sums[k] += seg_probs[k]

        seg_aspects: List[Dict[str, Any]] = []
        if include_aspects and zs is not None and target_aspects:
            zs_out = zs(
                seg,
                candidate_labels=target_aspects,
                hypothesis_template=aspect_template,
                multi_label=True,
            )
            for lbl, sc in zip(zs_out["labels"], zs_out["scores"]):
                if float(sc) >= aspect_threshold:
                    seg_aspects.append({"aspect": lbl, "aspect_score": round(float(sc), 4)})
                    aspect_buckets[lbl].append(
                        {
                            "segment": seg,
                            "sentiment": best_label,
                            "sentiment_score": round(best_score, 4),
                            "aspect_score": round(float(sc), 4),
                        }
                    )

        sentence_results.append(
            {
                "text": seg,
                "segmented_text": model_input if spec.requires_word_segmentation else None,
                "sentiment": best_label,
                "score": round(best_score, 4),
                "probabilities": {k: round(v, 4) for k, v in seg_probs.items()},
                "aspects": seg_aspects,
            }
        )

    n = max(len(segments), 1)
    avg_probs = {k: round(v / n, 4) for k, v in prob_sums.items()}
    overall_label = max(avg_probs, key=avg_probs.get)
    overall_score = avg_probs[overall_label]
    if overall_score < neutral_threshold:
        overall_label = "neutral"

    # Summarize Aspect-Based Sentiment Analysis (ABSA)
    aspect_summary: List[Dict[str, Any]] = []
    for asp, mentions in aspect_buckets.items():
        if not mentions:
            continue
        sent_scores: Dict[str, List[float]] = {"positive": [], "negative": [], "neutral": []}
        for m in mentions:
            sent_scores[m["sentiment"]].append(m["sentiment_score"])
        dominant_sent = max(
            sent_scores.keys(),
            key=lambda s: (len(sent_scores[s]), sum(sent_scores[s])),
        )
        avg_sent_conf = sum(sent_scores[dominant_sent]) / len(sent_scores[dominant_sent])
        aspect_summary.append(
            {
                "aspect": asp,
                "sentiment": dominant_sent,
                "confidence": round(avg_sent_conf, 4),
                "mentions_count": len(mentions),
                "evidence": [m["segment"] for m in mentions],
            }
        )

    return {
        "language": lang,
        "model_used": spec.model_id,
        "sentiment": overall_label,
        "score": round(overall_score, 4),
        "average_probabilities": avg_probs,
        "aspects": aspect_summary,
        "sentences": sentence_results,
    }


def _generate_assistant_guidance(
    lang: str,
    intent: str,
    locations: List[Dict[str, Any]],
    rule_entities: Dict[str, List[str]],
    needs_clarification: bool,
    missing_slots: List[str],
) -> str:
    """Build an actionable, domain-aware travel assistant response from extracted intent & slots."""
    if needs_clarification:
        return (
            "Mình chưa chắc chắn về yêu cầu của bạn. Bạn đang muốn **tìm khách sạn**, **đặt tour**, **hỏi đường**, hay **gợi ý ăn uống**?"
            if lang == "vi"
            else "I'm not fully sure what you need. Would you like to **find a hotel**, **book a tour**, **ask for directions**, or get **food recommendations**?"
        )

    if "location" in missing_slots:
        return (
            f"Mình hiểu bạn đang muốn **{intent}**, nhưng bạn chưa nêu rõ địa điểm. Bạn dự định đi đâu ạ?"
            if lang == "vi"
            else f"I see you want to **{intent}**, but no destination was mentioned. Which city or place are you heading to?"
        )

    loc_names = [x["text"] for x in locations]
    loc_str = ", ".join(loc_names)
    time_str = f" vào **{', '.join(rule_entities['times'])}**" if rule_entities["times"] else ""
    dur_str = f" ({', '.join(rule_entities['durations'])})" if rule_entities["durations"] else ""
    budget_str = f" với ngân sách **{', '.join(rule_entities['budgets'])}**" if rule_entities["budgets"] else ""

    norm_intent = intent.lower()

    if norm_intent in {"hỏi đường", "ask directions"}:
        if len(loc_names) >= 2:
            origin, dest = loc_names[0], loc_names[1]
            maps_url = f"https://www.google.com/maps/dir/{quote_plus(origin)}/{quote_plus(dest)}"
            if lang == "vi":
                return (
                    f"🧭 **Hướng dẫn di chuyển từ {origin} đến {dest}:**\n"
                    f"- Đã xác định điểm xuất phát: **{origin}** → Điểm đến: **{dest}**.\n"
                    f"- Bạn có thể di chuyển bằng taxi/xe công nghệ hoặc đi bộ tùy khoảng cách; mở lộ trình chi tiết trên bản đồ tại đây: "
                    f"[Xem chỉ đường {origin} → {dest} trên Google Maps]({maps_url})"
                )
            return (
                f"🧭 **Directions from {origin} to {dest}:**\n"
                f"- Origin: **{origin}** → Destination: **{dest}**.\n"
                f"- Open turn-by-turn navigation on Google Maps: [{origin} → {dest}]({maps_url})"
            )
        dest = loc_names[0]
        maps_url = f"https://www.google.com/maps/search/{quote_plus(dest)}"
        return (
            f"🧭 Bạn có thể xem vị trí và chỉ đường tới **{dest}** tại đây: [Mở {dest} trên Google Maps]({maps_url})"
            if lang == "vi"
            else f"🧭 View directions and map location for **{dest}**: [Open in Google Maps]({maps_url})"
        )

    if norm_intent in {"tìm khách sạn", "find hotel"}:
        search_q = quote_plus(f"khách sạn {loc_names[0]}" if lang == "vi" else f"hotels in {loc_names[0]}")
        hotel_url = f"https://www.google.com/maps/search/{search_q}"
        if lang == "vi":
            return (
                f"🏨 **Trợ lý đặt phòng:** Đã ghi nhận yêu cầu tìm khách sạn tại **{loc_str}**{time_str}{budget_str}.\n"
                f"- Gợi ý: Ưu tiên khu vực trung tâm hoặc gần điểm tham quan chính; xem nhanh danh sách khách sạn khu vực này: "
                f"[Tra cứu khách sạn tại {loc_names[0]}]({hotel_url})"
            )
        return (
            f"🏨 **Hotel Assistant:** Ready to search hotels in **{loc_str}**{time_str}{budget_str}.\n"
            f"- Explore nearby accommodations: [Search hotels in {loc_names[0]}]({hotel_url})"
        )

    if norm_intent in {"đặt tour", "book tour"}:
        if lang == "vi":
            return (
                f"🗺️ **Trợ lý lịch trình:** Đã ghi nhận yêu cầu đặt tour đi **{loc_str}**{dur_str}{time_str}{budget_str}.\n"
                f"- Hệ thống đã đóng gói đầy đủ thông tin (Điểm đến, Thời lượng, Thời gian, Ngân sách) để gợi ý gói tour phù hợp nhất."
            )
        return (
            f"🗺️ **Tour Planner:** Captured request for a tour to **{loc_str}**{dur_str}{time_str}{budget_str}."
        )

    if norm_intent in {"gợi ý ăn uống", "food recommendation"}:
        city_key = loc_names[0].lower()
        specialty = LOCAL_FOOD_GUIDE.get(city_key)
        if lang == "vi":
            extra = f"\n- Đặc sản nổi bật tại **{loc_names[0]}**: {specialty}" if specialty else ""
            return f"🍜 **Trợ lý ẩm thực:** Đã ghi nhận yêu cầu tìm món ngon tại **{loc_str}**{time_str}.{extra}"
        extra = f"\n- Must-try dishes in **{loc_names[0]}**: {specialty}" if specialty else ""
        return f"🍜 **Food Guide:** Looking up top-rated local food in **{loc_str}**{time_str}.{extra}"

    return (
        f"✅ Đã hiểu yêu cầu: **{intent}** tại **{loc_str}**{time_str}."
        if lang == "vi"
        else f"✅ Understood request: **{intent}** in **{loc_str}**{time_str}."
    )


def analyze_user_request(
    user_query: str,
    language: Optional[str] = None,
    candidate_intents: Optional[List[str]] = None,
    intent_threshold: float = INTENT_CONFIDENCE_THRESHOLD,
    pipeline_loader: Callable[[str], Any] = get_cached_pipeline,
) -> Dict[str, Any]:
    """Pipeline 6.2: Classify Intent and Extract Entities from User Travel Requests.

    Steps:
      B1. Normalize whitespace while keeping capitalization & diacritics intact.
      B2. Classify intent via Zero-Shot Classification (mDeBERTa-v3-base-mnli-xnli).
      B3. Extract named entities (LOC, ORG, PER, MISC) via Token Classification (NER) + Destination Fallback.
      B4. Extract time, duration, and budget entities via regex rules.
      B5. Merge slots, validate required destination, and generate actionable assistant guidance.
    """
    cleaned = normalize_whitespace(user_query)
    if not cleaned:
        return {"error": "Empty user request."}

    lang = language if language in ("vi", "en") else detect_language(cleaned)
    ner_key = "ner_vi" if lang == "vi" else "ner_en"

    zs = pipeline_loader("zero_shot")
    ner = pipeline_loader(ner_key)

    intents = candidate_intents or DEFAULT_INTENTS[lang]
    intent_template = HYPOTHESIS_TEMPLATES[lang]["intent"]

    # Step B2: Intent Classification
    zs_out = zs(
        cleaned,
        candidate_labels=intents,
        hypothesis_template=intent_template,
        multi_label=False,
    )
    ranked_intents = [
        {"intent": lbl, "score": round(float(sc), 4)}
        for lbl, sc in zip(zs_out["labels"], zs_out["scores"])
    ]
    top_intent = ranked_intents[0]["intent"]
    top_score = ranked_intents[0]["score"]
    other_labels = {"khác", "other"}
    needs_clarification = top_score < intent_threshold or top_intent.lower() in other_labels

    # Step B3: NER Entity Extraction + Travel Destination Gazetteer Fallback
    raw_entities = ner(cleaned)
    locations: List[Dict[str, Any]] = []
    organizations: List[Dict[str, Any]] = []
    persons: List[Dict[str, Any]] = []
    misc_entities: List[Dict[str, Any]] = []

    for ent in raw_entities:
        group = ent.get("entity_group", "").upper()
        word = normalize_whitespace(ent.get("word", "").replace("##", ""))
        score = round(float(ent.get("score", 0.0)), 4)
        if not word or score < 0.35:
            continue
        entry = {"text": word, "score": score}
        if group == "LOC" and word.lower() not in [x["text"].lower() for x in locations]:
            locations.append(entry)
        elif group == "ORG" and word.lower() not in [x["text"].lower() for x in organizations]:
            organizations.append(entry)
        elif group == "PER" and word.lower() not in [x["text"].lower() for x in persons]:
            persons.append(entry)
        elif group == "MISC" and word.lower() not in [x["text"].lower() for x in misc_entities]:
            misc_entities.append(entry)

    # Merge any missed destinations/landmarks in exact text order
    fallback_places = extract_fallback_locations(cleaned)
    existing_loc_lower = {x["text"].lower() for x in locations}
    for place in fallback_places:
        if place.lower() not in existing_loc_lower:
            locations.append({"text": place, "score": 0.90})
            existing_loc_lower.add(place.lower())

    # Sort extracted locations by order of appearance in the user query (crucial for origin -> destination)
    lowered_cleaned = cleaned.lower()
    locations.sort(
        key=lambda item: lowered_cleaned.find(item["text"].lower())
        if lowered_cleaned.find(item["text"].lower()) != -1
        else 9999
    )

    # Step B4: Rule-based Time / Duration / Budget Extraction
    rule_entities = extract_rule_based_entities(cleaned)

    # Step B5: Merge & Slot Validation
    missing_slots: List[str] = []
    location_intents = {
        "tìm khách sạn",
        "đặt tour",
        "hỏi đường",
        "gợi ý ăn uống",
        "find hotel",
        "book tour",
        "ask directions",
        "food recommendation",
    }
    if top_intent.lower() in location_intents and not locations:
        missing_slots.append("location")

    reply = _generate_assistant_guidance(
        lang=lang,
        intent=top_intent,
        locations=locations,
        rule_entities=rule_entities,
        needs_clarification=needs_clarification,
        missing_slots=missing_slots,
    )

    return {
        "language": lang,
        "models_used": {
            "intent": MODEL_REGISTRY["zero_shot"].model_id,
            "ner": MODEL_REGISTRY[ner_key].model_id,
        },
        "intent": top_intent,
        "intent_score": top_score,
        "needs_clarification": needs_clarification,
        "all_intents": ranked_intents,
        "entities": {
            "locations": locations,
            "organizations": organizations,
            "persons": persons,
            "misc": misc_entities,
            "times": rule_entities["times"],
            "durations": rule_entities["durations"],
            "budgets": rule_entities["budgets"],
        },
        "missing_slots": missing_slots,
        "assistant_reply": reply,
    }


def detect_review_topics(
    review_text: str,
    language: Optional[str] = None,
    candidate_topics: Optional[List[str]] = None,
    topic_threshold: float = TOPIC_THRESHOLD,
    pipeline_loader: Callable[[str], Any] = get_cached_pipeline,
) -> Dict[str, Any]:
    """Pipeline 6.3: Detect Multi-Label Topics Mentioned in Travel Reviews.

    Steps:
      C1. Split review into sentences (ignoring ultra-short fragments).
      C2. Run multi-label Zero-Shot Classification per sentence (mDeBERTa-v3-base-mnli-xnli).
      C3. Retain topics whose maximum sentence confidence >= topic_threshold (default 0.60).
    """
    cleaned = normalize_whitespace(review_text)
    if not cleaned:
        return {"error": "Empty review text."}

    lang = language if language in ("vi", "en") else detect_language(cleaned)
    topics = candidate_topics or DEFAULT_TOPICS[lang]
    topic_template = HYPOTHESIS_TEMPLATES[lang]["topic"]

    zs = pipeline_loader("zero_shot")
    sentences = split_sentences(cleaned, split_contrast_clauses=True, min_length=4)

    max_scores: Dict[str, float] = {t: 0.0 for t in topics}
    evidence_map: Dict[str, List[str]] = {t: [] for t in topics}
    sentence_breakdown: List[Dict[str, Any]] = []

    for sent in sentences:
        zs_out = zs(
            sent,
            candidate_labels=topics,
            hypothesis_template=topic_template,
            multi_label=True,
        )
        sent_scores: Dict[str, float] = {}
        for lbl, sc in zip(zs_out["labels"], zs_out["scores"]):
            val = float(sc)
            sent_scores[lbl] = round(val, 4)
            if val > max_scores[lbl]:
                max_scores[lbl] = val
            if val >= topic_threshold:
                evidence_map[lbl].append(sent)

        sentence_breakdown.append(
            {
                "sentence": sent,
                "topic_scores": sent_scores,
            }
        )

    detected_topics = [
        {
            "topic": t,
            "max_score": round(max_scores[t], 4),
            "evidence": evidence_map[t],
        }
        for t in topics
        if max_scores[t] >= topic_threshold
    ]
    detected_topics.sort(key=lambda x: x["max_score"], reverse=True)

    all_topic_scores = [
        {
            "topic": t,
            "max_score": round(max_scores[t], 4),
            "detected": max_scores[t] >= topic_threshold,
        }
        for t in topics
    ]
    all_topic_scores.sort(key=lambda x: x["max_score"], reverse=True)

    return {
        "language": lang,
        "model_used": MODEL_REGISTRY["zero_shot"].model_id,
        "threshold": topic_threshold,
        "detected_topics": [item["topic"] for item in detected_topics],
        "detected_details": detected_topics,
        "all_topic_scores": all_topic_scores,
        "sentences": sentence_breakdown,
    }
