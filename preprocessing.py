"""Text preprocessing, language detection, Vietnamese word segmentation, and entity extractors."""

import re
from typing import Dict, List

from .config import KNOWN_DESTINATIONS

try:
    from underthesea import sent_tokenize as uts_sent_tokenize
    from underthesea import word_tokenize as uts_word_tokenize

    HAS_UNDERTHESEA = True
except ImportError:
    HAS_UNDERTHESEA = False


VIETNAMESE_DIACRITICS_PATTERN = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẪÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)

# Contrastive conjunctions where sentiment often flips inside a single sentence
CONTRAST_SPLIT_PATTERN = re.compile(
    r"(?:,\s*|\s+)(?=(?:nhưng|tuy nhiên|song|cơ mà|bù lại|however|though|although|but)\b)",
    flags=re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Detect whether input text is primarily Vietnamese ('vi') or English ('en')."""
    if not text or not text.strip():
        return "vi"
    if VIETNAMESE_DIACRITICS_PATTERN.search(text):
        return "vi"
    vi_keywords = {"khach san", "du lich", "da nang", "ha noi", "phu quoc", "dat tour", "hoi duong"}
    lowered = text.lower()
    if any(kw in lowered for kw in vi_keywords):
        return "vi"
    return "en"


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while preserving casing and Vietnamese diacritics."""
    return re.sub(r"\s+", " ", text or "").strip()


def split_sentences(text: str, split_contrast_clauses: bool = True, min_length: int = 4) -> List[str]:
    """Split a review into meaningful sentences or contrastive clauses.

    Splitting on contrastive markers ('nhưng', 'tuy nhiên', 'but', 'though') allows
    aspect-based sentiment analysis to separate positive and negative aspects within one sentence.
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    if HAS_UNDERTHESEA:
        try:
            raw_sentences = uts_sent_tokenize(cleaned)
        except Exception:
            raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    else:
        raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)

    segments: List[str] = []
    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        if split_contrast_clauses:
            parts = CONTRAST_SPLIT_PATTERN.split(sent)
            for p in parts:
                p_clean = p.strip(" ,;")
                if len(p_clean) >= min_length:
                    segments.append(p_clean)
        else:
            if len(sent) >= min_length:
                segments.append(sent)

    return segments if segments else [cleaned]


def segment_vietnamese_words(text: str) -> str:
    """Apply Vietnamese word segmentation required by PhoBERT (e.g., 'sạch sẽ' -> 'sạch_sẽ')."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""
    if HAS_UNDERTHESEA:
        try:
            return uts_word_tokenize(cleaned, format="text")
        except Exception:
            return cleaned
    return cleaned


def extract_fallback_locations(text: str) -> List[str]:
    """Extract travel destinations and landmarks via Gazetteer + prepositional capitalized phrases.

    Complements news-trained NER models (like NlpHUST/ner-vietnamese-electra-base) that may
    miss locations in short conversational travel queries (e.g. 'khách sạn ở Đà Nẵng' or
    'từ chợ Bến Thành ra bến Bạch Đằng').
    """
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    matches_with_pos: List[tuple[int, str]] = []
    lowered = cleaned.lower()

    # 1. Match known destinations / landmarks (longest names first to avoid partial overlaps)
    sorted_places = sorted(KNOWN_DESTINATIONS, key=len, reverse=True)
    occupied_spans: List[tuple[int, int]] = []
    for place in sorted_places:
        idx = lowered.find(place.lower())
        if idx != -1:
            end_idx = idx + len(place)
            overlaps = any(not (end_idx <= s or idx >= e) for s, e in occupied_spans)
            if not overlaps:
                occupied_spans.append((idx, end_idx))
                # Preserve original text slice if casing matches, else canonical gazetteer name
                matched_slice = cleaned[idx:end_idx]
                display_name = matched_slice if any(c.isupper() for c in matched_slice) else place
                matches_with_pos.append((idx, display_name))

    # 2. Match capitalized proper noun phrases following Vietnamese/English location prepositions
    prep_pattern = re.compile(
        r"\b(?:ở|tại|đi|đến|tới|từ|ra|sang|qua|ghé|in|at|to|from)\s+"
        r"((?:(?:chợ|bến|sân bay|cầu|biển|đảo|vịnh|núi|chùa|nhà thờ|hồ|phố|quận)\s+)?"
        r"[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẨẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
        r"[a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ0-9]*"
        r"(?:\s+[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẨẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ0-9]"
        r"[a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ0-9]*){0,3})"
    )
    for m in prep_pattern.finditer(cleaned):
        candidate = normalize_whitespace(m.group(1))
        start_pos = m.start(1)
        end_pos = m.end(1)
        overlaps = any(not (end_pos <= s or start_pos >= e) for s, e in occupied_spans)
        if candidate and not overlaps:
            occupied_spans.append((start_pos, end_pos))
            matches_with_pos.append((start_pos, candidate))

    matches_with_pos.sort(key=lambda item: item[0])
    ordered_places: List[str] = []
    seen_lower = set()
    for _, name in matches_with_pos:
        key = name.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            ordered_places.append(name)
    return ordered_places


def extract_rule_based_entities(text: str) -> Dict[str, List[str]]:
    """Extract temporal expressions, trip durations, and budgets via regex (Report Step B4).

    Needed because standard NER models (e.g. NlpHUST/ner-vietnamese-electra-base)
    only tag LOC, ORG, PER, and MISC without DATE/TIME or MONEY entities.
    """
    cleaned = normalize_whitespace(text)

    time_patterns = [
        r"\b(?:hôm nay|ngày mai|ngày mốt|hôm qua)\b",
        r"\b(?:cuối tuần này|cuối tuần sau|cuối tuần tới|cuối tuần)\b",
        r"\b(?:tuần này|tuần sau|tuần tới|tháng này|tháng sau|tháng tới|năm sau|năm tới)\b",
        r"\b(?:sáng mai|chiều mai|tối mai|sáng nay|chiều nay|tối nay)\b",
        r"\b(?:thứ\s*[2-7]|chủ nhật|cn)\s*(?:tuần này|tuần sau|tuần tới)?\b",
        r"\b(?:ngày\s*)?\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
        r"\btháng\s*\d{1,2}(?:[/-]\d{2,4})?\b",
        r"\b(?:dịp\s*)?(?:tết|lễ\s*\d{1,2}[/-]\d{1,2})\b",
        r"\b(?:today|tomorrow|tonight|this weekend|next weekend|next week|next month)\b",
    ]

    duration_patterns = [
        r"\b\d+\s*ngày\s*\d+\s*đêm\b",
        r"\b\d+\s*(?:ngày|đêm|tuần)\b",
        r"\b\d+\s*(?:days?|nights?|weeks?)\b",
    ]

    budget_patterns = [
        r"\b\d+(?:[.,]\d+)?\s*(?:triệu|tr|củ|k|nghìn|ngàn|vnđ|vnd|usd|\$)\b",
        r"\$\s*\d+(?:[.,]\d+)?\b",
    ]

    def _find_matches(patterns: List[str]) -> List[str]:
        found: List[str] = []
        seen = set()
        for pat in patterns:
            for match in re.finditer(pat, cleaned, flags=re.IGNORECASE):
                val = normalize_whitespace(match.group(0))
                key = val.lower()
                if val and key not in seen:
                    seen.add(key)
                    found.append(val)
        return found

    return {
        "times": _find_matches(time_patterns),
        "durations": _find_matches(duration_patterns),
        "budgets": _find_matches(budget_patterns),
    }
