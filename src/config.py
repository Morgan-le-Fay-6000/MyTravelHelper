"""Configuration, model registry, default labels, travel knowledge, and sample test cases."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a local Hugging Face model used in MyTravelHelper."""

    key: str
    model_id: str
    task: str
    languages: str
    params: str
    disk_size: str
    ram_recommended: str
    use_fast_tokenizer: bool
    requires_word_segmentation: bool
    description: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "sentiment_vi": ModelSpec(
        key="sentiment_vi",
        model_id="wonrax/phobert-base-vietnamese-sentiment",
        task="text-classification",
        languages="Tiếng Việt (Vietnamese)",
        params="~135M",
        disk_size="~540 MB",
        ram_recommended=">= 2 GB",
        use_fast_tokenizer=False,
        requires_word_segmentation=True,
        description=(
            "PhoBERT fine-tuned cho bài toán phân tích cảm xúc tiếng Việt với 3 nhãn "
            "(POS, NEG, NEU). Yêu cầu tách từ tiếng Việt trước khi đưa vào mô hình."
        ),
    ),
    "sentiment_en": ModelSpec(
        key="sentiment_en",
        model_id="cardiffnlp/twitter-roberta-base-sentiment-latest",
        task="text-classification",
        languages="English",
        params="~125M",
        disk_size="~500 MB",
        ram_recommended=">= 2 GB",
        use_fast_tokenizer=True,
        requires_word_segmentation=False,
        description=(
            "RoBERTa fine-tuned for 3-class English sentiment analysis "
            "(positive, neutral, negative)."
        ),
    ),
    "zero_shot": ModelSpec(
        key="zero_shot",
        model_id="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        task="zero-shot-classification",
        languages="Đa ngôn ngữ (15 ngôn ngữ, gồm Tiếng Việt & English)",
        params="~280M",
        disk_size="~560 MB - 1.1 GB",
        ram_recommended=">= 3 GB",
        use_fast_tokenizer=True,
        requires_word_segmentation=False,
        description=(
            "Mô hình NLI đa ngôn ngữ huấn luyện trên MNLI + XNLI, dùng chung cho "
            "phân loại ý định (single-label), nhận diện chủ đề và khía cạnh đánh giá (multi-label) "
            "mà không cần huấn luyện lại."
        ),
    ),
    "ner_vi": ModelSpec(
        key="ner_vi",
        model_id="NlpHUST/ner-vietnamese-electra-base",
        task="token-classification",
        languages="Tiếng Việt (Vietnamese)",
        params="~133M",
        disk_size="~532 MB",
        ram_recommended=">= 2 GB",
        use_fast_tokenizer=True,
        requires_word_segmentation=False,
        description=(
            "ELECTRA tiếng Việt huấn luyện trên tập VLSP 2018 để nhận diện thực thể có tên "
            "(LOC: địa điểm, ORG: tổ chức, PER: người, MISC: khác)."
        ),
    ),
    "ner_en": ModelSpec(
        key="ner_en",
        model_id="dslim/bert-base-NER",
        task="token-classification",
        languages="English",
        params="~110M",
        disk_size="~430 MB",
        ram_recommended=">= 2 GB",
        use_fast_tokenizer=True,
        requires_word_segmentation=False,
        description=(
            "BERT-base fine-tuned on CoNLL-2003 for English Named Entity Recognition "
            "(LOC, ORG, PER, MISC)."
        ),
    ),
}

# Default labels for Vietnamese & English (aligned with Report Section 6 & Assignment Rubric)
DEFAULT_ASPECTS: Dict[str, List[str]] = {
    "vi": ["ăn uống", "chỗ ở", "giá cả", "dịch vụ", "di chuyển"],
    "en": ["food", "rooms", "price", "service", "transportation"],
}

DEFAULT_TOPICS: Dict[str, List[str]] = {
    "vi": ["ăn uống", "chỗ ở", "giá cả", "di chuyển"],
    "en": ["food & dining", "accommodation", "pricing", "transportation"],
}

DEFAULT_INTENTS: Dict[str, List[str]] = {
    "vi": ["tìm khách sạn", "đặt tour", "hỏi đường", "gợi ý ăn uống", "khác"],
    "en": ["find hotel", "book tour", "ask directions", "food recommendation", "other"],
}

HYPOTHESIS_TEMPLATES: Dict[str, Dict[str, str]] = {
    "vi": {
        "intent": "Yêu cầu này của người dùng là về {}.",
        "topic": "Câu này nói về {}.",
        "aspect": "Câu đánh giá này đề cập đến khía cạnh {}.",
    },
    "en": {
        "intent": "This user request is about {}.",
        "topic": "This sentence is about {}.",
        "aspect": "This review sentence discusses {}.",
    },
}

# Popular Vietnamese & international destinations/landmarks used as a fallback gazetteer
# when conversational NER confidence is low or domain-shifted from news training data
KNOWN_DESTINATIONS: List[str] = [
    "chợ Bến Thành",
    "bến Bạch Đằng",
    "sân bay Tân Sơn Nhất",
    "sân bay Nội Bài",
    "sân bay Đà Nẵng",
    "nhà thờ Đức Bà",
    "phố đi bộ Nguyễn Huệ",
    "Hồ Hoàn Kiếm",
    "phố cổ Hội An",
    "Bà Nà Hills",
    "cầu Rồng",
    "biển Mỹ Khê",
    "Quận 1",
    "Quận 3",
    "TP.HCM",
    "Thành phố Hồ Chí Minh",
    "Hồ Chí Minh",
    "Sài Gòn",
    "Đà Nẵng",
    "Hà Nội",
    "Phú Quốc",
    "Nha Trang",
    "Đà Lạt",
    "Hội An",
    "Huế",
    "Sa Pa",
    "Sapa",
    "Vũng Tàu",
    "Quy Nhơn",
    "Hạ Long",
    "Vịnh Hạ Long",
    "Cần Thơ",
    "Ninh Bình",
    "Tràng An",
    "Phan Thiết",
    "Mũi Né",
    "Côn Đảo",
    "Hải Phòng",
    "Thanh Hóa",
    "Nghệ An",
    "Buôn Ma Thuột",
    "Pleiku",
    "Hà Giang",
    "Cao Bằng",
    "Mộc Châu",
    "Tam Đảo",
    "Cát Bà",
    "Phú Yên",
    "Tuy Hòa",
    "Cam Ranh",
    "Ben Thanh Market",
    "Bach Dang Wharf",
    "Tan Son Nhat Airport",
    "District 1",
    "Da Nang",
    "Hanoi",
    "Ho Chi Minh City",
    "Phu Quoc",
    "Nha Trang",
    "Da Lat",
    "Hoi An",
    "Ha Long Bay",
]

# Local food specialties for helpful assistant recommendations
LOCAL_FOOD_GUIDE: Dict[str, str] = {
    "đà nẵng": "Mì Quảng Bà Mua (Trần Bình Trọng), Bánh tráng cuốn thịt heo Trần, Hải sản Bé Mặn (Võ Nguyên Giáp).",
    "da nang": "Mi Quang Ba Mua, Tran Pork Rice Paper Rolls, and Be Man Seafood on Vo Nguyen Giap St.",
    "hà nội": "Phở Bát Đàn (49 Bát Đàn), Bún chả Hương Liên (Lê Văn Hưu), Cà phê Giảng (Nguyễn Hữu Huân).",
    "hanoi": "Pho Bat Dan, Bun Cha Huong Lien, and Giang Egg Coffee in the Old Quarter.",
    "phú quốc": "Bún quậy Kiến Xây (Bạch Đằng), Gỏi cá trích Vườn Táo, Hải sản Hàm Ninh.",
    "phu quoc": "Bun Quay Kien Xay, Vuon Tao Herring Salad, and Ham Ninh floating seafood.",
    "đà lạt": "Bánh canh Nhà Chung (13 Nhà Chung), Bánh ướt lòng gà Trang (Tăng Bạt Hổ), Lẩu gà lá é Tao Ngộ (3/4), Sữa đậu nành Tăng Bạt Hổ.",
    "da lat": "Nha Chung Banh Canh, Trang Chicken Offal Wet Cake, and Tao Ngo Basil Chicken Hotpot.",
    "hội an": "Cao lầu Thanh (26 Thái Phiên), Cơm gà Bà Buội (Phan Chu Trinh), Bánh mì Phượng (Hoàng Diệu).",
    "hoi an": "Thanh Cao Lau, Ba Buoi Chicken Rice, and Banh Mi Phuong.",
    "sài gòn": "Cơm tấm Ba Ghiền (Đặng Văn Ngữ), Bánh mì Huỳnh Hoa (Lê Thị Riêng), Ốc Đào (Nguyễn Trãi).",
    "hồ chí minh": "Cơm tấm Ba Ghiền (Đặng Văn Ngữ), Bánh mì Huỳnh Hoa (Lê Thị Riêng), Ốc Đào (Nguyễn Trãi).",
    "tp.hcm": "Cơm tấm Ba Ghiền (Đặng Văn Ngữ), Bánh mì Huỳnh Hoa (Lê Thị Riêng), Ốc Đào (Nguyễn Trãi).",
}

# Thresholds proposed in Report Section 6
SENTIMENT_NEUTRAL_THRESHOLD = 0.50
ASPECT_THRESHOLD = 0.55
TOPIC_THRESHOLD = 0.60
INTENT_CONFIDENCE_THRESHOLD = 0.45

# Sample inputs for quick demo in Notebook & Streamlit UI
SAMPLE_REVIEWS: Dict[str, List[str]] = {
    "vi": [
        "Phòng sạch sẽ, nhân viên thân thiện nhưng bữa sáng hơi nhạt.",
        "Đồ ăn ngon, giá hơi cao, nhưng đi lại bằng taxi rất tiện.",
        "Khách sạn ngay trung tâm Đà Nẵng, view biển tuyệt đẹp, giá phòng hợp lý và lễ tân hỗ trợ nhiệt tình.",
        "Phòng ốc cũ kỹ, điều hòa kêu to suốt đêm, giá lại đắt đỏ so với chất lượng.",
    ],
    "en": [
        "The room was spotless and the staff were super friendly, though breakfast was a bit bland.",
        "Great location near the beach, delicious local food, and very reasonable room prices.",
        "Overpriced rooms with noisy air conditioning, but the shuttle service to the airport was convenient.",
    ],
}

SAMPLE_REQUESTS: Dict[str, List[str]] = {
    "vi": [
        "Tìm giúp tôi khách sạn ở Đà Nẵng cho cuối tuần này",
        "Mình muốn đặt tour đi Phú Quốc 3 ngày 2 đêm vào tháng sau với ngân sách 5 triệu",
        "Chỉ giúp mình đường từ chợ Bến Thành ra bến Bạch Đằng với",
        "Gợi ý giúp mình quán ăn ngon đặc sản ở Đà Lạt tối nay",
        "Tìm khách sạn 4 sao gần biển cho gia đình ngày mai",
    ],
    "en": [
        "Find me a beachfront hotel in Da Nang for this weekend",
        "I want to book a 3-day tour to Ha Long Bay next month with a $300 budget",
        "How do I get from Tan Son Nhat Airport to District 1?",
        "Recommend local food in Hanoi tonight",
    ],
}
