# ✈️ MyTravelHelper — AI Travel Assistant with Local Hugging Face Models & Streamlit

**Sinh viên thực hiện:** Ninh Phan Bảo Huy — **MSSV:** 25127064  

**MyTravelHelper** là ứng dụng trợ lý du lịch thông minh sử dụng các mô hình mã nguồn mở miễn phí từ **Hugging Face (`transformers`)** chạy trực tiếp trên máy cá nhân (local CPU/GPU) kết hợp giao diện web tương tác **Streamlit**.

## 1. Tính năng chính (Core & Advanced Tasks)

1. **Phân tích cảm xúc đánh giá chuyến đi & Cảm xúc theo khía cạnh (Aspect-Based Sentiment Analysis):**
   - Tách câu và mệnh đề đối lập (`nhưng`, `tuy nhiên`, `but`, `though`), tách từ tiếng Việt bằng `underthesea`.
   - Phân loại cảm xúc từng mệnh đề bằng `wonrax/phobert-base-vietnamese-sentiment` (Tiếng Việt) hoặc `cardiffnlp/twitter-roberta-base-sentiment-latest` (Tiếng Anh).
   - Kết hợp Zero-Shot (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) để đánh giá cảm xúc riêng theo từng khía cạnh: *ăn uống (food), chỗ ở (rooms), giá cả (price), dịch vụ (service), di chuyển (transportation)*.
2. **Phân loại ý định & Trích xuất thực thể từ yêu cầu người dùng (Intent Classification & Slot Filling):**
   - Nhận diện ý định (`tìm khách sạn`, `đặt tour`, `hỏi đường`, `gợi ý ăn uống`, `khác`) bằng Zero-Shot Classification.
   - Trích xuất địa điểm (`LOC`), tổ chức (`ORG`), tên người (`PER`) bằng `NlpHUST/ner-vietnamese-electra-base` (hoặc `dslim/bert-base-NER`) kết hợp Gazetteer địa danh du lịch và Regex trích xuất thời gian, thời lượng, ngân sách.
   - Tự động kiểm tra thiếu thông tin bắt buộc (hỏi lại khi thiếu địa điểm) và sinh hướng dẫn trợ lý kèm liên kết chỉ đường Google Maps.
3. **Nhận diện đa chủ đề trong đánh giá du lịch (Multi-Label Topic Detection):**
   - Phân loại đa nhãn (`multi_label=True`) trên từng câu để xác định tất cả các chủ đề xuất hiện (*ăn uống, chỗ ở, giá cả, di chuyển*) kèm câu trích dẫn minh chứng.
4. **Khám phá mô hình trực tiếp trên Hugging Face Hub (`HfApi.list_models`):**
   - Tra cứu mô hình công khai trên Hub theo `pipeline_tag`, từ khóa, lượt tải và lượt thích ngay trên giao diện ứng dụng.

## 2. Cấu trúc thư mục dự án

```text
MyTravelHelper/
├── MyTravelHelper.ipynb      # Notebook trình bày quy trình xây dựng, kiến trúc, cài đặt & kiểm thử
├── app.py                    # Ứng dụng giao diện web Streamlit (4 tab chức năng + Memory Saver)
├── requirements.txt          # Danh sách thư viện (kèm PyTorch bản CPU nhẹ)
├── README.md                 # Hướng dẫn cài đặt và triển khai
├── .gitignore                # Loại trừ thư mục cache mô hình & môi trường ảo
└── src/
    ├── __init__.py
    ├── config.py             # Danh mục 5 mô hình, nhãn mặc định, từ điển địa danh & dữ liệu mẫu
    ├── preprocessing.py      # Nhận diện ngôn ngữ, tách câu/mệnh đề, tách từ PhoBERT, trích xuất địa danh & Regex
    ├── models.py             # Tìm kiếm Hub (HfApi) & nạp pipeline cục bộ có quản lý bộ nhớ
    └── analyzers.py          # 3 luồng xử lý NLP cốt lõi & sinh phản hồi trợ lý du lịch
```

## 3. Hướng dẫn cài đặt và chạy cục bộ

```bash
# 1. Cài đặt thư viện (PyTorch bản CPU nhẹ ~180 MB)
pip install -r requirements.txt

# 2. Chạy ứng dụng giao diện web Streamlit
streamlit run app.py
```

> **Lưu ý nộp bài:** Ở lần chạy đầu tiên, `transformers` sẽ tự động tải trọng số mô hình về `~/.cache/huggingface/hub`. **Không** đính kèm thư mục cache này khi nộp bài hoặc đẩy lên GitHub.

## 4. Triển khai miễn phí lên Streamlit Community Cloud

1. Đẩy các tệp `app.py`, `src/`, `requirements.txt`, `README.md`, `.gitignore` lên một repository công khai trên **GitHub**.
2. Truy cập [https://share.streamlit.io](https://share.streamlit.io) → **Create app** → Chọn repository, nhánh `main`, tệp chính `app.py` → Nhấn **Deploy**.
3. Bật công tắc **"Chế độ tiết kiệm RAM (Memory Saver)"** ở thanh bên trái ứng dụng để vận hành ổn định trên gói miễn phí.
