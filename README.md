# 🗑️ Waste Classification - Phân Loại Rác Thải Bằng AI

> Đồ án môn AI Cơ bản - Sử dụng Deep Learning (Transfer Learning) để phân loại rác thải thành 6 loại.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Mục Lục

- [Giới thiệu](#-giới-thiệu)
- [Các lớp phân loại](#-các-lớp-phân-loại)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Cài đặt](#-cài-đặt)
- [Thu thập dữ liệu](#-thu-thập-dữ-liệu)
- [Huấn luyện model](#-huấn-luyện-model)
- [Dự đoán & Demo](#-dự-đoán--demo)
- [Kết quả](#-kết-quả)
- [Tài liệu tham khảo](#-tài-liệu-tham-khảo)

---

## 🌍 Giới Thiệu

Dự án sử dụng **Transfer Learning** với kiến trúc **MobileNetV2** (pre-trained trên ImageNet) để phân loại rác thải từ ảnh. Model được fine-tune trên bộ dataset tùy chỉnh gồm 6 loại rác, hỗ trợ:

- ✅ Huấn luyện trên Google Colab hoặc máy local
- ✅ Data augmentation mạnh để tăng cường dữ liệu
- ✅ Đánh giá chi tiết với Confusion Matrix & Classification Report
- ✅ Demo realtime qua webcam bằng OpenCV

---

## 🏷️ Các Lớp Phân Loại

| # | Tiếng Việt | Tiếng Anh | Ví dụ |
|---|-----------|-----------|-------|
| 1 | Nhựa | Plastic | Chai nhựa, túi nilon, hộp nhựa |
| 2 | Giấy | Paper | Báo cũ, giấy A4, bìa carton |
| 3 | Kim loại | Metal | Lon bia, đồ hộp, vỏ lon nước |
| 4 | Hữu cơ | Organic | Thức ăn thừa, lá cây, vỏ trái cây |
| 5 | Pin/Nguy hại | Hazardous | Pin, bóng đèn, thuốc hết hạn |
| 6 | Khác | Other | Vải, giày cũ, đồ chơi hỏng |

---

## 📁 Cấu Trúc Dự Án

```
WasteClassification/
│
├── dataset/                    # Thư mục chứa dữ liệu ảnh
│   ├── train/                  # Dữ liệu huấn luyện (~70%)
│   │   ├── plastic/
│   │   ├── paper/
│   │   ├── metal/
│   │   ├── organic/
│   │   ├── hazardous/
│   │   └── other/
│   ├── val/                    # Dữ liệu validation (~15%)
│   │   └── ... (tương tự train)
│   └── test/                   # Dữ liệu kiểm thử (~15%)
│       └── ... (tương tự train)
│
├── models/                     # Lưu model đã train
│   └── best_model.keras        # Model tốt nhất (tự tạo khi train)
│
├── notebooks/                  # Jupyter Notebooks
│   └── train.ipynb             # Notebook train chính (Colab-friendly)
│
├── src/                        # Source code Python
│   ├── config.py               # Cấu hình: kích thước ảnh, batch size, ...
│   ├── data_loader.py          # Load và augment dữ liệu
│   ├── model_builder.py        # Xây dựng model transfer learning
│   ├── train.py                # Script train model
│   ├── evaluate.py             # Đánh giá model (confusion matrix, report)
│   └── predict.py              # Dự đoán ảnh đơn lẻ + demo webcam
│
├── app/                        # Web demo (tuỳ chọn)
│   └── app.py                  # Gradio/Flask web interface
│
├── requirements.txt            # Danh sách thư viện cần cài
└── README.md                   # File hướng dẫn (file này)
```

---

## ⚙️ Cài Đặt

### Yêu cầu hệ thống
- Python 3.8 trở lên
- GPU (khuyến nghị) hoặc CPU
- Webcam (cho demo realtime)

### Cài đặt trên máy local

```bash
# Clone repository
git clone <repo-url>
cd WasteClassification

# Tạo virtual environment (khuyến nghị)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

### Sử dụng trên Google Colab

Mở file `notebooks/train.ipynb` trên Google Colab và chạy cell đầu tiên để cài đặt.

---

## 📸 Thu Thập Dữ Liệu

### Cách 1: Sử dụng dataset có sẵn

Bạn có thể tải dataset từ các nguồn sau:

1. **TrashNet** (Stanford): https://github.com/garythung/trashnet
2. **Waste Classification Data** (Kaggle): https://www.kaggle.com/datasets/techsash/waste-classification-data
3. **Garbage Classification** (Kaggle): https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification

### Cách 2: Tự thu thập

1. Chụp ảnh rác thải bằng điện thoại/webcam
2. Mỗi loại nên có ít nhất **200-500 ảnh**
3. Đặt ảnh vào thư mục tương ứng trong `dataset/train/`, `dataset/val/`, `dataset/test/`

### Tỷ lệ chia dữ liệu khuyến nghị

| Tập dữ liệu | Tỷ lệ | Mục đích |
|-------------|--------|----------|
| Train | 70% | Huấn luyện model |
| Validation | 15% | Theo dõi quá trình train |
| Test | 15% | Đánh giá cuối cùng |

---

## 🚀 Huấn Luyện Model

### Cách 1: Dùng Notebook (khuyến nghị cho Colab)

```bash
# Mở Jupyter Notebook
jupyter notebook notebooks/train.ipynb
```

Hoặc upload lên Google Colab và chạy.

### Cách 2: Dùng script Python

```bash
# Train model
python src/train.py

# Đánh giá model
python src/evaluate.py
```

### Tùy chỉnh tham số

Chỉnh sửa file `src/config.py`:

```python
IMG_SIZE = 224          # Kích thước ảnh đầu vào
BATCH_SIZE = 32         # Kích thước batch
EPOCHS = 50             # Số epoch tối đa
LEARNING_RATE = 0.001   # Tốc độ học
```

---

## 🎯 Dự Đoán & Demo

### Dự đoán ảnh đơn lẻ

```bash
python src/predict.py --image path/to/image.jpg
```

### Demo realtime qua webcam

```bash
python src/predict.py --webcam
```

**Phím tắt khi demo:**
- `q` - Thoát
- `s` - Chụp ảnh màn hình
- `Space` - Tạm dừng/tiếp tục

### Web demo (tuỳ chọn)

```bash
python app/app.py
```

Mở trình duyệt tại `http://localhost:7860`

---

## 📊 Kết Quả

*(Cập nhật sau khi train xong)*

| Metric | Giá trị |
|--------|---------|
| Accuracy (Test) | -% |
| Precision (Avg) | -% |
| Recall (Avg) | -% |
| F1-Score (Avg) | -% |

---

## 📚 Tài Liệu Tham Khảo

1. [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
2. [Transfer Learning - TensorFlow Documentation](https://www.tensorflow.org/tutorials/images/transfer_learning)
3. [ImageDataGenerator - Keras Documentation](https://keras.io/api/preprocessing/image/)
4. [TrashNet Paper](https://github.com/garythung/trashnet)

---

## 👨‍💻 Tác Giả

- **Tên**: *(Điền tên bạn)*
- **MSSV**: *(Điền mã số sinh viên)*
- **Lớp**: *(Điền lớp)*
- **Môn học**: AI Cơ bản

---

## 📝 License

MIT License - Tự do sử dụng cho mục đích học tập.
