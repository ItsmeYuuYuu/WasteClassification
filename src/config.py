"""
============================================
CẤU HÌNH DỰ ÁN PHÂN LOẠI RÁC THẢI
============================================
File chứa tất cả các hằng số và cấu hình cho dự án.
Chỉnh sửa file này để thay đổi tham số mà không cần sửa code chính.
"""

import os

# ============================================
# ĐƯỜNG DẪN THƯ MỤC
# ============================================
# Thư mục gốc của dự án (lùi 1 cấp từ src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Đường dẫn dataset
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Đường dẫn lưu model
MODELS_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "final_model.keras")

# ============================================
# THAM SỐ MÔ HÌNH
# ============================================
# Kích thước ảnh đầu vào (MobileNetV2 mặc định 224x224)
IMG_SIZE = 224
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)

# Kích thước batch - giảm nếu bị hết bộ nhớ GPU
BATCH_SIZE = 32

# Số epoch tối đa (EarlyStopping sẽ dừng sớm nếu không cải thiện)
EPOCHS = 50

# Tốc độ học (learning rate)
LEARNING_RATE = 0.0001

# Fine-tuning learning rate (nhỏ hơn để tránh phá vỡ weights đã học)
FINE_TUNE_LR = 0.00001

# Số lớp cuối cùng của base model sẽ được unfreeze khi fine-tune
FINE_TUNE_LAYERS = 50

# ============================================
# DANH SÁCH CÁC LỚP PHÂN LOẠI
# (Khớp với dataset Kaggle Garbage Classification)
# ============================================
CLASS_NAMES = [
    "cardboard",   # Bìa carton
    "glass",       # Thủy tinh
    "metal",       # Kim loại
    "paper",       # Giấy
    "plastic",     # Nhựa
    "trash",       # Rác khác
]

# Tên tiếng Việt tương ứng (dùng để hiển thị)
CLASS_NAMES_VI = {
    "cardboard": "Bìa carton 📦",
    "glass":     "Thủy tinh 🥃",
    "metal":     "Kim loại 🥫",
    "paper":     "Giấy 📄",
    "plastic":   "Nhựa ♻️",
    "trash":     "Rác khác 🗑️",
}

# Số lượng lớp phân loại
NUM_CLASSES = len(CLASS_NAMES)

# ============================================
# CẤU HÌNH DATA AUGMENTATION
# ============================================
AUGMENTATION_CONFIG = {
    "rotation_range": 30,           # Xoay ngẫu nhiên ±30 độ
    "width_shift_range": 0.2,       # Dịch ngang ±20%
    "height_shift_range": 0.2,      # Dịch dọc ±20%
    "shear_range": 0.2,             # Biến dạng cắt
    "zoom_range": 0.2,              # Zoom ±20%
    "horizontal_flip": True,        # Lật ngang
    "vertical_flip": False,         # Không lật dọc (rác thường có hướng cố định)
    "brightness_range": [0.8, 1.2], # Điều chỉnh độ sáng
    "fill_mode": "nearest",         # Cách điền pixel khi biến đổi
}

# ============================================
# CẤU HÌNH EARLY STOPPING
# ============================================
EARLY_STOPPING_PATIENCE = 10    # Số epoch không cải thiện trước khi dừng
MIN_DELTA = 0.001               # Thay đổi tối thiểu để coi là "cải thiện"

# ============================================
# CẤU HÌNH WEBCAM DEMO
# ============================================
WEBCAM_INDEX = 0                # Index webcam (0 = webcam mặc định)
CONFIDENCE_THRESHOLD = 0.5     # Ngưỡng tin cậy tối thiểu để hiển thị dự đoán
WEBCAM_FRAME_WIDTH = 640        # Chiều rộng khung hình webcam
WEBCAM_FRAME_HEIGHT = 480       # Chiều cao khung hình webcam

# ============================================
# TIỆN ÍCH
# ============================================
def ensure_dirs():
    """Tạo các thư mục cần thiết nếu chưa tồn tại."""
    dirs = [DATASET_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, MODELS_DIR]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def print_config():
    """In ra cấu hình hiện tại để kiểm tra."""
    print("=" * 50)
    print("📋 CẤU HÌNH DỰ ÁN PHÂN LOẠI RÁC THẢI")
    print("=" * 50)
    print(f"  📁 Thư mục gốc     : {BASE_DIR}")
    print(f"  📁 Dataset          : {DATASET_DIR}")
    print(f"  📁 Models           : {MODELS_DIR}")
    print(f"  🖼️  Kích thước ảnh   : {IMG_SIZE}x{IMG_SIZE}")
    print(f"  📦 Batch size       : {BATCH_SIZE}")
    print(f"  🔄 Epochs           : {EPOCHS}")
    print(f"  📈 Learning rate    : {LEARNING_RATE}")
    print(f"  🏷️  Số lớp           : {NUM_CLASSES}")
    print(f"  🏷️  Các lớp          : {CLASS_NAMES}")
    print("=" * 50)


if __name__ == "__main__":
    print_config()
