"""
============================================
DATA LOADER - Tải và Tiền xử lý Dữ liệu
============================================
Module chịu trách nhiệm:
- Tải ảnh từ thư mục dataset
- Áp dụng data augmentation cho tập train
- Chuẩn hóa ảnh cho tập val/test
"""

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Import cấu hình
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    IMG_SIZE, BATCH_SIZE,
    AUGMENTATION_CONFIG, CLASS_NAMES
)


def create_train_generator():
    """
    Tạo generator cho dữ liệu huấn luyện với data augmentation.
    
    Data augmentation giúp:
    - Tăng đa dạng dữ liệu, giảm overfitting
    - Mô phỏng các điều kiện chụp ảnh khác nhau
    
    Returns:
        DirectoryIterator: Generator cho dữ liệu train
    """
    # Tạo ImageDataGenerator với các biến đổi augmentation
    train_datagen = ImageDataGenerator(
        # Chuẩn hóa pixel về [-1, 1] (MobileNetV2 yêu cầu)
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        # Các biến đổi augmentation từ config
        **AUGMENTATION_CONFIG
    )
    
    # Tải ảnh từ thư mục train
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",       # One-hot encoding cho multi-class
        classes=CLASS_NAMES,            # Đảm bảo thứ tự lớp nhất quán
        shuffle=True,                   # Xáo trộn dữ liệu
        seed=42                         # Seed cố định để tái lập kết quả
    )
    
    return train_generator


def create_val_generator():
    """
    Tạo generator cho dữ liệu validation (KHÔNG augmentation).
    
    Tập validation phải giữ nguyên ảnh gốc để đánh giá chính xác.
    
    Returns:
        DirectoryIterator: Generator cho dữ liệu validation
    """
    val_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )
    
    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False               # Không xáo trộn để tính metric chính xác
    )
    
    return val_generator


def create_test_generator():
    """
    Tạo generator cho dữ liệu test (KHÔNG augmentation).
    
    Returns:
        DirectoryIterator: Generator cho dữ liệu test
    """
    test_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )
    
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False
    )
    
    return test_generator


def get_dataset_info():
    """
    In thông tin tổng quan về dataset: số ảnh mỗi lớp, tổng số ảnh.
    Giúp kiểm tra xem dữ liệu đã được chuẩn bị đúng chưa.
    """
    print("\n" + "=" * 60)
    print("📊 THÔNG TIN DATASET")
    print("=" * 60)
    
    for split_name, split_dir in [("Train", TRAIN_DIR), ("Val", VAL_DIR), ("Test", TEST_DIR)]:
        print(f"\n📂 {split_name} ({split_dir}):")
        total = 0
        
        if not os.path.exists(split_dir):
            print(f"   ⚠️  Thư mục không tồn tại!")
            continue
            
        for class_name in sorted(os.listdir(split_dir)):
            class_dir = os.path.join(split_dir, class_name)
            if os.path.isdir(class_dir):
                count = len([
                    f for f in os.listdir(class_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))
                ])
                total += count
                emoji = "✅" if count > 0 else "❌"
                print(f"   {emoji} {class_name:15s}: {count:5d} ảnh")
        
        print(f"   {'─' * 30}")
        print(f"   📌 Tổng: {total} ảnh")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    # Chạy file này để kiểm tra dataset
    get_dataset_info()
