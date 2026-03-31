"""
============================================
MODEL BUILDER - Xây dựng Mô hình Transfer Learning
============================================
Module chịu trách nhiệm:
- Tải MobileNetV2 pre-trained trên ImageNet
- Thêm các lớp classifier phía trên
- Cấu hình freeze/unfreeze layers cho fine-tuning
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    IMG_SHAPE, NUM_CLASSES, LEARNING_RATE,
    FINE_TUNE_LR, FINE_TUNE_LAYERS
)


def build_model(num_classes=NUM_CLASSES, img_shape=IMG_SHAPE):
    """
    Xây dựng model transfer learning với MobileNetV2.
    
    Kiến trúc:
    1. MobileNetV2 (base) - đã train trên ImageNet, freeze toàn bộ
    2. GlobalAveragePooling2D - giảm chiều feature map
    3. BatchNormalization - ổn định quá trình train
    4. Dense 256 + ReLU + Dropout - học đặc trưng mới
    5. Dense 128 + ReLU + Dropout - tinh chỉnh thêm
    6. Dense NUM_CLASSES + Softmax - phân loại cuối cùng
    
    Args:
        num_classes (int): Số lớp phân loại
        img_shape (tuple): Kích thước ảnh đầu vào (H, W, C)
    
    Returns:
        tf.keras.Model: Model đã compile
    """
    print("🔧 Đang xây dựng model Transfer Learning...")
    print(f"   Base model: MobileNetV2 (ImageNet)")
    print(f"   Input shape: {img_shape}")
    print(f"   Số lớp: {num_classes}")
    
    # ============================================
    # 1. TẢI BASE MODEL (MobileNetV2)
    # ============================================
    base_model = MobileNetV2(
        input_shape=img_shape,
        include_top=False,          # Bỏ lớp phân loại gốc (1000 lớp ImageNet)
        weights="imagenet"          # Sử dụng weights đã train trên ImageNet
    )
    
    # Freeze toàn bộ base model ban đầu
    # (chỉ train các lớp classifier mới thêm vào)
    base_model.trainable = False
    
    print(f"   Tổng layers base model: {len(base_model.layers)}")
    print(f"   Base model đã freeze: ✅")
    
    # ============================================
    # 2. XÂY DỰNG CLASSIFIER HEAD
    # ============================================
    model = models.Sequential([
        # Input layer
        layers.InputLayer(input_shape=img_shape),
        
        # Base model (feature extractor)
        base_model,
        
        # Global Average Pooling - nén feature map thành vector 1D
        layers.GlobalAveragePooling2D(),
        
        # Batch Normalization - chuẩn hóa để train ổn định hơn
        layers.BatchNormalization(),
        
        # Lớp Dense 256 neurons + Dropout
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),    # Dropout 50% để chống overfitting
        
        # Lớp Dense 128 neurons + Dropout
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),    # Dropout 30%
        
        # Lớp output - Softmax cho multi-class classification
        layers.Dense(num_classes, activation="softmax")
    ])
    
    # ============================================
    # 3. COMPILE MODEL
    # ============================================
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",    # Loss cho multi-class
        metrics=["accuracy"]                # Theo dõi accuracy
    )
    
    print("\n📊 Tóm tắt model:")
    model.summary()
    
    return model


def unfreeze_model(model, num_layers=FINE_TUNE_LAYERS):
    """
    Mở khóa (unfreeze) một số lớp cuối cùng của base model để fine-tune.
    
    Fine-tuning giúp base model thích nghi tốt hơn với dữ liệu rác thải,
    thay vì chỉ sử dụng features đã học từ ImageNet.
    
    QUAN TRỌNG: Phải dùng learning rate rất nhỏ khi fine-tune
    để tránh phá hỏng weights đã học.
    
    Args:
        model (tf.keras.Model): Model đã train phase 1
        num_layers (int): Số lớp cuối cùng sẽ unfreeze
    
    Returns:
        tf.keras.Model: Model đã recompile với LR nhỏ hơn
    """
    print(f"\n🔓 Fine-tuning: Mở khóa {num_layers} lớp cuối của base model...")
    
    # Tìm tự động base model (thường là MobileNetV2)
    base_model = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model)), None)
    if not base_model:
        raise ValueError("❌ Không tìm thấy base model (Feature Extractor) trong kiến trúc!")
    
    # Mở khóa base model
    base_model.trainable = True
    
    # Freeze lại các lớp đầu, chỉ để mở các lớp cuối
    total_layers = len(base_model.layers)
    for layer in base_model.layers[:total_layers - num_layers]:
        layer.trainable = False
    
    # Đếm số layers trainable
    trainable = sum(1 for layer in base_model.layers if layer.trainable)
    frozen = total_layers - trainable
    print(f"   Tổng layers: {total_layers}")
    print(f"   Frozen layers: {frozen}")
    print(f"   Trainable layers: {trainable}")
    
    # Compile lại với learning rate nhỏ hơn
    model.compile(
        optimizer=optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    print(f"   Learning rate mới: {FINE_TUNE_LR}")
    print("   ✅ Model đã sẵn sàng fine-tune!")
    
    return model


def load_trained_model(model_path):
    """
    Tải model đã train từ file .keras
    
    Args:
        model_path (str): Đường dẫn tới file model
    
    Returns:
        tf.keras.Model: Model đã tải
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Không tìm thấy model tại: {model_path}")
    
    print(f"📥 Đang tải model từ: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print("✅ Tải model thành công!")
    
    return model


if __name__ == "__main__":
    # Test xây dựng model
    model = build_model()
    print(f"\n✅ Model đã xây dựng thành công!")
    print(f"   Tổng parameters: {model.count_params():,}")
