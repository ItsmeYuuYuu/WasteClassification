"""
============================================
TRAIN - Huấn luyện Model Phân Loại Rác Thải
============================================
Script chính để huấn luyện model.
Bao gồm 2 phase:
  Phase 1: Train classifier head (base model frozen)
  Phase 2: Fine-tune một số lớp cuối của base model
"""

import os
import sys
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# Thêm thư mục src vào path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    EPOCHS, BEST_MODEL_PATH, FINAL_MODEL_PATH,
    MODELS_DIR, EARLY_STOPPING_PATIENCE, MIN_DELTA,
    ensure_dirs, print_config
)
from data_loader import (
    create_train_generator,
    create_val_generator,
    get_dataset_info
)
from model_builder import build_model, unfreeze_model


def create_callbacks():
    """
    Tạo danh sách callbacks cho quá trình training.
    
    Callbacks:
    - EarlyStopping: Dừng sớm nếu val_loss không cải thiện
    - ModelCheckpoint: Lưu model tốt nhất
    - ReduceLROnPlateau: Giảm LR khi val_loss bão hòa
    
    Returns:
        list: Danh sách callbacks
    """
    callbacks = [
        # Dừng sớm nếu val_loss không cải thiện sau PATIENCE epochs
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=MIN_DELTA,
            restore_best_weights=True,  # Khôi phục weights tốt nhất
            verbose=1
        ),
        
        # Lưu model tốt nhất dựa trên val_accuracy
        ModelCheckpoint(
            BEST_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        
        # Giảm learning rate khi val_loss không giảm
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,         # Giảm LR xuống 1/2
            patience=5,         # Chờ 5 epochs
            min_lr=1e-7,        # LR tối thiểu
            verbose=1
        ),
    ]
    
    return callbacks


def plot_training_history(history, save_path=None):
    """
    Vẽ biểu đồ accuracy và loss trong quá trình training.
    
    Args:
        history: Keras History object
        save_path (str, optional): Đường dẫn lưu biểu đồ
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # ---- Biểu đồ Accuracy ----
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[0].set_title("📈 Accuracy qua các Epochs", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # ---- Biểu đồ Loss ----
    axes[1].plot(history.history["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title("📉 Loss qua các Epochs", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 Biểu đồ đã lưu tại: {save_path}")
    
    # plt.show()  # Tạm tắt để script không dừng chờ đóng cửa sổ
    plt.close()


def train():
    """
    Hàm chính để huấn luyện model.
    
    Quá trình gồm 2 phase:
    Phase 1: Train chỉ classifier head (~10-15 epochs)
    Phase 2: Fine-tune cả base model (~15-30 epochs)
    """
    # Kiểm tra GPU
    print("🖥️ Kiểm tra GPU...")
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"   ✅ Tìm thấy {len(gpus)} GPU: {gpus}")
        # Cho phép tăng bộ nhớ GPU từ từ (tránh chiếm hết VRAM)
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("   ⚠️ Không tìm thấy GPU! Sẽ train trên CPU (chậm hơn nhiều).")
    
    # Đảm bảo thư mục tồn tại
    ensure_dirs()
    
    # In cấu hình
    print_config()
    
    # Kiểm tra dataset
    get_dataset_info()
    
    # ============================================
    # PHASE 1: TRAIN CLASSIFIER HEAD
    # ============================================
    print("\n" + "=" * 60)
    print("🚀 PHASE 1: TRAIN CLASSIFIER HEAD")
    print("   (Base model frozen - chỉ train các lớp mới)")
    # Tải dữ liệu
    train_gen = create_train_generator()
    val_gen = create_val_generator()
    
    from model_builder import load_trained_model
    
    # Phase 1: Train head
    print("\n" + "=" * 60)
    print("🚀 PHASE 1: TRAIN CLASSIFIER HEAD")
    print("   (Base model được freeze hoàn toàn)")
    print("=" * 60)
    
    history_phase1 = None
    if os.path.exists(BEST_MODEL_PATH):
        print(f"✅ Đã tìm thấy model của Phase 1 tại {BEST_MODEL_PATH}. Tiếp tục sang Phase 2!")
        model = load_trained_model(BEST_MODEL_PATH)
    else:
        # Xây dựng model
        model = build_model()
        print(f"\n🏋️ Bắt đầu training Phase 1 ({EPOCHS} epochs tối đa)...")
        history_phase1 = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=create_callbacks(),
            verbose=1
        )
        
        # Vẽ biểu đồ Phase 1
        plot_path_p1 = os.path.join(MODELS_DIR, "training_phase1.png")
        plot_training_history(history_phase1, save_path=plot_path_p1)

    
    # ============================================
    # PHASE 2: FINE-TUNING
    # ============================================
    print("\n" + "=" * 60)
    print("🔧 PHASE 2: FINE-TUNING")
    print("   (Mở khóa một số lớp cuối của base model)")
    print("=" * 60)
    
    # Unfreeze một số lớp cuối
    model = unfreeze_model(model)
    
    # Train tiếp (fine-tune)
    # Giảm epochs cho phase 2
    fine_tune_epochs = EPOCHS // 2
    
    print(f"\n🏋️ Bắt đầu Fine-tuning ({fine_tune_epochs} epochs tối đa)...")
    history_phase2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=fine_tune_epochs,
        callbacks=create_callbacks(),   # Tạo callbacks mới
        verbose=1
    )
    
    # Vẽ biểu đồ Phase 2
    plot_path_p2 = os.path.join(MODELS_DIR, "training_phase2.png")
    plot_training_history(history_phase2, save_path=plot_path_p2)
    
    # ============================================
    # LƯU MODEL CUỐI CÙNG
    # ============================================
    model.save(FINAL_MODEL_PATH)
    print(f"\n💾 Model cuối cùng đã lưu tại: {FINAL_MODEL_PATH}")
    
    # In kết quả
    print("\n" + "=" * 60)
    print("✅ HOÀN TẤT TRAINING!")
    print("=" * 60)
    
    # Lấy accuracy cuối cùng
    if history_phase2.history["val_accuracy"]:
        best_val_acc = max(history_phase2.history["val_accuracy"])
        print(f"   🏆 Best Val Accuracy (Phase 2): {best_val_acc:.4f}")
    
    print(f"   📁 Best model: {BEST_MODEL_PATH}")
    print(f"   📁 Final model: {FINAL_MODEL_PATH}")
    print("=" * 60)
    
    return model, history_phase1, history_phase2


if __name__ == "__main__":
    train()
