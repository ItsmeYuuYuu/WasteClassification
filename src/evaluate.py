"""
============================================
EVALUATE - Đánh giá Model
============================================
Module chịu trách nhiệm:
- Tính confusion matrix
- Tạo classification report
- Vẽ biểu đồ đánh giá chi tiết
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    BEST_MODEL_PATH, MODELS_DIR,
    CLASS_NAMES, CLASS_NAMES_VI
)
from data_loader import create_test_generator
from model_builder import load_trained_model


def evaluate_model(model=None, model_path=None):
    """
    Đánh giá model trên tập test.
    
    Args:
        model: Model đã load (nếu None sẽ load từ file)
        model_path: Đường dẫn model (mặc định: best_model.keras)
    
    Returns:
        dict: Kết quả đánh giá (accuracy, report, confusion_matrix)
    """
    # Load model nếu chưa có
    if model is None:
        path = model_path or BEST_MODEL_PATH
        model = load_trained_model(path)
    
    # Tải dữ liệu test
    print("\n📂 Đang tải dữ liệu test...")
    test_gen = create_test_generator()
    
    if test_gen.samples == 0:
        print("❌ Không có dữ liệu test! Hãy thêm ảnh vào thư mục dataset/test/")
        return None
    
    # ============================================
    # 1. ĐÁNH GIÁ TỔNG QUAN
    # ============================================
    print("\n📊 Đang đánh giá model trên tập test...")
    loss, accuracy = model.evaluate(test_gen, verbose=1)
    print(f"\n   📈 Test Loss: {loss:.4f}")
    print(f"   📈 Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # ============================================
    # 2. DỰ ĐOÁN VÀ TÍNH METRICS
    # ============================================
    print("\n🔍 Đang tính toán chi tiết...")
    
    # Dự đoán trên toàn bộ tập test
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)     # Lớp dự đoán
    y_true = test_gen.classes                    # Lớp thực tế
    
    # Classification Report
    print("\n" + "=" * 60)
    print("📋 CLASSIFICATION REPORT")
    print("=" * 60)
    
    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # ============================================
    # 3. VẼ CONFUSION MATRIX
    # ============================================
    plot_confusion_matrix(cm, CLASS_NAMES)
    
    # ============================================
    # 4. VẼ BIỂU ĐỒ DỰ ĐOÁN SAI
    # ============================================
    plot_misclassified(test_gen, y_true, y_pred, predictions)
    
    return {
        "accuracy": accuracy,
        "loss": loss,
        "report": report,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred
    }


def plot_confusion_matrix(cm, class_names, save_path=None):
    """
    Vẽ confusion matrix dạng heatmap.
    
    Args:
        cm: Confusion matrix (numpy array)
        class_names: Danh sách tên lớp
        save_path: Đường dẫn lưu ảnh (tuỳ chọn)
    """
    plt.figure(figsize=(10, 8))
    
    # Tính phần trăm
    cm_percent = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Tạo nhãn hiển thị: số lượng + phần trăm
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_percent[i, j]:.1f}%)"
    
    # Vẽ heatmap
    sns.heatmap(
        cm_percent,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        square=True,
        cbar_kws={"label": "Phần trăm (%)"}
    )
    
    plt.title("🎯 Confusion Matrix", fontsize=16, fontweight="bold", pad=20)
    plt.ylabel("Nhãn thực tế", fontsize=12)
    plt.xlabel("Nhãn dự đoán", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Lưu ảnh
    save_to = save_path or os.path.join(MODELS_DIR, "confusion_matrix.png")
    plt.savefig(save_to, dpi=150, bbox_inches="tight")
    print(f"\n📊 Confusion matrix đã lưu tại: {save_to}")
    
    plt.show()


def plot_misclassified(test_gen, y_true, y_pred, predictions, num_images=12):
    """
    Hiển thị một số ảnh bị phân loại sai.
    Giúp phân tích lỗi của model.
    
    Args:
        test_gen: Generator dữ liệu test
        y_true: Nhãn thực tế
        y_pred: Nhãn dự đoán
        predictions: Ma trận xác suất dự đoán
        num_images: Số ảnh hiển thị
    """
    # Tìm các index dự đoán sai
    wrong_indices = np.where(y_true != y_pred)[0]
    
    if len(wrong_indices) == 0:
        print("🎉 Không có ảnh nào bị phân loại sai!")
        return
    
    # Chọn ngẫu nhiên một số ảnh sai
    num_show = min(num_images, len(wrong_indices))
    selected = np.random.choice(wrong_indices, num_show, replace=False)
    
    # Vẽ
    cols = 4
    rows = max(1, (num_show + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    fig.suptitle("❌ Các ảnh phân loại SAI", fontsize=16, fontweight="bold")
    
    # Đảm bảo axes luôn là mảng 1 chiều
    if rows == 1 and cols == 1:
        axes = [axes]
    else:
        axes = np.array(axes).flatten()
    
    for idx, ax in enumerate(axes):
        if idx < num_show:
            img_idx = selected[idx]
            
            # Lấy thông tin
            true_label = CLASS_NAMES[y_true[img_idx]]
            pred_label = CLASS_NAMES[y_pred[img_idx]]
            confidence = predictions[img_idx][y_pred[img_idx]] * 100
            
            # Lấy đường dẫn ảnh
            img_path = test_gen.filepaths[img_idx]
            img = plt.imread(img_path)
            
            ax.imshow(img)
            ax.set_title(
                f"Thực: {true_label}\nDự đoán: {pred_label} ({confidence:.1f}%)",
                fontsize=10,
                color="red"
            )
            ax.axis("off")
        else:
            ax.axis("off")
    
    plt.tight_layout()
    
    save_path = os.path.join(MODELS_DIR, "misclassified.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"📊 Ảnh phân loại sai đã lưu tại: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    evaluate_model()
