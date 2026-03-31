"""
============================================
WEB DEMO - Giao diện web phân loại rác thải
============================================
Sử dụng Gradio để tạo giao diện web đơn giản.
Người dùng upload ảnh → model dự đoán → hiển thị kết quả.
"""

import os
import sys
import numpy as np
from PIL import Image

# Thêm thư mục src vào path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from config import (
    BEST_MODEL_PATH, IMG_SIZE,
    CLASS_NAMES, CLASS_NAMES_VI
)

import tensorflow as tf


def load_model():
    """Tải model đã train."""
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"❌ Không tìm thấy model tại: {BEST_MODEL_PATH}\n"
            f"💡 Hãy train model trước bằng: python src/train.py"
        )
    return tf.keras.models.load_model(BEST_MODEL_PATH)


def predict(image):
    """
    Hàm dự đoán cho Gradio interface.
    
    Args:
        image: PIL Image từ Gradio
    
    Returns:
        dict: Tên lớp -> xác suất (cho Gradio Label component)
    """
    # Resize ảnh
    image = image.resize((IMG_SIZE, IMG_SIZE))
    
    # Chuyển sang numpy array
    img_array = np.array(image).astype(np.float32)
    
    # Chuẩn hoá theo MobileNetV2
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # Thêm batch dimension
    img_batch = np.expand_dims(img_array, axis=0)
    
    # Dự đoán
    predictions = model.predict(img_batch, verbose=0)[0]
    
    # Tạo dict kết quả {tên_lớp_vi: xác_suất}
    results = {}
    for i, class_name in enumerate(CLASS_NAMES):
        label = CLASS_NAMES_VI[class_name]
        results[label] = float(predictions[i])
    
    return results


# ============================================
# MAIN - Khởi chạy web demo
# ============================================
if __name__ == "__main__":
    try:
        import gradio as gr
    except ImportError:
        print("❌ Chưa cài Gradio! Chạy: pip install gradio")
        sys.exit(1)
    
    # Load model
    print("📥 Đang tải model...")
    model = load_model()
    print("✅ Model đã sẵn sàng!")
    
    # Tạo giao diện Gradio
    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="📸 Upload ảnh rác thải"),
        outputs=gr.Label(num_top_classes=6, label="🏷️ Kết quả phân loại"),
        title="🗑️ Phân Loại Rác Thải Bằng AI",
        description="""
        ## Hướng dẫn sử dụng:
        1. Upload ảnh rác thải (hoặc chụp từ webcam)
        2. Model sẽ phân loại vào 1 trong 6 loại: Bìa carton, Thủy tinh, Kim loại, Giấy, Nhựa, Rác khác
        3. Kết quả hiển thị độ tin cậy cho từng loại
        
        **Lưu ý**: Model đạt độ chính xác tốt nhất với ảnh chụp gần, nền sạch.
        """,
        examples=[],   # Thêm ảnh mẫu vào đây nếu có
        theme=gr.themes.Soft(),
        flagging_mode="never",
    )
    
    # Chạy server
    print("\n🌐 Khởi động web server...")
    print("   Mở trình duyệt tại: http://localhost:7860")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True     # Đặt True nếu muốn tạo link public
    )
