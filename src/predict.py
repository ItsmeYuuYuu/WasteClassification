"""
============================================
PREDICT - Dự đoán & Demo Realtime
============================================
Module chịu trách nhiệm:
- Dự đoán ảnh đơn lẻ
- Demo realtime qua webcam với OpenCV
- Hiển thị lớp phân loại + độ tin cậy
"""

import os
import sys
import argparse
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (
    BEST_MODEL_PATH, IMG_SIZE,
    CLASS_NAMES, CLASS_NAMES_VI,
    WEBCAM_INDEX, CONFIDENCE_THRESHOLD,
    WEBCAM_FRAME_WIDTH, WEBCAM_FRAME_HEIGHT
)
from model_builder import load_trained_model


def preprocess_image(image, img_size=IMG_SIZE):
    """
    Tiền xử lý ảnh để đưa vào model.
    
    Args:
        image: Ảnh dạng numpy array (BGR từ OpenCV hoặc RGB)
        img_size: Kích thước đầu vào model
    
    Returns:
        numpy array: Ảnh đã tiền xử lý, shape (1, img_size, img_size, 3)
    """
    # Nếu là ảnh BGR (từ OpenCV), chuyển sang RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        # OpenCV đọc ảnh BGR, cần chuyển sang RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image
    
    # Resize về kích thước model yêu cầu
    image_resized = cv2.resize(image_rgb, (img_size, img_size))
    
    # Chuẩn hóa theo MobileNetV2 (pixel values từ [-1, 1])
    image_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_resized.astype(np.float32)
    )
    
    # Thêm batch dimension: (H, W, C) -> (1, H, W, C)
    image_batch = np.expand_dims(image_preprocessed, axis=0)
    
    return image_batch


def predict_single_image(model, image_path):
    """
    Dự đoán lớp rác thải cho một ảnh đơn lẻ.
    
    Args:
        model: Model đã load
        image_path: Đường dẫn tới ảnh
    
    Returns:
        dict: Kết quả dự đoán gồm class, confidence, top3
    """
    # Kiểm tra file tồn tại
    if not os.path.exists(image_path):
        print(f"❌ Không tìm thấy ảnh: {image_path}")
        return None
    
    # Đọc ảnh
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Không thể đọc ảnh: {image_path}")
        return None
    
    # Tiền xử lý
    processed = preprocess_image(image)
    
    # Dự đoán
    predictions = model.predict(processed, verbose=0)[0]
    
    # Lấy top 3 dự đoán
    top3_indices = np.argsort(predictions)[::-1][:3]
    
    result = {
        "class": CLASS_NAMES[top3_indices[0]],
        "class_vi": CLASS_NAMES_VI[CLASS_NAMES[top3_indices[0]]],
        "confidence": float(predictions[top3_indices[0]]),
        "top3": [
            {
                "class": CLASS_NAMES[i],
                "class_vi": CLASS_NAMES_VI[CLASS_NAMES[i]],
                "confidence": float(predictions[i])
            }
            for i in top3_indices
        ]
    }
    
    # In kết quả
    print("\n" + "=" * 50)
    print(f"🖼️  Ảnh: {os.path.basename(image_path)}")
    print("=" * 50)
    print(f"   🏷️  Phân loại: {result['class_vi']}")
    print(f"   📊 Độ tin cậy: {result['confidence']*100:.2f}%")
    print(f"\n   📋 Top 3 dự đoán:")
    for i, pred in enumerate(result["top3"], 1):
        bar = "█" * int(pred["confidence"] * 30)
        print(f"      {i}. {pred['class_vi']:20s} {pred['confidence']*100:6.2f}% {bar}")
    print("=" * 50)
    
    # Hiển thị ảnh với kết quả
    display_image = cv2.imread(image_path)
    display_image = cv2.resize(display_image, (400, 400))
    
    # Thêm text lên ảnh (dùng tên tiếng Anh vì OpenCV không hỗ trợ Unicode)
    label = f"{result['class']} ({result['confidence']*100:.1f}%)"
    cv2.putText(
        display_image, label,
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 255, 0), 2
    )
    
    cv2.imshow("Ket qua phan loai", display_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return result


def demo_webcam(model):
    """
    Demo realtime phân loại rác qua webcam.
    
    Phím tắt:
    - q: Thoát
    - s: Chụp ảnh màn hình
    - Space: Tạm dừng/tiếp tục
    """
    print("\n" + "=" * 50)
    print("📹 DEMO REALTIME - PHÂN LOẠI RÁC QUA WEBCAM")
    print("=" * 50)
    print("   Phím tắt:")
    print("   [q] - Thoát")
    print("   [s] - Chụp ảnh màn hình")
    print("   [Space] - Tạm dừng/tiếp tục")
    print("=" * 50)
    
    # Mở webcam
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    
    if not cap.isOpened():
        print("❌ Không thể mở webcam! Kiểm tra kết nối.")
        return
    
    # Thiết lập kích thước khung hình
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_FRAME_HEIGHT)
    
    paused = False
    frame_count = 0
    screenshot_count = 0
    
    # Khởi tạo biến dự đoán mặc định (tránh lỗi NameError ở frame đầu tiên)
    pred_class = CLASS_NAMES[0]
    pred_class_vi = CLASS_NAMES_VI[pred_class]
    confidence = 0.0
    
    print("✅ Webcam đã sẵn sàng! Đưa rác vào trước camera...")
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("❌ Không thể đọc frame từ webcam!")
                break
        
        # Chỉ dự đoán mỗi 5 frame để giảm tải
        frame_count += 1
        if frame_count % 5 == 0 or paused:
            # Tiền xử lý và dự đoán
            processed = preprocess_image(frame)
            predictions = model.predict(processed, verbose=0)[0]
            
            # Lấy kết quả
            pred_idx = np.argmax(predictions)
            pred_class = CLASS_NAMES[pred_idx]
            pred_class_vi = CLASS_NAMES_VI[pred_class]
            confidence = predictions[pred_idx]
        
        # Tạo bản sao để vẽ overlay
        display = frame.copy()
        
        # ---- Vẽ thanh thông tin phía trên ----
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (display.shape[1], 120), (0, 0, 0), -1)
        display = cv2.addWeighted(overlay, 0.7, display, 0.3, 0)
        
        # Tiêu đề
        cv2.putText(
            display, "PHAN LOAI RAC THAI - AI",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (255, 255, 255), 2
        )
        
        # Kết quả phân loại
        if confidence >= CONFIDENCE_THRESHOLD:
            # Màu xanh nếu tin cậy cao, vàng nếu trung bình
            color = (0, 255, 0) if confidence >= 0.8 else (0, 255, 255)
            
            cv2.putText(
                display, f"Loai: {pred_class} ({pred_class_vi})",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color, 2
            )
            cv2.putText(
                display, f"Do tin cay: {confidence*100:.1f}%",
                (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                color, 2
            )
            
            # Thanh progress bar tin cậy
            bar_width = int(confidence * 300)
            cv2.rectangle(display, (10, 95), (10 + bar_width, 110), color, -1)
            cv2.rectangle(display, (10, 95), (310, 110), (255, 255, 255), 1)
        else:
            cv2.putText(
                display, "Dang nhan dien... (do tin cay thap)",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 165, 255), 2
            )
        
        # Trạng thái tạm dừng
        if paused:
            cv2.putText(
                display, "[TAM DUNG - Nhan SPACE de tiep tuc]",
                (10, display.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255), 2
            )
        
        # Hiển thị
        cv2.imshow("Waste Classification - Phan Loai Rac", display)
        
        # Xử lý phím bấm
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord("q"):
            # Thoát
            print("\n👋 Đã thoát demo webcam.")
            break
        elif key == ord("s"):
            # Chụp ảnh
            screenshot_count += 1
            filename = f"screenshot_{screenshot_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"📸 Đã chụp: {filename}")
        elif key == ord(" "):
            # Tạm dừng/tiếp tục
            paused = not paused
            status = "TẠM DỪNG" if paused else "TIẾP TỤC"
            print(f"⏸️  {status}")
    
    # Giải phóng tài nguyên
    cap.release()
    cv2.destroyAllWindows()


def main():
    """
    Hàm chính - xử lý tham số dòng lệnh.
    
    Cách sử dụng:
        python predict.py --image path/to/image.jpg    # Dự đoán 1 ảnh
        python predict.py --webcam                      # Demo webcam
        python predict.py --model path/to/model.keras   # Chỉ định model
    """
    parser = argparse.ArgumentParser(
        description="🗑️ Phân loại rác thải bằng AI - Predict & Demo"
    )
    
    # Tham số
    parser.add_argument(
        "--image", type=str, default=None,
        help="Đường dẫn tới ảnh cần phân loại"
    )
    parser.add_argument(
        "--webcam", action="store_true",
        help="Chạy demo realtime qua webcam"
    )
    parser.add_argument(
        "--model", type=str, default=BEST_MODEL_PATH,
        help=f"Đường dẫn tới model (mặc định: {BEST_MODEL_PATH})"
    )
    
    args = parser.parse_args()
    
    # Kiểm tra có ít nhất 1 mode được chọn
    if not args.image and not args.webcam:
        parser.print_help()
        print("\n⚠️  Vui lòng chọn --image hoặc --webcam!")
        return
    
    # Load model
    try:
        model = load_trained_model(args.model)
    except FileNotFoundError as e:
        print(e)
        print("💡 Hãy train model trước bằng: python src/train.py")
        return
    
    # Chạy theo mode đã chọn
    if args.image:
        predict_single_image(model, args.image)
    
    if args.webcam:
        demo_webcam(model)


if __name__ == "__main__":
    main()
