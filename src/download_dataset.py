"""
============================================
DOWNLOAD DATASET - Tải và Chuẩn bị Dataset
============================================
Script hỗ trợ tải dataset từ nhiều nguồn và tổ chức
vào cấu trúc thư mục chuẩn cho dự án.

Hỗ trợ:
1. Tải từ Kaggle (cần kaggle API key)
2. Tải từ URL trực tiếp
3. Chia thủ công từ 1 thư mục gốc thành train/val/test
"""

import os
import sys
import shutil
import random
from pathlib import Path

# Thêm thư mục src vào path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import DATASET_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, CLASS_NAMES, ensure_dirs


def split_dataset(source_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Chia dataset từ 1 thư mục gốc thành train/val/test.
    
    Cấu trúc thư mục nguồn:
        source_dir/
        ├── plastic/
        ├── paper/
        ├── metal/
        ├── organic/
        ├── hazardous/
        └── other/
    
    Args:
        source_dir (str): Đường dẫn thư mục chứa ảnh gốc (mỗi lớp 1 folder)
        train_ratio (float): Tỷ lệ train (mặc định 70%)
        val_ratio (float): Tỷ lệ validation (mặc định 15%)
        test_ratio (float): Tỷ lệ test (mặc định 15%)
        seed (int): Random seed
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Tổng tỷ lệ train + val + test phải bằng 1.0!"
    
    random.seed(seed)
    
    print("=" * 60)
    print("📂 CHIA DATASET THÀNH TRAIN / VAL / TEST")
    print("=" * 60)
    print(f"   Nguồn: {source_dir}")
    print(f"   Tỷ lệ: Train={train_ratio:.0%} | Val={val_ratio:.0%} | Test={test_ratio:.0%}")
    print()
    
    if not os.path.exists(source_dir):
        print(f"❌ Thư mục nguồn không tồn tại: {source_dir}")
        return
    
    # Đảm bảo thư mục đích tồn tại
    ensure_dirs()
    
    # Duyệt qua từng lớp
    for class_name in sorted(os.listdir(source_dir)):
        class_dir = os.path.join(source_dir, class_name)
        
        if not os.path.isdir(class_dir):
            continue
        
        # Lấy danh sách file ảnh
        images = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'))
        ]
        
        if len(images) == 0:
            print(f"   ⚠️  {class_name}: Không có ảnh!")
            continue
        
        # Xáo trộn
        random.shuffle(images)
        
        # Tính số lượng cho mỗi tập
        total = len(images)
        n_train = int(total * train_ratio)
        n_val = int(total * val_ratio)
        n_test = total - n_train - n_val  # Phần còn lại cho test
        
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:]
        }
        
        split_dirs = {
            "train": os.path.join(TRAIN_DIR, class_name),
            "val": os.path.join(VAL_DIR, class_name),
            "test": os.path.join(TEST_DIR, class_name)
        }
        
        # Copy ảnh vào từng tập
        for split_name, file_list in splits.items():
            dest_dir = split_dirs[split_name]
            os.makedirs(dest_dir, exist_ok=True)
            
            for fname in file_list:
                src = os.path.join(class_dir, fname)
                dst = os.path.join(dest_dir, fname)
                shutil.copy2(src, dst)
        
        print(f"   ✅ {class_name:15s}: {total:5d} ảnh → "
              f"Train={n_train}, Val={n_val}, Test={n_test}")
    
    print("\n✅ Hoàn tất chia dataset!")
    print(f"   📁 Train: {TRAIN_DIR}")
    print(f"   📁 Val:   {VAL_DIR}")
    print(f"   📁 Test:  {TEST_DIR}")


def download_from_kaggle(dataset_name="techsash/waste-classification-data"):
    """
    Tải dataset từ Kaggle.
    
    Yêu cầu:
    - Cài kaggle: pip install kaggle
    - Đặt API key tại ~/.kaggle/kaggle.json
    
    Args:
        dataset_name: Tên dataset trên Kaggle
    """
    try:
        import kaggle
    except ImportError:
        print("❌ Chưa cài thư viện kaggle!")
        print("   1. pip install kaggle")
        print("   2. Tạo API key tại: https://www.kaggle.com/settings")
        print("   3. Lưu kaggle.json vào ~/.kaggle/kaggle.json")
        return
    
    print(f"📥 Đang tải dataset: {dataset_name}")
    download_dir = os.path.join(DATASET_DIR, "raw")
    os.makedirs(download_dir, exist_ok=True)
    
    os.system(f"kaggle datasets download -d {dataset_name} -p {download_dir} --unzip")
    
    print(f"✅ Dataset đã tải về: {download_dir}")
    print("💡 Tiếp theo, chạy split_dataset() để chia thành train/val/test")


def print_download_guide():
    """In hướng dẫn tải dataset thủ công."""
    guide = """
╔══════════════════════════════════════════════════════════════╗
║         📥 HƯỚNG DẪN TẢI DATASET PHÂN LOẠI RÁC THẢI        ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  CÁCH 1: Tải từ Kaggle (Khuyên dùng)                       ║
║  ─────────────────────────────────────                       ║
║  Dataset: "Garbage Classification"                           ║
║  Link: https://www.kaggle.com/datasets/asdasdasasdas/        ║
║        garbage-classification                                ║
║                                                              ║
║  Bước 1: Đăng nhập Kaggle → Nhấn "Download"                ║
║  Bước 2: Giải nén vào thư mục dataset/raw/                  ║
║  Bước 3: Chạy script này để chia train/val/test             ║
║          python src/download_dataset.py --split <đường_dẫn> ║
║                                                              ║
║  CÁCH 2: Tải từ Kaggle API                                  ║
║  ─────────────────────────────                               ║
║  pip install kaggle                                          ║
║  kaggle datasets download -d asdasdasasdas/                  ║
║      garbage-classification -p dataset/raw --unzip           ║
║                                                              ║
║  CÁCH 3: Tải từ GitHub (TrashNet)                           ║
║  ────────────────────────────────                            ║
║  git clone https://github.com/garythung/trashnet.git        ║
║  → Copy các thư mục ảnh vào dataset/raw/                    ║
║                                                              ║
║  SAU KHI TẢI: Đảm bảo cấu trúc thư mục như sau:            ║
║  dataset/raw/                                                ║
║  ├── cardboard/  (hoặc paper/)                               ║
║  ├── glass/      (hoặc hazardous/)                           ║
║  ├── metal/                                                  ║
║  ├── paper/                                                  ║
║  ├── plastic/                                                ║
║  └── trash/      (hoặc other/)                               ║
║                                                              ║
║  Sau đó chạy:                                                ║
║  python src/download_dataset.py --split dataset/raw          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(guide)


def rename_classes(source_dir, mapping=None):
    """
    Đổi tên thư mục lớp cho phù hợp với dự án.
    
    Ví dụ: TrashNet dùng tên "cardboard", "glass", "trash"
    → Cần đổi thành "paper", "hazardous", "other"
    
    Args:
        source_dir: Thư mục chứa các folder lớp
        mapping: Dict ánh xạ {tên_cũ: tên_mới}
    """
    if mapping is None:
        # Ánh xạ mặc định - Kaggle Garbage Classification đã khớp tên dự án
        # Chỉ cần đổi tên nếu dùng dataset khác
        mapping = {
            # Nếu dùng dataset khác có tên khác, thêm ánh xạ ở đây
            # Ví dụ: "organic_waste": "trash",
        }
    
    print("🔄 Đổi tên thư mục lớp...")
    for old_name, new_name in mapping.items():
        old_path = os.path.join(source_dir, old_name)
        new_path = os.path.join(source_dir, new_name)
        
        if os.path.exists(old_path) and old_name != new_name:
            if os.path.exists(new_path):
                # Nếu thư mục đích đã tồn tại, merge vào
                for f in os.listdir(old_path):
                    shutil.move(os.path.join(old_path, f), os.path.join(new_path, f))
                os.rmdir(old_path)
                print(f"   📁 {old_name} → {new_name} (đã merge)")
            else:
                os.rename(old_path, new_path)
                print(f"   📁 {old_name} → {new_name}")
    
    print("✅ Đổi tên hoàn tất!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="📥 Tải và chuẩn bị dataset")
    parser.add_argument("--split", type=str, default=None,
                        help="Đường dẫn thư mục ảnh gốc để chia train/val/test")
    parser.add_argument("--kaggle", action="store_true",
                        help="Tải dataset từ Kaggle")
    parser.add_argument("--rename", type=str, default=None,
                        help="Đổi tên thư mục lớp (đường dẫn thư mục)")
    parser.add_argument("--guide", action="store_true",
                        help="Hiển thị hướng dẫn tải dataset")
    parser.add_argument("--train-ratio", type=float, default=0.7,
                        help="Tỷ lệ train (mặc định: 0.7)")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Tỷ lệ validation (mặc định: 0.15)")
    
    args = parser.parse_args()
    
    if args.guide or (not args.split and not args.kaggle and not args.rename):
        print_download_guide()
    
    if args.rename:
        rename_classes(args.rename)
    
    if args.kaggle:
        download_from_kaggle()
    
    if args.split:
        test_ratio = 1.0 - args.train_ratio - args.val_ratio
        split_dataset(args.split, args.train_ratio, args.val_ratio, test_ratio)
