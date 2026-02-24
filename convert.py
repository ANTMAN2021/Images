import os
import shutil
import yaml
import zipfile

# ================= CONFIG =================
SOURCE_IMAGES = "faces_yolo\imagescvat"
SOURCE_LABELS = "faces_yolo/labelscvat"

OUTPUT_DIR = "cvat_ready_dataset"
ZIP_NAME = "cvat_yolo_dataset.zip"

CLASS_NAMES = ["face"]   # your class list
# ==========================================

def create_structure():
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

def copy_files():
    for split in ["train", "val"]:
        src_img = os.path.join(SOURCE_IMAGES, split)
        src_lbl = os.path.join(SOURCE_LABELS, split)

        dst_img = os.path.join(OUTPUT_DIR, "images", split)
        dst_lbl = os.path.join(OUTPUT_DIR, "labels", split)

        if os.path.exists(src_img):
            for f in os.listdir(src_img):
                shutil.copy(os.path.join(src_img, f), dst_img)

        if os.path.exists(src_lbl):
            for f in os.listdir(src_lbl):
                shutil.copy(os.path.join(src_lbl, f), dst_lbl)

def create_yaml():
    data = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)}
    }

    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w") as f:
        yaml.dump(data, f, sort_keys=False)

def zip_dataset():
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(OUTPUT_DIR):
            for file in files:
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, OUTPUT_DIR)
                z.write(full_path, rel_path)

def main():
    create_structure()
    copy_files()
    create_yaml()
    zip_dataset()
    print("✅ CVAT-compatible YOLO dataset created:", ZIP_NAME)

if __name__ == "__main__":
    main()