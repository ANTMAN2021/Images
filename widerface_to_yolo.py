import os
import cv2

# ================= CONFIG =================
WIDER_ROOT = "WIDER"
OUT_ROOT = "faces_yolo"

TRAIN_IMG_DIR = os.path.join(WIDER_ROOT, "F:\WIDER\WIDER_train\images")
VAL_IMG_DIR   = os.path.join(WIDER_ROOT, "F:\WIDER\WIDER_val\images")

TRAIN_GT = os.path.join(WIDER_ROOT, "F:\WIDER\wider_face_split\wider_face_train_bbx_gt.txt")
VAL_GT   = os.path.join(WIDER_ROOT, "F:\WIDER\wider_face_split\wider_face_val_bbx_gt.txt")
# =========================================

def ensure_dirs():
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUT_ROOT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_ROOT, "labels", split), exist_ok=True)

def is_image_line(line):
    return line.endswith(".jpg")

def convert_split(gt_file, img_root, split):
    with open(gt_file, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    i = 0
    while i < len(lines):
        line = lines[i]

        # Expect image path
        if not is_image_line(line):
            i += 1
            continue

        img_rel_path = line
        i += 1

        # Expect number of faces
        if i >= len(lines):
            break

        try:
            num_faces = int(lines[i])
        except ValueError:
            # Corrupted entry, skip
            continue

        i += 1

        img_path = os.path.join(img_root, img_rel_path)
        if not os.path.exists(img_path):
            i += num_faces
            continue

        img = cv2.imread(img_path)
        if img is None:
            i += num_faces
            continue

        h, w = img.shape[:2]
        yolo_labels = []

        for _ in range(num_faces):
            if i >= len(lines):
                break

            parts = lines[i].split()
            i += 1

            if len(parts) < 4:
                continue

            x, y, bw, bh = map(int, parts[:4])

            if bw <= 0 or bh <= 0:
                continue

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + bw)
            y2 = min(h, y + bh)

            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue

            xc = (x1 + bw / 2) / w
            yc = (y1 + bh / 2) / h
            bw /= w
            bh /= h

            yolo_labels.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        if not yolo_labels:
            continue

        # Copy image
        out_img_name = img_rel_path.replace("/", "_")
        out_img_path = os.path.join(OUT_ROOT, "images", split, out_img_name)
        cv2.imwrite(out_img_path, img)

        # Write labels
        label_path = os.path.join(
            OUT_ROOT, "labels", split,
            out_img_name.replace(".jpg", ".txt")
        )

        with open(label_path, "w") as lf:
            lf.write("\n".join(yolo_labels))

def main():
    ensure_dirs()
    print("Converting TRAIN split...")
    convert_split(TRAIN_GT, TRAIN_IMG_DIR, "train")

    print("Converting VAL split...")
    convert_split(VAL_GT, VAL_IMG_DIR, "val")

    print("Done.")

if __name__ == "__main__":
    main()