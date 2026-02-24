import os
import cv2
import numpy as np

def validate_yolo_annotations(image_path, label_path, num_classes=1, show=True):
    """
    Validates YOLO annotation file for a single image.
    """

    # -------------------------
    # Load image
    # -------------------------
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Image not found!")
        return
    
    h, w = img.shape[:2]
    print(f"Image size: {w}x{h}")

    # -------------------------
    # Load labels
    # -------------------------
    if not os.path.exists(label_path):
        print("❌ Label file not found!")
        return

    with open(label_path, "r") as f:
        lines = f.readlines()

    print(f"Total annotations: {len(lines)}")
    print("-" * 40)

    valid = True

    for i, line in enumerate(lines):
        parts = line.strip().split()

        # 1️⃣ Check format length
        if len(parts) != 5:
            print(f"❌ Line {i+1}: Incorrect format (expected 5 values)")
            valid = False
            continue

        class_id, x, y, bw, bh = parts
        class_id = int(class_id)
        x, y, bw, bh = map(float, [x, y, bw, bh])

        # 2️⃣ Check class id
        if class_id >= num_classes or class_id < 0:
            print(f"❌ Line {i+1}: Invalid class ID {class_id}")
            valid = False

        # 3️⃣ Check normalized range
        for val, name in zip([x, y, bw, bh], ["x", "y", "width", "height"]):
            if val < 0 or val > 1:
                print(f"❌ Line {i+1}: {name} out of range (0-1)")
                valid = False

        # 4️⃣ Check width/height positive
        if bw <= 0 or bh <= 0:
            print(f"❌ Line {i+1}: Width/Height <= 0")
            valid = False

        # 5️⃣ Convert to pixel coords
        x_center = x * w
        y_center = y * h
        box_width = bw * w
        box_height = bh * h

        x1 = int(x_center - box_width / 2)
        y1 = int(y_center - box_height / 2)
        x2 = int(x_center + box_width / 2)
        y2 = int(y_center + box_height / 2)

        # 6️⃣ Check bounds
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            print(f"⚠️ Line {i+1}: Box goes outside image bounds")
            valid = False

        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, str(class_id), (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    print("-" * 40)

    if valid:
        print("✅ All annotations look structurally valid.")
    else:
        print("⚠️ Some issues detected. Check above messages.")

    if show:
        cv2.imshow("Annotation Check", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# -------------------------
# 🔧 Example Usage
# -------------------------
image_path = r"F:\WIDER\faces_yolo\images\train\61--Street_Battle_61_Street_Battle_streetfight_61_116.jpg"
label_path = r"F:\WIDER\faces_yolo\labels\train\61--Street_Battle_61_Street_Battle_streetfight_61_116.txt"

validate_yolo_annotations(image_path, label_path, num_classes=1)