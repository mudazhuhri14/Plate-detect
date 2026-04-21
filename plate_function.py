from ultralytics import YOLO
from collections import Counter
from PIL import Image
import numpy as np
import cv2
import os

MODEL = YOLO("D:/Muda Punya/Purwadhika/Modul 4/GLASS-DEFECT/best_plate.pt")  # ganti path setelah fine-tuning
CLASS_NAME = ["plate"]

CROP_DIR = "cropped_plates"
os.makedirs(CROP_DIR, exist_ok=True)

def detect_plate(image):
    results = MODEL.predict(source=image, save=False, conf=0.3)[0]
    image_np = np.array(image)
    annotated_img = image_np.copy()

    class_counter = Counter()
    plate_found = False
    first_crop = None

    for i, box in enumerate(results.boxes):
        cls_id = int(box.cls)
        label = CLASS_NAME[cls_id] if cls_id < len(CLASS_NAME) else "unknown"
        conf = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        class_counter[label] += 1

        if label == "plate":
            plate_found = True

            # Annotated image
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(annotated_img, f"plate [{conf:.2f}]",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

            # Crop plat — simpan & ambil yang pertama
            if first_crop is None:
                plate_crop = image_np[y1:y2, x1:x2]
                crop_path = os.path.join(CROP_DIR, f"plate_{i+1}.jpg")
                cv2.imwrite(crop_path, cv2.cvtColor(plate_crop, cv2.COLOR_RGB2BGR))
                first_crop = Image.fromarray(plate_crop)

    summary = "\n".join([f"{label}: {count}" for label, count in class_counter.items()])

    if plate_found:
        status_html = (
            "<div style='padding:10px; background-color:#e6f0ff; color:#003399;"
            "border-left:6px solid #0055ff; font-weight:bold;'>"
            "PLAT TERDETEKSI! SILAKAN CATAT NOMOR PLAT.</div>"
        )
    else:
        status_html = (
            "<div style='padding:10px; background-color:#ffe5e5; color:#a30000;"
            "border-left:6px solid #f00; font-weight:bold;'>"
            "TIDAK ADA PLAT TERDETEKSI!</div>"
        )

    return (
        Image.fromarray(annotated_img),
        first_crop,
        summary or "NO OBJECT DETECTED!",
        status_html
    )