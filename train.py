# ============================================================
# YOLO11 License Plate Detection — Training Pipeline
# ============================================================
# Requisiti: pip install ultralytics opencv-python

# Il dataset viene salvato in:
# ./License-Plate-Recognition-11/
#   ├── train/images/ & labels/
#   ├── valid/images/ & labels/
#   ├── test/images/  & labels/
#   └── data.yaml

# ------------------------------------------------------------
# 2. TRAINING DEL MODELLO YOLO11
# ------------------------------------------------------------
from ultralytics import YOLO

# Scegli la variante del modello:
# yolo11n.pt (nano, veloce) | yolo11s.pt | yolo11m.pt | yolo11l.pt | yolo11x.pt (più accurato)
model = YOLO("yolo11n.pt")  # parte da pesi pre-addestrati su COCO

results = model.train(
    data="License-Plate-Recognition-11/data.yaml",
    epochs=50,          # aumenta a 100 per maggiore accuratezza
    imgsz=640,
    batch=8,           # riduci a 8 se la GPU ha poca VRAM
    name="license_plate_detector",
    project="runs/detect",
    patience=10,        # early stopping se non migliora
    device="cpu",           # usa GPU; metti "cpu" se non hai GPU
    lr0=0.01,
    lrf=0.01,
    weight_decay=0.0005,
    optimizer="AdamW",
    augment=True,       # data augmentation (mosaic, flip, HSV)
    plots=True,         # salva grafici loss, mAP
)

print(f"Training completato. Modello salvato in: {results.save_dir}")

# ------------------------------------------------------------
# 3. VALUTAZIONE SUL TEST SET
# ------------------------------------------------------------
model_best = YOLO("./weights/best.pt")

metrics = model_best.val(
    data="License-Plate-Recognition-11/data.yaml",
    split="test",
    imgsz=640,
)
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
