
# ------------------------------------------------------------
# 4. INFERENZA SU IMMAGINE / VIDEO
# ------------------------------------------------------------
import cv2
from ultralytics import YOLO
from paddleocr import PaddleOCR
import datetime as dt

# OCR
def plate_ocr(img):
            ocr = PaddleOCR(use_angle_cls=True, lang='en')
            ocr_result = ocr.ocr(img)
            # print(ocr_result)
            # print("------"*10)
            # print(ocr_result[0])
            # for line in ocr_result:
            #     print(line["rec_texts"])
            return ocr_result[0]['rec_texts'][0]

# ------------------------------------------------------------
# PREPROCESSING per migliorare l'OCR (opzionale ma consigliato)
# ------------------------------------------------------------


def preprocess_plate(plate_img):
    """
    Migliora la leggibilità della targa prima dell'OCR.
    """
    # Ridimensiona a un'altezza fissa (migliora OCR su targhe piccole)
    h, w = plate_img.shape[:2]
    target_h = 64
    scale = target_h / h
    plate_resized = cv2.resize(plate_img, (int(w * scale), target_h),
                               interpolation=cv2.INTER_CUBIC)

    # Conversione in scala di grigi
    gray = cv2.cvtColor(plate_resized, cv2.COLOR_BGR2GRAY)

    # CLAHE: migliora il contrasto locale (utile su targhe sovra/sottoesposte)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Riconversione in BGR per PaddleOCR
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

def run_inference(source, model_path="./weights/best.pt",
                  conf=0.5, save=True):
    """
    source: percorso immagine, video, oppure 0 per webcam
    """
    model = YOLO(model_path)
    results = model.predict(source=source, conf=conf, save=save, imgsz=640)
    max_area = 0

    for result in results:
        boxes = result.boxes
        print(f"Targhe rilevate: {len(boxes)}")
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            xc, yc, w, h = map(int, box.xywh[0])
            confidence = float(box.conf[0])
            print(f"  BBox: ({x1},{y1}) → ({x2},{y2}) | Confidence: {confidence:.2f}")
            print(f"BBox: ({xc},{yc}) → ({w},{h}) | Area: {w*h}")
            
            # Ritaglia la targa per eventuale OCR
            if hasattr(result, 'orig_img'):
                plate_crop = result.orig_img[y1:y2, x1:x2]
                if max_area < w*h:
                    max_area = w*h
                    plate_crop_max=plate_crop
                    conf_max=confidence
                cv2.imwrite(f"plate_{x1}_{y1}.jpg", plate_crop)
    
    plate_crop_max_opt = preprocess_plate(plate_crop_max)
    plate_text=plate_ocr(plate_crop_max_opt)

    
    return plate_text, confidence


# Esempio di utilizzo
pt, conf = run_inference("img_test.jpg")
print(f"Targa:{pt}, data:{dt.datetime.now()}, confidenza:{conf}")
# run_inference("video_traffico.mp4")
# run_inference(0)  # webcam in tempo reale

# ------------------------------------------------------------
# 5. EXPORT DEL MODELLO (opzionale)
# ------------------------------------------------------------
# Esporta in ONNX per deployment su server/edge
#model_best.export(format="onnx", imgsz=640, opset=12)

# Esporta in TorchScript per PyTorch Mobile
# model_best.export(format="torchscript")

# Esporta in TensorRT per NVIDIA GPU (massima velocità)
# model_best.export(format="engine", device=0)