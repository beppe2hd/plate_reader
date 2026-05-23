from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from PIL import Image, ExifTags
import io
import base64
import hashlib
import uvicorn
import cv2
from ultralytics import YOLO
from paddleocr import PaddleOCR
import datetime as dt

app = FastAPI(title="Image Analysis API", version="1.0.0")

def plate_ocr(img):
            ocr = PaddleOCR(use_angle_cls=True, lang='en')
            ocr_result = ocr.ocr(img)
            return ocr_result[0]['rec_texts'][0]


class ImageAnalysisResponse(BaseModel):
    targa: str
    confidance: float
    data: str
   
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

def run_inference(img, model_path="./weights/best.pt",
                  conf=0.5, save=True):
    """
    source: percorso immagine, video, oppure 0 per webcam
    """
    model = YOLO(model_path)
    results = model.predict(source=img, conf=conf, save=save, imgsz=640)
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

@app.get("/")
def root():
    return {"message": "Image Analysis API is running. POST an image to /analyze"}


@app.post("/analyze", response_model=ImageAnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
):
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}. Allowed: {allowed_types}",
        )

    raw_bytes = await file.read()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Cannot decode image: {e}")
    pt, conf = run_inference(img)
    

    return ImageAnalysisResponse(
        targa=pt,
        confidance=conf,
        data=str(dt.datetime.now())
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)