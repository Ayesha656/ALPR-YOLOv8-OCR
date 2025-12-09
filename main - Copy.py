import os
import shutil
import random
from pathlib import Path
import tarfile
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors
import easyocr
import requests
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# ====================== CONFIGURATION ======================
BASE_DIR = os.path.abspath(".")
CCPD_ARCHIVE_PATH = os.path.join(BASE_DIR, "CCPD2019.tar.xz")
CCPD_EXTRACT_DIR = os.path.join(BASE_DIR, "CCPD2019_extracted")
CCPD_BASE_DIR = CCPD_EXTRACT_DIR

# Training control
USE_SUBSET = True
MAX_IMAGES = 500  # Reduced for quick testing/demo, user had 8000
VAL_RATIO = 0.2

# YOLO training config
YOLO_PRETRAINED = "yolov8n.pt" # Use nano for speed in this demo, user had 's'
EPOCHS = 5 # Reduced for speed, user had 60
BATCH_SIZE = 16
IMG_SIZE = 640

# YOLO dataset dirs
YOLO_DATASET_DIR = os.path.join(BASE_DIR, "yolo_ccpd_dataset")
YOLO_IMAGES_TRAIN = os.path.join(YOLO_DATASET_DIR, "images", "train")
YOLO_IMAGES_VAL = os.path.join(YOLO_DATASET_DIR, "images", "val")
YOLO_LABELS_TRAIN = os.path.join(YOLO_DATASET_DIR, "labels", "train")
YOLO_LABELS_VAL = os.path.join(YOLO_DATASET_DIR, "labels", "val")
YOLO_DATA_YAML = os.path.join(YOLO_DATASET_DIR, "data.yaml")

# YOLO model output
YOLO_RUN_NAME = "yolo_ccpd_detector"
YOLO_TRAINED = os.path.join(BASE_DIR, "ccpd_detector_best.pt")

# Video ALPR config
INPUT_VIDEO = os.path.join(BASE_DIR, "acar.mp4")
OUTPUT_VIDEO = os.path.join(BASE_DIR, "anpr_output_ccpd.mp4")
BLACKLIST_PREFIXES = ('A', 'M', 'N')

# PDF Report
PDF_REPORT_PATH = os.path.join(BASE_DIR, "alpr_report.pdf")

# Create dataset folders
for d in [YOLO_IMAGES_TRAIN, YOLO_IMAGES_VAL, YOLO_LABELS_TRAIN, YOLO_LABELS_VAL]:
    os.makedirs(d, exist_ok=True)

print(f"✅ Base dir: {BASE_DIR}")

# ================= 3️⃣ EXTRACT CCPD2019 IF NEEDED ======================
def extract_ccpd_archive(archive_path: str, extract_dir: str):
    if not os.path.exists(archive_path):
        print(f"❌ CCPD archive not found at: {archive_path}")
        return False

    extract_path = Path(extract_dir)
    if extract_path.exists() and any(extract_path.iterdir()):
        print("📂 CCPD already extracted, skipping re-extraction.")
        return True

    print("🔧 Extracting CCPD2019.tar.xz... this may take a while.")
    try:
        with tarfile.open(archive_path, mode="r:xz") as tar:
            tar.extractall(path=extract_dir)
        print("✅ Extraction done.")
        return True
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return False

# =============== 4️⃣ CCPD FILENAME PARSER =================
def parse_ccpd_filename(fname_stem: str):
    parts = fname_stem.split('-')
    if len(parts) < 3:
        return None
    bbox_part = parts[2]
    try:
        x1y1, x2y2 = bbox_part.split('_')
        x1, y1 = map(int, x1y1.split('&'))
        x2, y2 = map(int, x2y2.split('&'))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2
    except Exception:
        return None

def get_ccpd_bbox(fname: str, img):
    h, w = img.shape[:2]
    stem = Path(fname).stem
    parsed = parse_ccpd_filename(stem)
    if parsed is None:
        return 0, 0, w - 1, h - 1, False
    x1, y1, x2, y2 = parsed
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0, 0, w - 1, h - 1, False
    return x1, y1, x2, y2, True

# =============== 5️⃣ DISCOVER CCPD IMAGES ====================
def prepare_dataset():
    if not extract_ccpd_archive(CCPD_ARCHIVE_PATH, CCPD_EXTRACT_DIR):
        print("⚠️ Skipping dataset preparation due to missing/failed archive.")
        return False

    print("🔍 Discovering images...")
    base_path = Path(CCPD_BASE_DIR)
    all_imgs = sorted(base_path.rglob("*.jpg"))
    if not all_imgs:
        print("❌ No .jpg images found.")
        return False

    if USE_SUBSET:
        random.shuffle(all_imgs)
        all_imgs = all_imgs[:MAX_IMAGES]
        print(f"✂ Using subset of {len(all_imgs)} images.")

    val_count = int(len(all_imgs) * VAL_RATIO)
    val_imgs = all_imgs[:val_count]
    train_imgs = all_imgs[val_count:]

    def convert(split_imgs, split_name):
        if split_name == "train":
            img_out, lbl_out = YOLO_IMAGES_TRAIN, YOLO_LABELS_TRAIN
        else:
            img_out, lbl_out = YOLO_IMAGES_VAL, YOLO_LABELS_VAL
        
        count = 0
        for img_path in tqdm(split_imgs, desc=f"Converting {split_name}"):
            fname = img_path.name
            dst_img = os.path.join(img_out, fname)
            if not os.path.exists(dst_img):
                shutil.copy(str(img_path), dst_img)
            
            img = cv2.imread(str(img_path))
            if img is None: continue
            
            x1, y1, x2, y2, ok = get_ccpd_bbox(fname, img)
            if not ok: continue
            
            h, w = img.shape[:2]
            bw, bh = x2 - x1, y2 - y1
            x_c = (x1 + bw / 2) / w
            y_c = (y1 + bh / 2) / h
            w_n = bw / w
            h_n = bh / h
            
            label_path = os.path.join(lbl_out, os.path.splitext(fname)[0] + ".txt")
            with open(label_path, "w") as f:
                f.write(f"0 {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}\n")
            count += 1
        return count

    print("Converting train...")
    convert(train_imgs, "train")
    print("Converting val...")
    convert(val_imgs, "val")
    
    with open(YOLO_DATA_YAML, "w") as f:
        f.write(f"path: {YOLO_DATASET_DIR}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n")
        f.write("  0: license_plate\n")
    
    return True

# ================== 9️⃣ TRAIN YOLOv8 ===================
def train_model():
    if os.path.exists(YOLO_TRAINED):
        print(f"✅ Model already exists at {YOLO_TRAINED}, skipping training.")
        return

    print("🚀 Starting training...")
    model = YOLO(YOLO_PRETRAINED)
    model.train(
        data=YOLO_DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project=BASE_DIR,
        name=YOLO_RUN_NAME,
        exist_ok=True
    )
    
    weights_dir = os.path.join(BASE_DIR, YOLO_RUN_NAME, "weights")
    best_ckpt = os.path.join(weights_dir, "best.pt")
    if os.path.exists(best_ckpt):
        shutil.copy(best_ckpt, YOLO_TRAINED)
        print(f"✅ Saved best model to {YOLO_TRAINED}")

# ================== 🔟 ALPR PIPELINE ===================
class ALPRPipeline:
    def __init__(self, model_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🎯 ALPR Pipeline Device: {self.device}")
        self.detector = YOLO(model_path)
        print("📝 Initializing EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=(self.device == "cuda"))

    def run_video(self, source, output_path):
        if not os.path.exists(source):
            print(f"❌ Video not found: {source}")
            # Try downloading sample
            print("⬇️ Downloading sample video...")
            try:
                url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4"
                r = requests.get(url, stream=True)
                with open(source, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1024):
                        if chunk: f.write(chunk)
                print("✅ Downloaded sample video.")
            except Exception as e:
                print(f"❌ Failed to download video: {e}")
                return []

        cap = cv2.VideoCapture(source)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        
        records = []
        frame_id = 0
        
        print("🚗 Processing video...")
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_id += 1
            
            results = self.detector.predict(frame, conf=0.25, verbose=False, device=self.device)
            annotated = frame.copy()
            
            if results:
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        # Crop plate
                        plate_crop = frame[y1:y2, x1:x2]
                        if plate_crop.size == 0: continue
                        
                        # OCR
                        try:
                            ocr_res = self.reader.readtext(plate_crop)
                            text = ""
                            if ocr_res:
                                # Get best confidence
                                best = max(ocr_res, key=lambda x: x[2])
                                text = best[1].upper().replace(" ", "")
                        except Exception as e:
                            print(f"OCR Error: {e}")
                            text = "ERROR"
                        
                        # Unlicensed logic
                        status = "VALID"
                        color = (0, 255, 0) # Green
                        if text:
                            if text.startswith(BLACKLIST_PREFIXES):
                                status = "UNLICENSED"
                                color = (0, 0, 255) # Red
                        else:
                            text = "Unknown"
                        
                        # Draw
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(annotated, f"{text} ({status})", (x1, y1-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
                        records.append({
                            "frame": frame_id,
                            "plate": text,
                            "status": status,
                            "bbox": (x1, y1, x2, y2)
                        })
            
            writer.write(annotated)
            if frame_id % 50 == 0:
                print(f"Processed {frame_id} frames")
                
        cap.release()
        writer.release()
        return records

def generate_pdf(records, output_path):
    c = canvas.Canvas(output_path, pagesize=letter)
    width, height = letter
    
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "ALPR Report")
    
    c.setFont("Helvetica", 12)
    total_frames = records[-1]['frame'] if records else 0
    total_detections = len(records)
    unique_plates = len(set(r['plate'] for r in records))
    unlicensed_count = len([r for r in records if r['status'] == "UNLICENSED"])
    
    y = height - 80
    c.drawString(50, y, f"Total Frames Processed: {total_frames}")
    y -= 20
    c.drawString(50, y, f"Total Detections: {total_detections}")
    y -= 20
    c.drawString(50, y, f"Unique Plates: {unique_plates}")
    y -= 20
    c.drawString(50, y, f"Unlicensed Plates Detected: {unlicensed_count}")
    
    y -= 40
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Sample Detections:")
    y -= 20
    c.setFont("Helvetica", 10)
    
    for i, r in enumerate(records[:20]): # Show first 20
        text = f"Frame {r['frame']}: {r['plate']} - {r['status']}"
        c.drawString(50, y, text)
        y -= 15
        if y < 50:
            c.showPage()
            y = height - 50
            
    c.save()
    print(f"📄 PDF Report saved to {output_path}")

if __name__ == "__main__":
    if prepare_dataset():
        train_model()
    
    pipeline = ALPRPipeline(YOLO_TRAINED)
    records = pipeline.run_video(INPUT_VIDEO, OUTPUT_VIDEO)
    generate_pdf(records, PDF_REPORT_PATH)
