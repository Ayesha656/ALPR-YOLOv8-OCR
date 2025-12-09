"""
Quick ALPR Pipeline - Skips training, uses pre-trained YOLOv8n for detection
This script will complete much faster and demonstrates the full pipeline
"""
import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from ultralytics import YOLO
import easyocr
import requests
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors as reportlab_colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from datetime import datetime

# Configuration
BASE_DIR = os.path.abspath(".")
OUTPUT_VIDEO = os.path.join(BASE_DIR, "alpr_output.mp4")
OUTPUT_CSV = os.path.join(BASE_DIR, "detections.csv")
PDF_REPORT = os.path.join(BASE_DIR, "alpr_report.pdf")
INPUT_VIDEO = os.path.join(BASE_DIR, "sample_traffic.mp4")
BLACKLIST_PREFIXES = ('A', 'M', 'N')  # Unlicensed plate prefixes

# Download sample video if needed
def download_sample_video():
    """Download a sample traffic video"""
    if os.path.exists(INPUT_VIDEO):
        print(f"✅ Video already exists: {INPUT_VIDEO}")
        return True
    
    print("⬇️ Downloading sample traffic video...")
    # Use a direct video URL
    video_url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4"
    
    try:
        response = requests.get(video_url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        with open(INPUT_VIDEO, 'wb') as f:
            if total_size:
                pbar = tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading")
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
                pbar.close()
            else:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        
        print(f"✅ Downloaded video to {INPUT_VIDEO}")
        return True
    except Exception as e:
        print(f"❌ Failed to download video: {e}")
        # Create a dummy video for testing
        create_dummy_video()
        return False

def create_dummy_video():
    """Create a simple test video with rectangles"""
    print("📹 Creating dummy test video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(INPUT_VIDEO, fourcc, 30.0, (640, 480))
    
    for i in range(90):  # 3 seconds at 30fps
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Draw some rectangles to simulate vehicles
        cv2.rectangle(frame, (100, 200), (200, 250), (255, 255, 255), 2)
        cv2.rectangle(frame, (300, 150), (400, 200), (255, 255, 255), 2)
        out.write(frame)
    
    out.release()
    print(f"✅ Created dummy video: {INPUT_VIDEO}")

class ALPRPipeline:
    """License Plate Detection & Recognition Pipeline"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🎯 ALPR Pipeline Device: {self.device}")
        
        # Load YOLOv8 nano model - will use for generic object detection
        print("📦 Loading YOLOv8n model...")
        self.detector = YOLO("yolov8n.pt")
        
        # Initialize EasyOCR
        print("📝 Initializing EasyOCR (this may take a minute)...")
        try:
            self.reader = easyocr.Reader(['en'], gpu=(self.device == "cuda"), verbose=False)
            print("✅ OCR initialized")
        except Exception as e:
            print(f"⚠️ OCR initialization warning: {e}")
            self.reader = None
    
    def detect_plates(self, frame, conf_threshold=0.3):
        """Detect potential license plate regions using YOLOv8"""
        # Run detection
        results = self.detector.predict(frame, conf=conf_threshold, verbose=False, device=self.device)
        
        plates = []
        if results:
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get class
                        cls = int(box.cls[0])
                        class_name = self.detector.names[cls]
                        
                        # Filter for car-related objects (we'll look for plates on cars)
                        # Class 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
                        if cls in [2, 3, 5, 7]:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            
                            # Estimate plate region (bottom 20% of vehicle)
                            h = y2 - y1
                            plate_y1 = int(y2 - h * 0.3)
                            plate_y2 = y2
                            
                            # Plate width typically 60% of vehicle width
                            w = x2 - x1
                            margin = int(w * 0.2)
                            plate_x1 = max(0, x1 + margin)
                            plate_x2 = min(frame.shape[1], x2 - margin)
                            
                            plates.append({
                                'bbox': (plate_x1, plate_y1, plate_x2, plate_y2),
                                'vehicle_class': class_name,
                                'confidence': float(box.conf[0])
                            })
        
        return plates
    
    def recognize_text(self, plate_crop):
        """Recognize text from plate crop using OCR"""
        if self.reader is None or plate_crop.size == 0:
            return "UNKNOWN"
        
        try:
            # Preprocess image
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            
            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            # OCR
            results = self.reader.readtext(thresh, detail=1)
            
            if results:
                # Get the text with highest confidence
                best_result = max(results, key=lambda x: x[2])
                text = best_result[1].upper()
                # Clean text - remove spaces and special chars
                text = ''.join(c for c in text if c.isalnum())
                return text if text else "UNKNOWN"
            else:
                return "UNKNOWN"
        except Exception as e:
            print(f"OCR Error: {e}")
            return "ERROR"
    
    def is_unlicensed(self, plate_text):
        """Check if plate is unlicensed based on prefix rules"""
        if not plate_text or plate_text in ["UNKNOWN", "ERROR"]:
            return False
        return plate_text[0] in BLACKLIST_PREFIXES
    
    def process_video(self, video_path, output_path):
        """Process video and detect/recognize plates"""
        if not os.path.exists(video_path):
            print(f"❌ Video not found: {video_path}")
            return []
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_path}")
            return []
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n🎬 Video Info:")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Total Frames: {total_frames}")
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        detections = []
        frame_count = 0
        detection_count = 0
        
        print("\n🚗 Processing video...")
        pbar = tqdm(total=total_frames, desc="Processing frames")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            pbar.update(1)
            
            # Detect plates every frame
            plates = self.detect_plates(frame)
            
            # Process each detected plate
            for plate_info in plates:
                x1, y1, x2, y2 = plate_info['bbox']
                
                # Ensure valid crop
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                
                if x2 <= x1 or y2 <= y1:
                    continue
                
                # Crop plate region
                plate_crop = frame[y1:y2, x1:x2]
                
                # Recognize text
                plate_text = self.recognize_text(plate_crop)
                
                # Check if unlicensed
                is_unlicensed = self.is_unlicensed(plate_text)
                status = "UNLICENSED" if is_unlicensed else "VALID"
                
                # Choose color based on status
                color = (0, 0, 255) if is_unlicensed else (0, 255, 0)  # Red or Green
                
                # Draw on frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Add label
                label = f"{plate_text} [{status}]"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Record detection
                detections.append({
                    'frame': frame_count,
                    'plate_text': plate_text,
                    'status': status,
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2,
                    'vehicle_class': plate_info['vehicle_class'],
                    'confidence': plate_info['confidence']
                })
                detection_count += 1
            
            # Write annotated frame
            out.write(frame)
        
        pbar.close()
        cap.release()
        out.release()
        
        print(f"\n✅ Video processing complete!")
        print(f"   Total frames: {frame_count}")
        print(f"   Total detections: {detection_count}")
        print(f"   Output: {output_path}")
        
        return detections

def generate_csv(detections, output_path):
    """Generate CSV from detections"""
    if not detections:
        print("⚠️ No detections to save to CSV")
        return
    
    df = pd.DataFrame(detections)
    df.to_csv(output_path, index=False)
    print(f"📊 CSV saved: {output_path}")
    print(f"   Rows: {len(df)}")

def generate_pdf_report(detections, output_path, video_info):
    """Generate PDF report with detection statistics"""
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=reportlab_colors.HexColor('#1f4788'),
        spaceAfter=30,
        alignment=1  # Center
    )
    story.append(Paragraph("ALPR Detection Report", title_style))
    story.append(Spacer(1, 0.2*inch))
    
    # Metadata
    meta_style = styles['Normal']
    story.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", meta_style))
    story.append(Paragraph(f"<b>Video:</b> {video_info['path']}", meta_style))
    story.append(Spacer(1, 0.3*inch))
    
    # Statistics
    total_frames = video_info['total_frames']
    total_detections = len(detections)
    unique_plates = len(set(d['plate_text'] for d in detections if d['plate_text'] not in ['UNKNOWN', 'ERROR']))
    unlicensed_count = len([d for d in detections if d['status'] == 'UNLICENSED'])
    
    # Stats table
    stats_data = [
        ['Metric', 'Value'],
        ['Total Frames Processed', str(total_frames)],
        ['Total Plates Detected', str(total_detections)],
        ['Unique Plates', str(unique_plates)],
        ['Unlicensed Plates (A/M/N prefix)', str(unlicensed_count)],
        ['Licensed Plates', str(total_detections - unlicensed_count)],
    ]
    
    stats_table = Table(stats_data, colWidths=[3*inch, 2*inch])
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), reportlab_colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), reportlab_colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), reportlab_colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, reportlab_colors.black)
    ]))
    
    story.append(Paragraph("<b>Detection Statistics:</b>", styles['Heading2']))
    story.append(Spacer(1, 0.1*inch))
    story.append(stats_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Sample detections
    story.append(Paragraph("<b>Sample Detections:</b>", styles['Heading2']))
    story.append(Spacer(1, 0.1*inch))
    
    sample_data = [['Frame', 'Plate Text', 'Status', 'Vehicle']]
    for d in detections[:20]:  # First 20 detections
        sample_data.append([
            str(d['frame']),
            d['plate_text'],
            d['status'],
            d['vehicle_class']
        ])
    
    sample_table = Table(sample_data, colWidths=[1*inch, 2*inch, 1.5*inch, 1.5*inch])
    sample_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), reportlab_colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), reportlab_colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), reportlab_colors.lightgrey),
        ('GRID', (0, 0), (-1, -1), 1, reportlab_colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
    ]))
    
    story.append(sample_table)
    
    # Build PDF
    doc.build(story)
    print(f"📄 PDF Report saved: {output_path}")

def main():
    print("=" * 60)
    print("🚀 Quick ALPR Pipeline - License Plate Detection & Recognition")
    print("=" * 60)
    
    # Step 1: Download/check video
    download_sample_video()
    
    # Step 2: Initialize pipeline
    pipeline = ALPRPipeline()
    
    # Step 3: Process video
    detections = pipeline.process_video(INPUT_VIDEO, OUTPUT_VIDEO)
    
    # Step 4: Generate CSV
    generate_csv(detections, OUTPUT_CSV)
    
    # Step 5: Generate PDF report
    video_info = {
        'path': INPUT_VIDEO,
        'total_frames': len(set(d['frame'] for d in detections)) if detections else 0
    }
    if detections:
        generate_pdf_report(detections, PDF_REPORT, video_info)
    
    print("\n" + "=" * 60)
    print("✅ ALPR Pipeline Complete!")
    print("=" * 60)
    print(f"📹 Output Video: {OUTPUT_VIDEO}")
    print(f"📊 CSV Data: {OUTPUT_CSV}")
    print(f"📄 PDF Report: {PDF_REPORT}")
    print("=" * 60)

if __name__ == "__main__":
    main()
