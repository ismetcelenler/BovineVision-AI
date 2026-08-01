import cv2
import os
import json
import numpy as np
from pathlib import Path
from loguru import logger
from ultralytics import YOLO

def load_tripwire(config_path="config/ipdome02_slots.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f).get("tripwire", None)

def get_line_y(x, p1, p2):
    if p2[0] - p1[0] != 0:
        m = (p2[1] - p1[1]) / (p2[0] - p1[0])
        return p1[1] + m * (x - p1[0])
    return p1[1]

def auto_annotate():
    images_dir = Path("data/dataset_head/images/train")
    labels_dir = Path("data/dataset_head/labels/train")
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    tripwire = load_tripwire()
    if not tripwire or len(tripwire) != 2:
        logger.error("Tripwire bulunamadı!")
        return
        
    p1, p2 = tripwire
    model = YOLO("yolo11m.pt")
    
    images = list(images_dir.glob("*.jpg"))
    if not images:
        logger.error("Klasörde fotoğraf yok. Önce extract_frames.py çalıştırın.")
        return
        
    logger.info(f"{len(images)} fotoğraf için otomatik kafa etiketleme (Auto-Annotation) başlatılıyor...")
    
    saved_labels = 0
    for img_path in images:
        # Türkçe karakter (Çiftlik) içeren dosya adları için imdecode
        with open(img_path, "rb") as f:
            chunk = f.read()
        chunk_arr = np.frombuffer(chunk, dtype=np.uint8)
        img = cv2.imdecode(chunk_arr, cv2.IMREAD_COLOR)
        
        if img is None: continue
        
        h_img, w_img = img.shape[:2]
        results = model(img, classes=[19], verbose=False) # Sadece inek (COCO class 19)
        
        label_lines = []
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cx = (x1 + x2) / 2
            
            line_y = get_line_y(cx, p1, p2)
            
            # Eğer inek çizginin aşağısına indiyse (Yem yiyorsa)
            if y2 > line_y:
                # Kafa Kutusu: Çizginin biraz üstünden başlasın, en alta kadar gitsin.
                # Genişliği de standart kutunun genişliği olsun.
                head_x1 = x1
                head_y1 = line_y - 20 # Boyun payı
                head_x2 = x2
                head_y2 = y2
                
                # Sınırları kontrol et
                head_x1 = max(0, head_x1)
                head_y1 = max(0, head_y1)
                head_x2 = min(w_img, head_x2)
                head_y2 = min(h_img, head_y2)
                
                # Kutu çok darsa atla (Hatalı detection olabilir)
                if head_x2 - head_x1 < 20 or head_y2 - head_y1 < 20:
                    continue
                    
                # YOLO Formatına Çevir: (class, x_center, y_center, width, height) normalize edilmiş
                hcx = (head_x1 + head_x2) / 2.0 / w_img
                hcy = (head_y1 + head_y2) / 2.0 / h_img
                hw = (head_x2 - head_x1) / w_img
                hh = (head_y2 - head_y1) / h_img
                
                label_lines.append(f"0 {hcx:.6f} {hcy:.6f} {hw:.6f} {hh:.6f}\n")
                
        # Sadece kafası görünen inek olan kareleri kaydet
        if label_lines:
            label_file = labels_dir / f"{img_path.stem}.txt"
            with open(label_file, "w") as f:
                f.writelines(label_lines)
            saved_labels += 1
            
    logger.success(f"İşlem bitti! {saved_labels}/{len(images)} fotoğrafta kafa bulundu ve otomatik etiketlendi.")
    logger.info("Bu etiketlerle hemen eğitime başlayabiliriz!")

if __name__ == "__main__":
    auto_annotate()
