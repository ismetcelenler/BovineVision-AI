"""
BovineVision-AI — Stage 2 Test (YOLO Nesne Tespiti)

Doğrulama adımları:
1. Paddock maskesi uygulanmış test videosu/görüntüsü üzerinde YOLO çalıştırılır.
2. Tespit edilen inekler ve "zemin (ayak) centroid"leri çizilir.
3. Çıktı data/logs/ altına kaydedilir.
4. Başarılı tespitler varsa [STAGE 2 OK] yazdırır.
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path
from loguru import logger

# Proje kökünü Python path'ine ekle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.stage1_roi.masking import load_roi_config, create_paddock_mask, apply_mask
from src.stage2_detection.detector import CowDetector
from src.stage2_detection.filter import filter_detections

def draw_detections(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Görüntü üzerine tespit kutularını ve merkez noktaları çizer."""
    out_img = image.copy()
    
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        cx, cy = det["centroid"]
        conf = det["confidence"]
        
        # Bounding box
        cv2.rectangle(out_img, (x1, y1), (x2, y2), (0, 255, 255), 2)
        
        # Ayak / Zemin noktası
        cv2.circle(out_img, (cx, cy), 8, (0, 0, 255), -1)
        cv2.circle(out_img, (cx, cy), 4, (255, 255, 255), -1)
        
        # Etiket
        label = f"Cow {i+1} [{conf:.2f}]"
        cv2.putText(out_img, label, (x1, max(20, y1 - 10)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
    return out_img

def main():
    logger.info("=" * 60)
    logger.info("BovineVision-AI — AŞAMA 2 TESTİ BAŞLIYOR")
    logger.info("=" * 60)

    # --- Ön koşullar ---
    config_path = os.path.join("config", "roi_config.json")
    # Referans görselini kullanarak test yapalım (videodan çıkardığımız aydınlık kare)
    test_image_path = os.path.join("assets", "cam1_reference.jpg")
    output_dir = Path("data/logs")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(config_path):
        logger.error("ROI config bulunamadı. Önce roi_selector.py çalıştırılmalı.")
        sys.exit(1)

    if not os.path.exists(test_image_path):
        logger.error(f"Test görüntüsü bulunamadı: {test_image_path}")
        sys.exit(1)

    # --- Aşama 1: Maskeleme ---
    logger.info("Maskeleme yapılıyor...")
    image = cv2.imread(test_image_path)
    roi_config = load_roi_config(config_path)
    mask = create_paddock_mask(image.shape, roi_config)
    masked_image = apply_mask(image, mask)
    
    # --- Aşama 2: YOLO ---
    logger.info("YOLO ile tespit başlatılıyor...")
    detector = CowDetector(model_path="yolo11m.pt", conf_thresh=0.45)
    
    raw_detections = detector.detect(masked_image)
    logger.info(f"Ham tespit sayısı: {len(raw_detections)}")
    
    detections = filter_detections(raw_detections)
    logger.info(f"Filtrelenmiş inek sayısı: {len(detections)}")
    
    # --- Sonuçları Çiz ve Kaydet ---
    out_image = draw_detections(masked_image, detections)
    out_path = str(output_dir / "stage2_detection_output.jpg")
    cv2.imwrite(out_path, out_image)
    logger.success(f"Tespit sonucu kaydedildi: {out_path}")
    
    # --- Değerlendirme ---
    logger.info("\n" + "=" * 60)
    if len(detections) > 0:
        logger.success(f"[STAGE 2 OK] — Başarıyla {len(detections)} adet inek tespit edildi!")
    else:
        logger.warning("[STAGE 2 FAILED?] — Hiç inek bulunamadı. Threshold veya ROI kontrol edilmeli.")

if __name__ == "__main__":
    main()
