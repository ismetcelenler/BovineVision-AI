"""
BovineVision-AI — Stage 4 Test (Analitik ve Kayıt)

Doğrulama adımları:
1. Stage 3'e kadarki tüm süreç çalıştırılır.
2. Tracker'dan çıkan ID'li inekler için spatial_analysis yapılır.
3. Behavior sonuçları ekrana basılır.
4. Dummy olarak saniyeler ilerletilir ve DataLogger ile JSON dosyası oluşturulur.
"""

import sys
import os
import cv2
from datetime import datetime, timedelta
from loguru import logger

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.stage1_roi.masking import load_roi_config, create_paddock_mask, apply_mask, clear_polygon_cache
from src.stage2_detection.detector import CowDetector
from src.stage2_detection.filter import filter_detections
from src.stage3_tracking.reid_model import ReIDModel
from src.stage3_tracking.tracker import Tracker
from src.stage4_analytics.spatial_analysis import analyze_behavior
from src.stage4_analytics.data_logger import DataLogger

def main():
    logger.info("=" * 60)
    logger.info("BovineVision-AI — AŞAMA 4 TESTİ BAŞLIYOR")
    logger.info("=" * 60)

    config_path = os.path.join("config", "roi_config.json")
    test_image_path = os.path.join("assets", "cam1_reference.jpg")
    
    image = cv2.imread(test_image_path)
    roi_config = load_roi_config(config_path)
    clear_polygon_cache()
    
    # Stage 1
    mask = create_paddock_mask(image.shape, roi_config)
    masked_image = apply_mask(image, mask)
    
    # Stage 2
    detector = CowDetector()
    raw_detections = detector.detect(masked_image)
    detections = filter_detections(raw_detections)
    
    if not detections:
        logger.error("İnek bulunamadı, test iptal.")
        sys.exit(1)
        
    # Stage 3
    logger.info("Re-ID ve Takip çalıştırılıyor...")
    reid = ReIDModel(device="cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu")
    tracker = Tracker()
    
    detections = reid.extract_features(image, detections)
    tracked_detections = tracker.update(detections)
    
    # --- Aşama 4: Analiz ---
    logger.info("\n[TEST 4.1] Davranış Analizi (Spatial + Posture)")
    logger_obj = DataLogger()
    
    for det in tracked_detections:
        cow_id = det["id"]
        # Tespit kutusunun en-boy oranını test amacıyla manipüle edelim (örneğin ID 1 yatıyor olsun)
        if cow_id == 1:
            det["aspect_ratio"] = 2.5 # Yatma threshold'u 1.8'den büyük
            
        behavior = analyze_behavior(det, roi_config)
        logger.info(f"  İnek ID: {cow_id} | Oran: {det['aspect_ratio']:.2f} | Centroid: {det['centroid']} => Durum: {behavior.upper()}")
        
        # Varsayalım ki bu karede bu davranışı 5 dakika (300 saniye) boyunca yaptılar
        logger_obj.record_behavior(cow_id, behavior, seconds=300)
        
    # --- Aşama 4: Kayıt ---
    logger.info("\n[TEST 4.2] Veri Kaydı (JSON Logging)")
    now = datetime.now()
    start_of_hour = now.replace(minute=0, second=0, microsecond=0)
    
    json_path = logger_obj.save_hourly_json(interval_start=start_of_hour, interval_end=now)
    
    if os.path.exists(json_path):
        logger.success(f"[STAGE 4 OK] — Analitik testleri geçti ve JSON dosyası oluşturuldu! ({json_path})")
    else:
        logger.error("[STAGE 4 FAILED] — JSON dosyası oluşturulamadı.")

if __name__ == "__main__":
    main()
