"""
BovineVision-AI — Stage 3 Test (Re-ID ve Takip)

Doğrulama adımları:
1. Stage 2'den inek tespitlerini alırız.
2. OSNet ile özellik çıkarırız.
3. Tracker'a göndeririz ve hepsine yeni ID (1,2,3,4) atanmasını bekleriz.
4. Aynı kareyi BİLEREK tracker'a 2. kez göndeririz.
5. Tracker'ın yeni inek yaratmak yerine mevcut ID'lerle EŞLEŞTİRMESİNİ (Similarity > 0.99) bekleriz.
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path
from loguru import logger

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.stage1_roi.masking import load_roi_config, create_paddock_mask, apply_mask
from src.stage2_detection.detector import CowDetector
from src.stage2_detection.filter import filter_detections
from src.stage3_tracking.reid_model import ReIDModel
from src.stage3_tracking.tracker import Tracker

def main():
    logger.info("=" * 60)
    logger.info("BovineVision-AI — AŞAMA 3 TESTİ BAŞLIYOR")
    logger.info("=" * 60)

    # --- Ön Koşullar ---
    config_path = os.path.join("config", "roi_config.json")
    test_image_path = os.path.join("assets", "cam1_reference.jpg")
    output_dir = Path("data/logs")

    image = cv2.imread(test_image_path)
    roi_config = load_roi_config(config_path)
    mask = create_paddock_mask(image.shape, roi_config)
    masked_image = apply_mask(image, mask)
    
    detector = CowDetector()
    raw_detections = detector.detect(masked_image)
    detections = filter_detections(raw_detections)
    
    if len(detections) == 0:
        logger.error("Stage 2 inek bulamadı, test yapılamaz.")
        sys.exit(1)

    # --- Aşama 3 Başlangıcı ---
    logger.info("\nRe-ID Modeli Yükleniyor (İlk kullanımda OSNet ağırlıkları indirilebilir)...")
    reid = ReIDModel(model_name="osnet_x1_0", device="cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu")
    tracker = Tracker(similarity_threshold=0.75, max_lost_frames=30)
    
    # 1. Tur: Özellik çıkarma ve ilk takip ataması
    logger.info("\n[TEST 3.1] Özellik Vektörleri Çıkarılıyor...")
    detections_with_features = reid.extract_features(image, detections)
    
    # İlk elemanın feature boyutuna bakalım
    feat_shape = detections_with_features[0]["feature"].shape
    logger.success(f"Feature vektör boyutu: {feat_shape} (Beklenen: (512,))")
    
    logger.info("\n[TEST 3.2] Tracker: 1. Kare (Yeni ID ataması)")
    # Not: sözlükler referans tipli olduğu için deepcopy kullanmamız lazım ki
    # aynı listeyi 2. kez gönderdiğimizde id'ler birbirine karışmasın
    import copy
    det_round1 = copy.deepcopy(detections_with_features)
    tracked_1 = tracker.update(det_round1)
    
    for det in tracked_1:
        logger.info(f"  Atanan ID: {det['id']} (Alan: {det['bbox_area']})")
        
    # 2. Tur: AYNI KAREYİ TEKRAR VER
    # Eğer sistem doğru çalışıyorsa, yeni ID atamayacak, mevcut ID'leri tanıyacak.
    logger.info("\n[TEST 3.3] Tracker: Aynı Kare Tekrar Gönderiliyor (Eşleşme Testi)")
    det_round2 = copy.deepcopy(detections_with_features)
    tracked_2 = tracker.update(det_round2)
    
    all_matched = True
    for det in tracked_2:
        logger.info(f"  Bulunan ID: {det['id']}")
        if det['id'] > 4: # Başta 4 inek vardı, yeni ID urettiyse takip koptu demektir
            all_matched = False
            
    # Görselleştirme
    out_img = image.copy()
    for det in tracked_2:
        x1, y1, x2, y2 = det["bbox"]
        label = f"ID: {det['id']}"
        cv2.rectangle(out_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(out_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        
    out_path = str(output_dir / "stage3_tracking_output.jpg")
    cv2.imwrite(out_path, out_img)
    logger.success(f"Takip sonucu kaydedildi: {out_path}")
    
    logger.info("\n" + "=" * 60)
    if all_matched:
        logger.success("[STAGE 3 OK] — Re-ID ve Takip sistemi mükemmel çalışıyor!")
    else:
        logger.error("[STAGE 3 FAILED] — Tracker aynı inekleri tanıyamadı ve yeni ID'ler üretti!")

if __name__ == "__main__":
    main()
