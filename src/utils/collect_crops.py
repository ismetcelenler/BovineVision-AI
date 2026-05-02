"""
BovineVision-AI — Veri Toplama V2 (Posture Model için)

Videolardaki inekleri tespit edip kırpar. Özellikleri:
- Videolar arası eşit kota dağıtımı yapar (örn: 5 video için her birinden 60 crop).
- Videonun başından sonuna kadar eşit aralıklarla zıplayarak benzer kareleri önler.
- Sadece Paddock_ROI (Padok Alanı) içindeki inekleri kırpar.
"""

import sys
import os
import cv2
from pathlib import Path
from loguru import logger

# Proje kökünü ekle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.stage1_roi.masking import load_roi_config, create_paddock_mask, apply_mask, clear_polygon_cache
from src.stage2_detection.detector import CowDetector
from src.stage2_detection.filter import filter_detections

def main():
    logger.info("=" * 60)
    logger.info("İnek Kırpma Aracı V2 (Gelişmiş Dağılım ve Maskeleme)")
    logger.info("=" * 60)
    
    raw_videos_dir = Path("data/raw_videos")
    output_dir = Path("data/dataset_posture/unlabeled")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_files = list(raw_videos_dir.rglob("*.mp4")) + list(raw_videos_dir.rglob("*.avi"))
    
    if not video_files:
        logger.error("Raw video bulunamadı!")
        sys.exit(1)
        
    num_videos = len(video_files)
    target_total_crops = 300
    crops_per_video = target_total_crops // num_videos
    
    logger.info(f"Toplam Video: {num_videos}")
    logger.info(f"Hedef Crop: {target_total_crops} (Video başına yaklaşık {crops_per_video} adet)")
    
    # YOLO ve Maske Yükle
    detector = CowDetector(model_path="yolo11m.pt", conf_thresh=0.45)
    config_path = os.path.join("config", "roi_config.json")
    
    if not os.path.exists(config_path):
        logger.error("roi_config.json bulunamadı. Lütfen önce roi_selector.py çalıştırın.")
        sys.exit(1)
        
    roi_config = load_roi_config(config_path)
    clear_polygon_cache()
    mask = None # İlk videodan frame alınca oluşturacağız
    
    global_crop_count = 0
    
    for video_path in video_files:
        logger.info(f"Taranıyor: {video_path.name}")
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            logger.warning(f"Video açılamadı atlanıyor: {video_path.name}")
            continue
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 90000 # Fallback 1 saat
            
        # Ortalama bir karede 3-4 inek olabilir. 
        # Video başına 60 crop istiyorsak, yaklaşık 15 kareye baksak yeterli.
        # Videoyu baştan sona 15 eşit parçaya bölelim.
        frames_to_sample = max(10, crops_per_video // 3)
        frame_interval = max(1, total_frames // frames_to_sample)
        
        video_crop_count = 0
        frame_idx = 0
        
        while cap.isOpened() and video_crop_count < crops_per_video:
            # Gerekli kareye atla (zamandan tasarruf ve çeşitlilik)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                break
                
            frame_idx += frame_interval
            
            # Maskeyi sadece bir kez oluştur
            if mask is None:
                h, w = frame.shape[:2]
                mask = create_paddock_mask((h, w, 3), roi_config)
                
            # SADECE Paddock içini gör (Dışarıdaki inekleri kırpmaz)
            masked_frame = apply_mask(frame, mask)
            
            # Tespit Yap
            raw_detections = detector.detect(masked_frame)
            detections = filter_detections(raw_detections)
            
            for det in detections:
                if video_crop_count >= crops_per_video:
                    break
                    
                x1, y1, x2, y2 = det["bbox"]
                
                # Sınır kontrolü
                h, w = frame.shape[:2]
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                
                if x2 > x1 + 50 and y2 > y1 + 50: # Çok küçük değilse
                    # Orijinal (maskesiz) fotoğraftan kırp ki model daha doğal öğrensin
                    # Ama tespiti maskeliden yaptık, yani inek kesin padokun içinde!
                    crop = frame[y1:y2, x1:x2]
                    
                    filename = output_dir / f"cow_{global_crop_count:04d}.jpg"
                    cv2.imwrite(str(filename), crop)
                    
                    global_crop_count += 1
                    video_crop_count += 1
                    
        cap.release()
        logger.info(f"  -> Bu videodan {video_crop_count} adet inek çıkarıldı.")
        
    logger.success(f"\nİşlem tamamlandı! Toplam {global_crop_count} adet KARIŞIK ve PADOK İÇİ inek fotoğrafı alındı.")
    logger.info(f"Lütfen '{output_dir}' klasörünü inceleyip etiketleyin.")

if __name__ == "__main__":
    main()
