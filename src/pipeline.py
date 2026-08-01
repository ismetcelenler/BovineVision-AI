"""
BovineVision-AI — Ana Pipeline (Versiyon 1.0)

Tüm modülleri (ROI Maskeleme, YOLO, Re-ID, Tracker, Analytics) birleştirir.
`data/raw_videos` klasöründeki tüm videoları sırayla işler ve saatlik JSON logları üretir.
"""

import sys
import os
import cv2
import time
from pathlib import Path
import numpy as np
from datetime import datetime, timedelta
from loguru import logger

# Proje kök dizinini Python path'ine ekle (src importlarının çalışması için)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Kendi modüllerimiz
from src.stage1_roi.masking import load_roi_config, create_paddock_mask, apply_mask, clear_polygon_cache
from src.stage2_detection.detector import CowDetector
from src.stage2_detection.filter import filter_detections
from src.stage3_tracking.tracker import Tracker
from src.stage3_tracking.cutie_tracker import CutieTracker
from src.stage4_analytics.posture_analysis import PostureAnalyzer
from src.stage4_analytics.spatial_analysis import analyze_behavior
from src.stage4_analytics.data_logger import DataLogger

def parse_video_start_time(filepath: Path) -> datetime:
    """
    Hikvision iVMS video dosya adından başlangıç zamanını çeker.
    Örnek: Dam-1_Çiftlik_20260502022024_20260502043647_7372896.mp4
    Dönen: 2026-05-02 02:20:24
    """
    try:
        # Dosya adını "_" ile parçala
        parts = filepath.stem.split("_")
        # Beklenen yapıya göre 3. parça (index 2) başlangıç zamanıdır
        # Eğer klasör yapısı farklıysa, regex ile de aranabilir ama şimdilik pozisyonel
        for part in parts:
            if len(part) == 14 and part.isdigit(): # YYYYMMDDHHMMSS
                return datetime.strptime(part, "%Y%m%d%H%M%S")
    except Exception as e:
        logger.warning(f"Dosya adından zaman okunamadı ({filepath.name}): {e}")
        
    # Bulunamazsa videonun değiştirilme tarihini veya şu anı dön
    logger.warning("Videonun başlangıç zamanı olarak şu an kabul ediliyor.")
    return datetime.now()

def process_video(video_path: Path, config_path: str = "config/roi_config.json", process_fps: int = 0):
    """
    Tek bir videoyu baştan sona işler.
    
    Args:
        video_path: İşlenecek videonun yolu.
        config_path: ROI konfigürasyon dosyasının yolu.
        process_fps: Saniyede kaç kare işleneceği (0 ise videonun orijinal FPS'inde çalışır).
    """
    logger.info(f"\n>>> VİDEO İŞLENİYOR: {video_path.name}")
    
    # Kamera tipine göre otomatik config seçimi
    if "IPdome02" in video_path.name or "IPdome_02" in video_path.name:
        config_path = "config/ipdome02_slots.json"
        
    # --- 1. Başlangıç Ayarları ---
    if not os.path.exists(config_path):
        logger.error(f"Config dosyası bulunamadı: {config_path}")
        logger.warning("Bu kamera için GUI ile ROI/Tripwire çizmelisin!")
        return False
        
    roi_config = load_roi_config(config_path)
    clear_polygon_cache()
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f"Video açılamadı: {video_path}")
        return
        
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if video_fps <= 0:
        video_fps = 25 # Fallback
        
    # Her kaçıncı kareyi alacağımızı hesapla
    if process_fps <= 0:
        process_fps = video_fps
    frame_interval = max(1, int(video_fps / process_fps))
    
    # Videonun gerçek zamanını hesapla
    current_time = parse_video_start_time(video_path)
    current_hour = current_time.hour
    
    # --- 2. Modülleri Yükle ---
    mask = create_paddock_mask((frame_height, frame_width, 3), roi_config)
    detector = CowDetector(model_path="yoloe-26-seg.pt", conf_thresh=0.45)
    reid_tracker = Tracker(siamese_model_path="data/models/reid_siamese/weights/best_siamese.pt", max_distance=600.0, max_lost_frames=30)
    cutie_tracker = CutieTracker(max_internal_size=480)
    posture_analyzer = PostureAnalyzer()
    logger_obj = DataLogger(camera_id=roi_config.get("camera_id", "Dam-1"))
    
    logger.info(f"Video FPS: {video_fps:.2f} | Hedef İşleme: {process_fps} FPS (Her {frame_interval}. kare)")
    logger.info(f"Videonun Başlangıç Zamanı: {current_time}")
    
    frame_count = 0
    processed_count = 0
    start_cpu_time = time.time()
    
    cv2.namedWindow("BovineVision-AI | Pipeline", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("BovineVision-AI | Pipeline", 1280, 720)
    
    # --- 3. Ana Döngü ---
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Sadece belirlenen aralıktaki kareleri işle (FPS düşürme)
        if frame_count % frame_interval != 0:
            continue
            
        processed_count += 1
        
        # Gerçek zamanı güncelle
        seconds_passed = frame_count / video_fps
        current_frame_time = current_time + timedelta(seconds=seconds_passed)
        
        # Saat değiştiyse JSON'ı kaydet ve yeni saate geç
        if current_frame_time.hour != current_hour:
            interval_start = current_frame_time.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
            logger_obj.save_hourly_json(interval_start, current_frame_time)
            current_hour = current_frame_time.hour
            
        # --- AŞAMA 1: Maskeleme ---
        masked_frame = apply_mask(frame, mask)
        
        # --- AŞAMA 2 & 3: Tespit, Re-ID ve Cutie Takibi ---
        if not cutie_tracker.is_initialized:
            # Sadece Cutie başlatılana kadar YOLO ve Siamese Re-ID çalışır
            raw_detections = detector.detect(masked_frame)
            detections = filter_detections(raw_detections)
            
            if detections:
                tracked_detections = reid_tracker.update(frame, detections)
                if tracked_detections:
                    logger.info("YOLO tespitleri ve Re-ID tamamlandı. Cutie başlatılıyor...")
                    cutie_tracker.initialize(frame, tracked_detections)
            else:
                tracked_detections = reid_tracker.update(frame, [])
        else:
            # Cutie başlatıldıktan sonra YOLO tamamen devre dışı bırakılır (SOTA Tracking)
            tracked_detections = cutie_tracker.track(frame)
            
            # Eğer tüm inekler bir nedenden (kameranın kapanması vb) kaybolursa yeniden başlat
            if not tracked_detections:
                logger.warning("Cutie tüm inekleri kaybetti, YOLO yeniden başlatılıyor.")
                cutie_tracker.is_initialized = False
            
        # --- AŞAMA 4: Analitik ve Kayıt ---
        display_img = frame.copy()
        
        for det in tracked_detections:
            cow_id = det["id"]
            x1, y1, x2, y2 = det["bbox"]
            
            # Posture tahmini için inek görselini kırp
            h, w = frame.shape[:2]
            cx1, cx2 = max(0, x1), min(w, x2)
            cy1, cy2 = max(0, y1), min(h, y2)
            
            if cx2 > cx1 and cy2 > cy1:
                crop = frame[cy1:cy2, cx1:cx2]
                is_lying = posture_analyzer.is_lying_down(
                    crop=crop, 
                    cow_id=cow_id, 
                    frame_count=frame_count, 
                    fallback_aspect_ratio=det.get("aspect_ratio", 0)
                )
            else:
                is_lying = False
                
            behavior = analyze_behavior(det, roi_config, is_lying)
            
            # Bu kare 1 / process_fps saniyeyi temsil eder (Örn: process_fps=1 ise 1 saniye)
            represented_seconds = 1.0 / process_fps
            logger_obj.record_behavior(cow_id, behavior, seconds=represented_seconds)
            
            # Görselleştirme (Kutu ve Etiket)
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = det["centroid"]
            
            # Davranışa göre renk
            if behavior == "feeding":
                color = (0, 165, 255) # Turuncu
            elif behavior == "lying":
                color = (255, 0, 0)   # Mavi
            else:
                color = (0, 255, 0)   # Yeşil
                
            # Maskeyi çiz (SAM3 Stili Pikselleri Boyama) - Hızlandırıldı (ROI bazlı)
            mask = det.get("mask")
            if mask is not None:
                x1_m, y1_m, x2_m, y2_m = max(0, x1), max(0, y1), min(display_img.shape[1], x2), min(display_img.shape[0], y2)
                
                if x2_m > x1_m and y2_m > y1_m:
                    box_mask = (mask[y1_m:y2_m, x1_m:x2_m] > 0)
                    roi = display_img[y1_m:y2_m, x1_m:x2_m]
                    
                    colored_roi = roi.astype(np.float32)
                    colored_roi[box_mask] = colored_roi[box_mask] * 0.5 + np.array(color, dtype=np.float32) * 0.5
                    display_img[y1_m:y2_m, x1_m:x2_m] = colored_roi.astype(np.uint8)
                    
                    # Kontur çizimi de sadece ROI içinde yapılsın
                    mask_uint8 = (box_mask).astype(np.uint8) * 255
                    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(roi, contours, -1, color, 2)
            else:
                # Eğer bir nedenden maske yoksa (sadece kutu varsa) eski usül kutu çiz
                cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
                
            cv2.circle(display_img, (cx, cy), 6, color, -1)
            
            label = f"ID:{cow_id} | {behavior.upper()}"
            cv2.putText(display_img, label, (cx - 30, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
        cv2.putText(display_img, f"Zaman: {current_frame_time.strftime('%Y-%m-%d %H:%M:%S')}", 
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(display_img, f"İslenen Kare: {processed_count}", 
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(display_img, "[M]: YOLO Taramasini Tetikle (Kayıp Inekler Icin)", 
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(display_img, "[N]: Sonraki Video | [F]: 5 Dk Ileri Sar | [Q]/[ESC]: Kapat", 
                    (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow("BovineVision-AI | Pipeline", display_img)
        
        # Çıkış ve Geçiş kontrolü
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            logger.warning("Kullanıcı işlemi iptal etti.")
            cap.release()
            cv2.destroyAllWindows()
            return False # Programı tamamen durdur
        elif key == ord('n'):
            logger.info("Kullanıcı 'n' tuşuna bastı, sonraki videoya geçiliyor...")
            break # Sadece bu döngüyü kır, sonraki videoya geç
        elif key == ord('f'):
            logger.info("5 dakika ileri sarılıyor...")
            skip_frames = int(5 * 60 * video_fps)
            frame_count += skip_frames
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
        elif key == ord('m'):
            logger.info("M tuşuna basıldı: Kayıp inekleri bulmak için YOLO yeniden tetikleniyor...")
            cutie_tracker.is_initialized = False
            
    cap.release()
    cv2.destroyAllWindows()
    
    # Video bitince elde kalan son veriyi kaydet (Tam saat dolmamış olsa bile)
    if logger_obj.current_stats:
        interval_start = current_frame_time.replace(minute=0, second=0, microsecond=0)
        logger_obj.save_hourly_json(interval_start, current_frame_time)
        
    elapsed = time.time() - start_cpu_time
    logger.success(f"Video tamamlandı. İşlenen toplam kare: {processed_count}. Süre: {elapsed:.2f} saniye.")
    return True # Sonraki videoya geç

def main():
    logger.info("=" * 60)
    logger.info("BovineVision-AI — ANA PİPELİNE BAŞLATILIYOR")
    logger.info("=" * 60)
    
    raw_videos_dir = Path("data/raw_videos")
    if not raw_videos_dir.exists():
        logger.error(f"Klasör bulunamadı: {raw_videos_dir}")
        sys.exit(1)
        
    # Klasör içindeki tüm mp4 ve avi dosyalarını bul (alt klasörler dahil)
    video_files = list(raw_videos_dir.rglob("*.mp4")) + list(raw_videos_dir.rglob("*.avi"))
    
    if not video_files:
        logger.error(f"'{raw_videos_dir}' içinde hiç video bulunamadı!")
        sys.exit(1)
        
    logger.info(f"Toplam {len(video_files)} adet video bulundu. Sırayla işlenecek...")
    
    for video_file in video_files:
        should_continue = process_video(video_file)
        if not should_continue:
            logger.warning("Pipeline kullanıcı tarafından durduruldu!")
            break
            
    logger.success("\nTÜM VİDEOLARIN İŞLENMESİ TAMAMLANDI!")

if __name__ == "__main__":
    main()
