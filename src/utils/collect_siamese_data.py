import sys
import os
import cv2
from pathlib import Path
from loguru import logger
from ultralytics import YOLO

def main():
    logger.info("BovineVision-AI | Siamese Veri Toplama Aracı (Yarı-Otomatik)")
    logger.info("Kullanım: 1, 2, 3, 4 tuşlarına basarak ineğin kimliğini seçin.")
    logger.info("Eğer fotoğraf net değilse veya inek yarım çıkmışsa 's' (Skip) veya 'Space' tuşuyla atlayın.")
    logger.info("Çıkmak için 'q' veya 'ESC' tuşuna basın.\n")
    
    # Hedef klasörler
    dataset_dir = Path("data/dataset_siamese")
    for i in range(1, 5):
        (dataset_dir / f"cow{i}").mkdir(parents=True, exist_ok=True)
        
    model = YOLO("yolo11m.pt")
    
    video_dir = Path("data/raw_videos")
    video_files = list(video_dir.rglob("*.mp4")) + list(video_dir.rglob("*.avi"))
    
    if not video_files:
        logger.error("data/raw_videos içinde video bulunamadı!")
        return
        
    # Her ineğin kaç fotoğrafı oldu?
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    
    # Mevcut fotoğrafları say
    for i in range(1, 5):
        counts[i] = len(list((dataset_dir / f"cow{i}").glob("*.jpg")))
        
    logger.info(f"Mevcut Veriler: İnek1:{counts[1]}, İnek2:{counts[2]}, İnek3:{counts[3]}, İnek4:{counts[4]}")
    logger.info("Hedefimiz her inek için en az 15-20 fotoğraf toplamak.\n")
    
    cv2.namedWindow("Siamese Etiketleme", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Siamese Etiketleme", 800, 800)
    
    global_img_count = sum(counts.values())
    
    for video_file in video_files:
        cap = cv2.VideoCapture(str(video_file))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0: fps = 25
        
        # Her 15 saniyede bir frame alalım ki aynı ineğin çok benzer pozu olmasın
        frame_skip = int(fps * 15) 
        
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue
                
            results = model(frame, verbose=False, conf=0.5, classes=[19]) # 19: cow in COCO
            
            if not results or not results[0].boxes:
                continue
                
            for box in results[0].boxes.xyxy:
                x1, y1, x2, y2 = map(int, box[:4])
                
                # Sınırları kontrol et
                h, w = frame.shape[:2]
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                
                if x2 - x1 < 50 or y2 - y1 < 50:
                    continue # Çok küçük kırpmaları atla
                    
                crop = frame[y1:y2, x1:x2]
                
                # Ekranda Gösterim için hazırlık
                display_crop = crop.copy()
                # Kareye çevir (Padding ile)
                ch, cw = display_crop.shape[:2]
                max_side = max(ch, cw)
                padded = np.zeros((max_side, max_side, 3), dtype=np.uint8)
                y_off = (max_side - ch) // 2
                x_off = (max_side - cw) // 2
                padded[y_off:y_off+ch, x_off:x_off+cw] = display_crop
                
                # Bilgi yaz
                info_img = padded.copy()
                cv2.putText(info_img, "KIM BU INEK?", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(info_img, "[1] Inek 1", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(info_img, "[2] Inek 2", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(info_img, "[3] Inek 3", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(info_img, "[4] Inek 4", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(info_img, "[SPACE] Atlama (Bulanik/Yarim)", (20, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
                cv2.imshow("Siamese Etiketleme", info_img)
                
                key = cv2.waitKey(0) & 0xFF
                
                if key == ord('q') or key == 27: # ESC
                    logger.warning("Çıkış yapılıyor...")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                    
                if key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                    cow_id = int(chr(key))
                    counts[cow_id] += 1
                    global_img_count += 1
                    
                    # Resmi kaydet (padded haliyle 256x256'ya resize edelim ki modele hazır olsun)
                    final_save = cv2.resize(padded, (256, 256))
                    save_path = dataset_dir / f"cow{cow_id}" / f"img_{global_img_count:04d}.jpg"
                    cv2.imwrite(str(save_path), final_save)
                    logger.success(f"Kaydedildi: Inek {cow_id} -> Toplam: {counts[cow_id]}")
                    
                elif key == 32 or key == ord('s'): # Space or 's'
                    logger.info("Atlandı.")
                    
        cap.release()
        
    cv2.destroyAllWindows()
    logger.success("\nTÜM VİDEOLAR TARANDI!")
    logger.info(f"Son Durum: İnek1:{counts[1]}, İnek2:{counts[2]}, İnek3:{counts[3]}, İnek4:{counts[4]}")

if __name__ == "__main__":
    import numpy as np # import inside since we didn't import at top
    main()
