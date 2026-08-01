import cv2
import os
import random
from pathlib import Path
from loguru import logger

def extract_random_frames(video_path: str, output_dir: str, num_frames: int = 150):
    """Videodan rastgele kareler (frame) çıkarıp kaydeder."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f"Video açılamadı: {video_path}")
        return
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Video toplam {total_frames} kare içeriyor.")
    
    if total_frames == 0:
        return
        
    # HEVC (H.265) videolarında cap.set() kullanmak Keyframe atlamasına ve
    # "çamur gibi" bozuk fotoğraflara (glitch) sebep olur.
    # Bu yüzden videoyu baştan sona hızlıca okuyup sadece seçili kareleri kaydedeceğiz.
    
    frame_indices = set(random.sample(range(0, total_frames), min(num_frames, total_frames)))
    
    logger.info(f"{len(frame_indices)} adet kare çıkarılacak. HEVC formatı sebebiyle video baştan sona taranıyor (yaklaşık 1-2 dakika sürebilir)...")
    
    saved_count = 0
    current_frame = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if current_frame in frame_indices:
            out_path = output_dir / f"{video_path.stem}_frame_{current_frame}.jpg"
            # Türkçe karakterleri desteklemek için cv2.imencode kullanıyoruz
            is_success, buffer = cv2.imencode(".jpg", frame)
            if is_success:
                buffer.tofile(str(out_path))
                saved_count += 1
                if saved_count % 30 == 0:
                    logger.info(f"{saved_count}/{len(frame_indices)} fotoğraf çıkarıldı...")
                    
        current_frame += 1
        
        if saved_count >= len(frame_indices):
            break
            
    cap.release()
    logger.success(f"İşlem tamam! Çıkarılan {saved_count} net fotoğraf şuraya kaydedildi: {output_dir}")

if __name__ == "__main__":
    # Ön kameranın MP4 dosyasını bulalım
    base_dir = Path("data/raw_videos/IPdome_02_Çiftlik_Çiftlik_20260503012410")
    videos = list(base_dir.glob("*.mp4"))
    
    if videos:
        # İlk videoyu seç
        video_to_process = str(videos[0])
        out_folder = "data/dataset_head/images/train"
        extract_random_frames(video_to_process, out_folder, num_frames=150)
    else:
        logger.error("MP4 video bulunamadı!")
