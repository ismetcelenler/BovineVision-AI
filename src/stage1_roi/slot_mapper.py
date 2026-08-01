"""
BovineVision-AI — Aşama 1: Slot Mapper (Front Camera)

Önden bakan kamera (IPdome02) için Yemlik Sınır Çizgisi (Tripwire) 
ve demir bölmelerin (Slot) işaretlenmesini sağlayan GUI aracı.
"""

import cv2
import numpy as np
import json
import os
from datetime import datetime
from pathlib import Path
from loguru import logger

class SlotMapper:
    def __init__(self, image_path: str, config_dir: str = "config"):
        self.image_path = image_path
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Türkçe karakterli yolları (Çiftlik vb.) okuyabilmek için imdecode kullanıyoruz
        with open(image_path, "rb") as f:
            chunk = f.read()
        chunk_arr = np.frombuffer(chunk, dtype=np.uint8)
        self.original_image = cv2.imdecode(chunk_arr, cv2.IMREAD_COLOR)

        if self.original_image is None:
            raise FileNotFoundError(f"Görüntü yüklenemedi: {image_path}")

        self.image_h, self.image_w = self.original_image.shape[:2]
        
        self.mask_points = []     # Paddock_ROI için çokgen
        self.tripwire_points = [] # 2 nokta olacak (Başlangıç ve Bitiş)
        self.slot_points = []     # Her tıklama bir slot merkezi
        
        # Mode: 0 = Maske (Polygon), 1 = Çizgi Çek (Tripwire), 2 = Slot İşaretle
        self.mode = 0 
        self.window_name = "BovineVision-AI — Slot Mapper"

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.mode == 0:
                self.mask_points.append([x, y])
            elif self.mode == 1:
                if len(self.tripwire_points) < 2:
                    self.tripwire_points.append([x, y])
            elif self.mode == 2:
                self.slot_points.append([x, y])
                
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.mode == 0 and self.mask_points:
                self.mask_points.pop()
            elif self.mode == 1 and self.tripwire_points:
                self.tripwire_points.pop()
            elif self.mode == 2 and self.slot_points:
                self.slot_points.pop()

    def _draw_overlay(self):
        overlay = self.original_image.copy()
        
        # Maske Çizimi
        if self.mask_points:
            pts = np.array(self.mask_points, dtype=np.int32)
            cv2.polylines(overlay, [pts], isClosed=(len(self.mask_points)>2), color=(0, 255, 0), thickness=2)
            for pt in self.mask_points:
                cv2.circle(overlay, tuple(pt), 5, (0, 255, 0), -1)
                
            if len(self.mask_points) >= 3:
                filled = overlay.copy()
                cv2.fillPoly(filled, [pts], (0, 255, 0))
                cv2.addWeighted(filled, 0.2, overlay, 0.8, 0, overlay)

        # Tripwire Çizimi
        for i, pt in enumerate(self.tripwire_points):
            cv2.circle(overlay, tuple(pt), 6, (0, 0, 255), -1)
            cv2.putText(overlay, "P" + str(i+1), (pt[0]+10, pt[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            
        if len(self.tripwire_points) == 2:
            cv2.line(overlay, tuple(self.tripwire_points[0]), tuple(self.tripwire_points[1]), (0, 0, 255), 3)
            
        # Slot Çizimi
        for i, pt in enumerate(self.slot_points):
            cv2.circle(overlay, tuple(pt), 8, (0, 255, 255), -1)
            # Slot numarası
            cv2.putText(overlay, f"Slot {i+1}", (pt[0]-20, pt[1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            # Slot hizasını gösteren dikey rehber çizgi
            cv2.line(overlay, (pt[0], 0), (pt[0], self.image_h), (0, 255, 255), 1)

        # Bilgi Çubuğu
        cv2.rectangle(overlay, (0, 0), (self.image_w, 70), (30, 30, 30), -1)
        if self.mode == 0:
            text = "MOD 1: Cevre Maskesi - Sadece kendi padogumuzu icine alacak sekilde cokgen cizin."
            color = (0, 255, 0)
        elif self.mode == 1:
            text = "MOD 2: Sinir Cizgisi (Tripwire) - Yemlik hizasi boyunca 2 nokta (Bas-Son) secin."
            color = (0, 165, 255)
        else:
            text = "MOD 3: Slotlari Isaretle - Her bir demir araliginin ortasina tiklayin."
            color = (0, 255, 255)
            
        cv2.putText(overlay, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(overlay, "Sol Tik=Ekle | Sag Tik=Geri Al | [SPACE]=Sonraki Mod | [ENTER]=Kaydet ve Cik", 
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        return overlay

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        logger.info("Slot Mapper başlatıldı.")

        while True:
            overlay = self._draw_overlay()
            cv2.imshow(self.window_name, overlay)
            key = cv2.waitKey(30) & 0xFF

            if key == 27:  # ESC
                logger.warning("İptal edildi.")
                cv2.destroyAllWindows()
                return None
                
            elif key == ord(' '): # Boşluk: Mod değiştir
                if self.mode == 0 and len(self.mask_points) >= 3:
                    self.mode = 1
                    logger.info("Mod değiştirildi: Sınır Çizgisi.")
                elif self.mode == 0:
                    logger.warning("Maske için en az 3 nokta seçmelisin!")
                elif self.mode == 1 and len(self.tripwire_points) == 2:
                    self.mode = 2
                    logger.info("Mod değiştirildi: Slot işaretleme.")
                elif self.mode == 1:
                    logger.warning("Sınır Çizgisi için tam 2 nokta seçmelisin!")

            elif key == 13:  # ENTER
                if len(self.mask_points) < 3:
                    logger.error("Maske eksik!")
                    continue
                if len(self.tripwire_points) != 2:
                    logger.error("Sınır çizgisi tamamlanmadı!")
                    continue
                if len(self.slot_points) == 0:
                    logger.error("Hiç slot işaretlenmedi!")
                    continue
                    
                logger.success(f"Maske, Tripwire ve {len(self.slot_points)} adet Slot başarıyla kaydedildi.")
                break

        cv2.destroyAllWindows()
        
        # Slotları X eksenine göre sırala
        sorted_slots = sorted(self.slot_points, key=lambda p: p[0])

        config = {
            "camera_id": "IPdome02",
            "reference_image": self.image_path,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "regions": {
                "Paddock_ROI": {
                    "type": "polygon",
                    "points": self.mask_points
                }
            },
            "tripwire": self.tripwire_points,
            "slots": sorted_slots
        }
        
        config_path = self.config_dir / "ipdome02_slots.json"
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.success(f"Config kaydedildi: {config_path}")
        return config

if __name__ == "__main__":
    # Test için videodan alınan örnek bir kare
    import sys
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # data/raw_videos altındaki IPdome02 resmini bul
        base_dir = Path("data/raw_videos/IPdome_02_Çiftlik_Çiftlik_20260503012410")
        imgs = list(base_dir.glob("*.jpg"))
        if not imgs:
            print("Lütfen argüman olarak bir resim yolu verin.")
            sys.exit(1)
        img_path = str(imgs[0])
        
    mapper = SlotMapper(img_path)
    mapper.run()
