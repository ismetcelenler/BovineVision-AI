import cv2
import os
import numpy as np
from pathlib import Path
from loguru import logger

class FastAnnotator:
    def __init__(self):
        self.images_dir = Path("data/dataset_head/images/train")
        self.labels_dir = Path("data/dataset_head/labels/train")
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        
        self.images = list(self.images_dir.glob("*.jpg"))
        self.current_img = None
        self.clone_img = None
        self.boxes = [] # [(x1, y1, x2, y2), ...]
        
        self.drawing = False
        self.ix, self.iy = -1, -1
        self.window_name = "Hizli Etiketleyici - Sadece KAFALARI secin"

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.ix, self.iy = x, y

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                temp_img = self.clone_img.copy()
                cv2.rectangle(temp_img, (self.ix, self.iy), (x, y), (0, 255, 0), 2)
                cv2.imshow(self.window_name, temp_img)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            # Koordinatları düzelt (Sol üst ve Sağ alt olacak şekilde)
            x1, x2 = min(self.ix, x), max(self.ix, x)
            y1, y2 = min(self.iy, y), max(self.iy, y)
            
            # Kutu çok küçükse (yanlış tıklama) reddet
            if x2 - x1 > 10 and y2 - y1 > 10:
                self.boxes.append((x1, y1, x2, y2))
                cv2.rectangle(self.clone_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.imshow(self.window_name, self.clone_img)

    def save_yolo_format(self, img_path, img_shape):
        h, w = img_shape[:2]
        label_lines = []
        
        for (x1, y1, x2, y2) in self.boxes:
            # YOLO format: (class_id, x_center, y_center, width, height) normalize edilmiş (0-1)
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            
        label_file = self.labels_dir / f"{img_path.stem}.txt"
        with open(label_file, "w") as f:
            f.writelines(label_lines)

    def run(self):
        if not self.images:
            logger.error("Klasörde fotoğraf yok!")
            return

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        logger.info("Hızlı Etiketleyici Başladı!")
        logger.info("- Farenin SOL TUŞUNA basılı tutarak ineklerin kafalarını seç.")
        logger.info("- Birden fazla inek varsa hepsini tek tek seçebilirsin.")
        logger.info("- C: Kutuları Temizle (Yanlış çizersen)")
        logger.info("- BOŞLUK (SPACE): Kaydet ve Sonraki Fotoğrafa Geç")
        logger.info("- S: Fotoğrafta kafa yoksa kaydetmeden (Atla) geç")
        logger.info("- ESC: Çıkış")

        for img_path in self.images:
            # Türkçe yolları oku
            with open(img_path, "rb") as f:
                chunk = f.read()
            chunk_arr = np.frombuffer(chunk, dtype=np.uint8)
            self.current_img = cv2.imdecode(chunk_arr, cv2.IMREAD_COLOR)
            
            self.clone_img = self.current_img.copy()
            self.boxes = []
            
            while True:
                # Ekrana bilgi yazdır
                display = self.clone_img.copy()
                cv2.putText(display, f"Foto: {img_path.name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
                cv2.putText(display, "[C] Temizle | [SPACE] Kaydet & Gec | [S] Atla", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                cv2.imshow(self.window_name, display)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('c'): # Kutuları temizle
                    self.clone_img = self.current_img.copy()
                    self.boxes = []
                elif key == ord(' '): # Boşluk: Kaydet ve geç
                    if self.boxes:
                        self.save_yolo_format(img_path, self.current_img.shape)
                        logger.success(f"Kaydedildi: {len(self.boxes)} kafa -> {img_path.name}")
                    else:
                        logger.warning("Hiç kutu çizmedin! Yine de geçiliyor...")
                    break
                elif key == ord('s'): # Atla
                    logger.info("Atlandı.")
                    break
                elif key == 27: # ESC
                    cv2.destroyAllWindows()
                    logger.info("Çıkış yapıldı.")
                    return

        cv2.destroyAllWindows()
        logger.success("Tüm fotoğraflar bitti! Modeli eğitmeye hazırız.")

if __name__ == "__main__":
    annotator = FastAnnotator()
    annotator.run()
