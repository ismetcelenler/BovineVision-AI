"""
BovineVision-AI — Stage 2: YOLO Detection

YOLO modelini kullanarak inekleri (cow class) tespit eden modül.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from loguru import logger

class CowDetector:
    """YOLO kullanarak görüntü üzerinde inekleri tespit eden sınıf."""
    
    def __init__(self, model_path: str = "yoloe-26-seg.pt", conf_thresh: float = 0.45):
        """
        Args:
            model_path: YOLO model ağırlık dosyasının yolu.
            conf_thresh: Güven eşiği (0.0 - 1.0)
        """
        logger.info(f"YOLO modeli yükleniyor: {model_path} (Cihaz: cuda:0)")
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            logger.error(f"Model yüklenemedi: {e}. Default modele dönülüyor...")
            self.model = YOLO("yolo11m-seg.pt") # Fallback to standard 11m-seg if YOLOE-26 is missing
            
        self.conf_thresh = conf_thresh
        self.cow_class_id = 19  # COCO dataset 'cow' class ID

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Verilen görüntü üzerinde tespit analizi yapar.
        """
        # Standart YOLO (Nesne Tespiti) modeline geri dönüyoruz çünkü YOLO-Pose sadece insanları tanıyor.
        results = self.model(
            frame,
            classes=[self.cow_class_id],
            conf=self.conf_thresh,
            device="cuda:0",
            verbose=False
        )

        detections = []
        if not results or len(results) == 0:
            return detections
            
        result = results[0]
        boxes = result.boxes
        masks = result.masks
        
        if boxes is None or len(boxes) == 0:
            return detections

        for i, box in enumerate(boxes):
            coords = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = coords
            conf = float(box.conf[0].cpu().numpy())
            
            width = x2 - x1
            height = y2 - y1
            
            cx = int(x1 + (width / 2))
            cy = y2  # Ayak hizası centroid
            
            aspect_ratio = round(width / float(height), 2) if height > 0 else 0
            bbox_area = int(width * height)
            
            # Maske oluşturma
            mask_img = None
            if masks is not None and len(masks.xy) > i:
                poly = masks.xy[i]
                mask_img = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
                if len(poly) > 0:
                    cv2.fillPoly(mask_img, [np.int32(poly)], 1)
            
            detections.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "centroid": (cx, cy),
                "confidence": conf,
                "aspect_ratio": aspect_ratio,
                "bbox_area": bbox_area,
                "keypoints": None, # İnek iskelet modeli elimizde olmadığı için None gönderiyoruz
                "mask": mask_img
            })
            
        return detections
