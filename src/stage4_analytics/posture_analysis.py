import cv2
import numpy as np
import os
from ultralytics import YOLO
from loguru import logger

class PostureAnalyzer:
    """YOLO Sınıflandırma modelini kullanarak ineklerin duruşunu belirler."""
    
    def __init__(self, model_path: str = "data/models/posture_classifier/weights/best.pt"):
        # Ultralytics yolov11n-cls modeli proje yoluna göre kaydedilir
        # Eğitilen modelin gerçek yolunu kontrol et (runs/classify içine atabiliyor)
        alt_path = "runs/classify/data/models/posture_classifier/weights/best.pt"
        
        if os.path.exists(alt_path):
            model_path = alt_path
            
        logger.info(f"Posture Sınıflandırma modeli yükleniyor: {model_path}")
        try:
            self.model = YOLO(model_path)
            self.model_loaded = True
        except Exception as e:
            logger.error(f"Posture modeli yüklenemedi: {e}. Lütfen train_posture.py çalıştığından emin olun.")
            self.model_loaded = False
            
    def is_lying_down(self, crop: np.ndarray, fallback_aspect_ratio: float = 0) -> bool:
        """
        Kırpılmış inek görselini modele verip duruşunu tahmin eder.
        
        Returns:
            True eğer 'lying' ise, False eğer 'standing' ise.
        """
        if not self.model_loaded or crop is None or crop.size == 0:
            return fallback_aspect_ratio > 1.8
            
        results = self.model(crop, verbose=False)
        
        if not results:
            return False
            
        # Model class dictionary (örnek: {0: 'lying', 1: 'standing'})
        names = results[0].names
        # En yüksek olasılıklı sınıf ID'si
        top_idx = results[0].probs.top1
        predicted_class = names[top_idx].lower()
        
        return predicted_class == "lying"

