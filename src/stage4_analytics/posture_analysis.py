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
        self.history = {} # {cow_id: [True, False, ...]} (Son 7 tahmin)
        self.last_pred = {} # {cow_id: True/False} (Kesinleşmiş son karar)
        self.interval = 5 # Her N karede bir yapay zekayı çalıştır (FPS'i uçurur)
        
    def is_lying_down(self, crop: np.ndarray, cow_id: int, frame_count: int, fallback_aspect_ratio: float = 0) -> bool:
        """
        Kırpılmış inek görselini modele verip duruşunu tahmin eder.
        Temporal Smoothing (Çoğunluğun Oyu) ve Zaman Örneklemesi içerir.
        """
        if cow_id not in self.history:
            self.history[cow_id] = []
            self.last_pred[cow_id] = False
            
        # 1. TEMPORAL SUBSAMPLING: Yapay zekayı her karede yormamak için atla
        if frame_count % self.interval != 0 and len(self.history[cow_id]) > 0:
            return self.last_pred[cow_id]
            
        # Yapay Zeka Tahmini
        is_lying = False
        if not self.model_loaded or crop is None or crop.size == 0:
            is_lying = fallback_aspect_ratio > 1.8
        else:
            results = self.model(crop, verbose=False)
            if results:
                names = results[0].names
                top_idx = results[0].probs.top1
                predicted_class = names[top_idx].lower()
                is_lying = (predicted_class == "lying")
                
        # 2. MAJORITY VOTING (Çoğunluğun Oyu): Anlık yapay zeka yanılmalarını filtrele
        self.history[cow_id].append(is_lying)
        if len(self.history[cow_id]) > 7:
            self.history[cow_id].pop(0) # Sadece son 7 yapay zeka görüşünü tut
            
        trues = sum(self.history[cow_id])
        falses = len(self.history[cow_id]) - trues
        
        # Son karar: Son 7 karenin çoğunluğu ne diyorsa o!
        final_pred = trues > falses
        self.last_pred[cow_id] = final_pred
        
        return final_pred

