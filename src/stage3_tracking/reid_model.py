"""
BovineVision-AI — Stage 3: Re-ID Model

torchreid kütüphanesi kullanarak OSNet modeli ile ineklerden özellik (feature) vektörü çıkarır.
"""

import cv2
import numpy as np
import torch
from torchreid.reid.utils.feature_extractor import FeatureExtractor
from loguru import logger

class ReIDModel:
    """OSNet modelini kullanarak inek kırpmalarından özellik vektörü çıkaran sınıf."""
    
    def __init__(self, model_name: str = "osnet_x1_0", device: str = "cuda"):
        """
        Args:
            model_name: torchreid model adı (varsayılan: osnet_x1_0)
            device: 'cuda' veya 'cpu'
        """
        logger.info(f"Re-ID modeli yükleniyor: {model_name} (Cihaz: {device})")
        
        # torchreid FeatureExtractor, modeli indirir ve yükler
        self.extractor = FeatureExtractor(
            model_name=model_name,
            model_path="", # Eğer lokal ağırlık varsa buraya girilir, yoksa indirir
            device=device
        )
        self.device = device
        
    def extract_features(self, frame: np.ndarray, detections: list[dict]) -> list[dict]:
        """
        Tespit edilen her ineğin bbox bölgesini kırpar ve 512-D vektör çıkarır.
        
        Args:
            frame: Tam orijinal (veya maskeli) BGR görüntü karesi.
            detections: Stage 2'den gelen tespit listesi.
            
        Returns:
            Girdi listesinin aynısı, ancak her elemana "feature" (np.ndarray) eklenmiş hali.
        """
        if not detections:
            return []
            
        # Görüntü boyutları, güvenli kırpma için
        h, w = frame.shape[:2]
        crops = []
        
        # 1. Her tespit için görüntüyü kırp
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            
            # Sınır kontrolleri (Görüntü dışına taşmamak için)
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))
            
            # Eğer bbox çok küçükse (0 piksel), güvenli bir 1x1 veya boş numpy atarız
            if x2 <= x1 or y2 <= y1:
                logger.warning(f"Geçersiz bbox kırpması atlandı: {x1},{y1},{x2},{y2}")
                crop = np.zeros((64, 64, 3), dtype=np.uint8) # Dummy crop
            else:
                crop = frame[y1:y2, x1:x2]
                
            crops.append(crop)
            
        # 2. Toplu olarak (batch) feature çıkar
        # FeatureExtractor normalde görüntü yolları listesi veya tek bir numpy array alır.
        # Toplu numpy array listesi için teker teker de yollayabiliriz. 
        # Performans için liste olarak veriyoruz (torchreid destekler)
        try:
            # torchreid numpy listesi bekler
            features = self.extractor(crops) 
            
            # Tensor'u numpy array'e çevir
            if isinstance(features, torch.Tensor):
                features = features.cpu().numpy()
                
        except Exception as e:
            logger.error(f"Özellik çıkarılırken hata oluştu: {e}")
            # Hata durumunda 512-D sıfır vektörü ata
            features = [np.zeros(512, dtype=np.float32) for _ in detections]

        # 3. Sonuçları detection sözlüklerine ekle
        for i, det in enumerate(detections):
            det["feature"] = features[i]
            
        return detections
