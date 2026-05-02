"""
BovineVision-AI — Stage 2: Detection Filter

Gürültü ve hatalı YOLO tespitlerini temizleyen ek filtreleme katmanı.
Örneğin: Çok küçük bbox'lar, çok büyük bbox'lar veya imkansız en-boy oranları.
"""

from loguru import logger

def filter_detections(detections: list[dict], min_area: int = 2000, max_area: int = 800000) -> list[dict]:
    """
    Tespit edilen inekleri büyüklük ve mantık filtrelerinden geçirir.
    
    Args:
        detections: detector.py'den gelen ham tespit listesi.
        min_area: Bir inek için kabul edilebilir minimum piksel alanı.
        max_area: Bir inek için kabul edilebilir maksimum piksel alanı.
        
    Returns:
        Filtrelenmiş tespit listesi.
    """
    valid_detections = []
    
    for det in detections:
        area = det["bbox_area"]
        aspect_ratio = det["aspect_ratio"]
        
        # Alan filtresi (çok küçük = uzaktaki kuş/çöp, çok büyük = kameranın hemen önündeki böcek/parazit)
        if area < min_area or area > max_area:
            logger.debug(f"Filtrelendi (Alan uyumsuz): Area={area}")
            continue
            
        # Aşırı imkansız en-boy oranları (örneğin 10 kat geniş ama 1 piksel uzunluğunda şeyler)
        if aspect_ratio < 0.2 or aspect_ratio > 5.0:
            logger.debug(f"Filtrelendi (Oran uyumsuz): AspectRatio={aspect_ratio}")
            continue
            
        valid_detections.append(det)
        
    if len(valid_detections) < len(detections):
        logger.debug(f"Filtreleme: {len(detections)} tespitten {len(valid_detections)} tanesi geçerli.")
        
    return valid_detections
