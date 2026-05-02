"""
BovineVision-AI — Stage 4: Data Logger

İneklerin istatistiklerini saatlik periyotlarla lokal JSON dosyasına kaydeder.
Supabase (Bulut) entegrasyonu şu an için pasif bırakılmıştır.
"""

import json
from pathlib import Path
from datetime import datetime
from loguru import logger

class DataLogger:
    """Saatlik inek istatistiklerini kaydeden sınıf."""
    
    def __init__(self, logs_dir: str = "data/logs", camera_id: str = "Dam-1"):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.camera_id = camera_id
        
        # Güncel istatistikleri tutacağımız geçici bellek
        # Format: { cow_id: {"feeding_seconds": 0, "lying_seconds": 0, "standing_seconds": 0} }
        self.current_stats: dict[int, dict] = {}
        
    def _init_cow_if_missing(self, cow_id: int):
        """Eğer bu inek ilk defa görülüyorsa istatistiklerini sıfırdan başlat."""
        if cow_id not in self.current_stats:
            self.current_stats[cow_id] = {
                "feeding_seconds": 0,
                "lying_seconds": 0,
                "standing_seconds": 0
            }
            
    def record_behavior(self, cow_id: int, behavior: str, seconds: int = 1):
        """
        Bir ineğin davranışını istatistiklere ekler.
        
        Args:
            cow_id: İnek numarası
            behavior: "feeding", "lying" veya "standing"
            seconds: Bu davranışın ne kadar sürdüğü (1 FPS videoda = 1 saniye)
        """
        self._init_cow_if_missing(cow_id)
        
        if behavior == "feeding":
            self.current_stats[cow_id]["feeding_seconds"] += seconds
        elif behavior == "lying":
            self.current_stats[cow_id]["lying_seconds"] += seconds
        elif behavior == "standing":
            self.current_stats[cow_id]["standing_seconds"] += seconds
            
    def save_hourly_json(self, interval_start: datetime, interval_end: datetime) -> str:
        """
        Mevcut istatistikleri YYYY-MM-DD_HH00.json formatında diske kaydeder ve belleği sıfırlar.
        
        Returns:
            Kaydedilen dosyanın yolu.
        """
        filename = interval_start.strftime("%Y-%m-%d_%H00") + ".json"
        filepath = self.logs_dir / filename
        
        # Süreleri saat bazında kaydetmek için JSON yapısı
        payload = {
            "timestamp": interval_end.isoformat(timespec="seconds"),
            "camera_id": self.camera_id,
            "interval_hours": 1,
            "interval_start": interval_start.isoformat(timespec="seconds"),
            "cows": self.current_stats
        }
        
        filepath.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.success(f"Lokal JSON kaydedildi: {filepath}")
        
        # Belleği sıfırla (yeni saat için)
        self.current_stats = {}
        
        return str(filepath)
