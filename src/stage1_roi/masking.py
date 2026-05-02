"""
BovineVision-AI — ROI Masking Module (Aşama 1)

ROI config'ini okuyarak video karelerini maskeleyen fonksiyonlar.
Paddock dışı alanlar siyah yapılır, YOLO'ya gönderilmeden önce uygulanır.
"""

import json
import cv2
import numpy as np
from pathlib import Path
from shapely.geometry import Point, Polygon
from loguru import logger


def load_roi_config(config_path: str = "config/roi_config.json") -> dict:
    """JSON dosyasından ROI koordinatlarını yükler.

    Args:
        config_path: ROI config dosyasının yolu.

    Returns:
        ROI config sözlüğü.

    Raises:
        FileNotFoundError: Config dosyası bulunamazsa.
        json.JSONDecodeError: JSON parse hatası.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"ROI config dosyası bulunamadı: {config_path}\n"
            f"Önce roi_selector.py'yi çalıştırarak ROI bölgelerini çizin."
        )

    config = json.loads(path.read_text(encoding="utf-8"))
    logger.info(
        f"ROI config yüklendi: {config_path} — "
        f"{len(config.get('regions', {}))} bölge"
    )
    return config


def create_paddock_mask(frame_shape: tuple, roi_config: dict) -> np.ndarray:
    """Paddock_ROI dışını siyah yapan numpy maske oluşturur.

    Maske bir kez oluşturulup bellekte saklanmalı;
    her kare için yeniden hesaplanmamalıdır.

    Args:
        frame_shape: Video karesinin shape'i (height, width, channels).
        roi_config: load_roi_config() çıktısı.

    Returns:
        uint8 maske (255 = paddock içi, 0 = paddock dışı).
    """
    regions = roi_config.get("regions", {})
    if "Paddock_ROI" not in regions:
        logger.warning("Paddock_ROI bulunamadı — maske oluşturulamadı, tüm kare kullanılacak.")
        return np.ones(frame_shape[:2], dtype=np.uint8) * 255

    paddock_points = np.array(regions["Paddock_ROI"]["points"], dtype=np.int32)
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [paddock_points], 255)

    total_pixels = mask.shape[0] * mask.shape[1]
    paddock_pixels = np.count_nonzero(mask)
    coverage = (paddock_pixels / total_pixels) * 100
    logger.info(
        f"Paddock maskesi oluşturuldu: {paddock_pixels}/{total_pixels} piksel "
        f"({coverage:.1f}% kapsama)"
    )

    return mask


def apply_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Maskeyi kareye uygular. Paddock dışı = (0,0,0).

    Vektörize NumPy operasyonu kullanır — döngü yok.

    Args:
        frame: BGR video karesi (H, W, 3).
        mask: uint8 maske (H, W), 255 = tutulacak alan.

    Returns:
        Maskelenmiş BGR kare.
    """
    return cv2.bitwise_and(frame, frame, mask=mask)


def point_in_roi(point: tuple, roi_name: str, roi_config: dict) -> bool:
    """Shapely kullanarak bir (x,y) noktasının belirtilen ROI içinde olup olmadığını döner.

    Args:
        point: (x, y) piksel koordinatı.
        roi_name: ROI bölge adı (ör. "Feeding_ROI").
        roi_config: load_roi_config() çıktısı.

    Returns:
        True eğer nokta ROI içindeyse.
    """
    regions = roi_config.get("regions", {})
    if roi_name not in regions:
        logger.warning(f"ROI bulunamadı: {roi_name}")
        return False

    polygon_points = regions[roi_name]["points"]
    polygon = Polygon(polygon_points)
    p = Point(point)

    return polygon.contains(p)


# --- Shapely Polygon Cache ---
# Performans için: her frame'de Polygon objesi yeniden oluşturulmasın
_polygon_cache: dict[str, Polygon] = {}


def get_roi_polygon(roi_name: str, roi_config: dict) -> Polygon | None:
    """ROI için cache'lenmiş Shapely Polygon döner.

    Args:
        roi_name: ROI bölge adı.
        roi_config: load_roi_config() çıktısı.

    Returns:
        Shapely Polygon veya None.
    """
    if roi_name in _polygon_cache:
        return _polygon_cache[roi_name]

    regions = roi_config.get("regions", {})
    if roi_name not in regions:
        return None

    polygon = Polygon(regions[roi_name]["points"])
    _polygon_cache[roi_name] = polygon
    logger.debug(f"Polygon cache'e eklendi: {roi_name}")
    return polygon


def point_in_roi_cached(point: tuple, roi_name: str, roi_config: dict) -> bool:
    """Cache'lenmiş Polygon ile nokta-in-ROI kontrolü. Daha hızlı.

    Args:
        point: (x, y) piksel koordinatı.
        roi_name: ROI bölge adı.
        roi_config: load_roi_config() çıktısı.

    Returns:
        True eğer nokta ROI içindeyse.
    """
    polygon = get_roi_polygon(roi_name, roi_config)
    if polygon is None:
        return False

    return polygon.contains(Point(point))


def clear_polygon_cache() -> None:
    """Polygon cache'ini temizler. Config değiştiğinde çağır."""
    _polygon_cache.clear()
    logger.debug("Polygon cache temizlendi.")
