"""
BovineVision-AI — Stage 1 Test (ROI Seçimi ve Maskeleme)

Doğrulama adımları:
1. cam1_reference.jpg üzerine tüm ROI bölgelerini renkli çiz
2. Maskelenmiş görüntüyü kaydet
3. Test noktaları için point_in_roi() sonuçlarını yazdır
4. Tüm testler geçerse [STAGE 1 OK] yazdır
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path
from loguru import logger

# Proje kökünü Python path'ine ekle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.stage1_roi.masking import (
    load_roi_config,
    create_paddock_mask,
    apply_mask,
    point_in_roi,
)


def test_roi_visualization(image: np.ndarray, roi_config: dict) -> np.ndarray:
    """Tüm ROI bölgelerini görüntü üzerine renkli çizer.

    Args:
        image: BGR görüntü.
        roi_config: ROI config sözlüğü.

    Returns:
        Çizilmiş görüntü.
    """
    overlay = image.copy()
    regions = roi_config.get("regions", {})

    for name, data in regions.items():
        pts = np.array(data["points"], dtype=np.int32)
        color = tuple(data["color_display"])

        # Yarı saydam dolgu
        filled = overlay.copy()
        cv2.fillPoly(filled, [pts], color)
        cv2.addWeighted(filled, 0.3, overlay, 0.7, 0, overlay)

        # Kenar çizgisi
        cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)

        # Bölge adı
        centroid = pts.mean(axis=0).astype(int)
        cv2.putText(overlay, name, tuple(centroid),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return overlay


def test_masking(image: np.ndarray, roi_config: dict) -> np.ndarray:
    """Paddock maskesi uygulayıp sonucu döner.

    Args:
        image: BGR görüntü.
        roi_config: ROI config sözlüğü.

    Returns:
        Maskelenmiş görüntü.
    """
    mask = create_paddock_mask(image.shape, roi_config)
    masked = apply_mask(image, mask)
    return masked


def test_point_in_roi(roi_config: dict) -> bool:
    """Çeşitli test noktaları için point_in_roi() sonuçlarını kontrol eder.

    Args:
        roi_config: ROI config sözlüğü.

    Returns:
        True eğer tüm testler geçtiyse.
    """
    regions = roi_config.get("regions", {})
    all_passed = True

    for name, data in regions.items():
        pts = np.array(data["points"])
        # Centroid kesinlikle içinde olmalı
        centroid = pts.mean(axis=0).astype(int)
        result = point_in_roi(tuple(centroid), name, roi_config)

        if result:
            logger.success(f"  ✓ {name} centroid ({centroid[0]}, {centroid[1]}) → İÇİNDE")
        else:
            logger.error(f"  ✗ {name} centroid ({centroid[0]}, {centroid[1]}) → DIŞINDA (HATA!)")
            all_passed = False

    # Kesinlikle dışarıda olması gereken nokta: (0, 0)
    for name in regions:
        result = point_in_roi((0, 0), name, roi_config)
        if not result:
            logger.success(f"  ✓ {name} nokta (0, 0) → DIŞINDA (beklenen)")
        else:
            logger.error(f"  ✗ {name} nokta (0, 0) → İÇİNDE (HATA!)")
            all_passed = False

    return all_passed


def main():
    """Aşama 1 testlerini çalıştırır."""
    logger.info("=" * 60)
    logger.info("BovineVision-AI — AŞAMA 1 TESTİ BAŞLIYOR")
    logger.info("=" * 60)

    # --- Ön koşullar ---
    reference_image_path = os.path.join("assets", "cam1_reference.jpg")
    config_path = os.path.join("config", "roi_config.json")
    output_dir = Path("data/logs")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(config_path):
        logger.error(
            f"ROI config bulunamadı: {config_path}\n"
            f"Önce roi_selector.py'yi çalıştırın."
        )
        sys.exit(1)

    if not os.path.exists(reference_image_path):
        logger.error(f"Referans görüntü bulunamadı: {reference_image_path}")
        sys.exit(1)

    # --- Yükleme ---
    image = cv2.imread(reference_image_path)
    roi_config = load_roi_config(config_path)

    # --- Test 1: ROI Görselleştirme ---
    logger.info("\n[TEST 1] ROI Görselleştirme...")
    visualized = test_roi_visualization(image, roi_config)
    vis_path = str(output_dir / "roi_visualization.jpg")
    cv2.imwrite(vis_path, visualized)
    logger.success(f"  ROI görselleştirme kaydedildi: {vis_path}")

    # --- Test 2: Maskeleme ---
    logger.info("\n[TEST 2] Paddock Maskeleme...")
    masked = test_masking(image, roi_config)
    mask_path = str(output_dir / "mask_test_output.jpg")
    cv2.imwrite(mask_path, masked)
    logger.success(f"  Maskelenmiş görüntü kaydedildi: {mask_path}")

    # --- Test 3: Point-in-ROI ---
    logger.info("\n[TEST 3] Point-in-ROI Kontrolü...")
    point_tests_passed = test_point_in_roi(roi_config)

    # --- Sonuç ---
    logger.info("\n" + "=" * 60)
    if point_tests_passed:
        logger.success("[STAGE 1 OK] — Tüm testler başarıyla geçti!")
    else:
        logger.error("[STAGE 1 FAILED] — Bazı testler başarısız oldu!")
        sys.exit(1)


if __name__ == "__main__":
    main()
