"""
BovineVision-AI — ROI Selector Tool (Aşama 1)

Referans görüntü üzerinde fare ile interaktif çokgen ROI çizim aracı.
3 bölge çizilir: Paddock_ROI, Feeding_ROI, Resting_ROI
Sonuç: config/roi_config.json
"""

import cv2
import numpy as np
import json
import os
from datetime import datetime
from pathlib import Path
from loguru import logger


# --- Sabitler ---
ROI_DEFINITIONS = [
    {
        "name": "Paddock_ROI",
        "color": (0, 255, 0),       # Yeşil
        "description": "Ana padok alanı — tüm çevre"
    },
    {
        "name": "Feeding_ROI",
        "color": (0, 165, 255),     # Turuncu
        "description": "Arka yemlik kafes alanı"
    },
    {
        "name": "Resting_ROI",
        "color": (255, 0, 0),       # Mavi
        "description": "Orta zemin — yatma/dinlenme alanı"
    }
]


class ROISelector:
    """Fare ile interaktif çokgen ROI çizim aracı."""

    def __init__(self, image_path: str, config_dir: str = "config"):
        self.image_path = image_path
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            raise FileNotFoundError(f"Görüntü yüklenemedi: {image_path}")

        self.image_h, self.image_w = self.original_image.shape[:2]
        logger.info(f"Görüntü yüklendi: {image_path} ({self.image_w}x{self.image_h})")

        self.current_points: list[list[int]] = []
        self.regions: dict = {}
        self.current_roi_idx: int = 0
        self.drawing: bool = True
        self.window_name = "BovineVision-AI — ROI Selector"

    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        """Fare olaylarını işler: sol tık = nokta ekle, sağ tık = geri al."""
        if not self.drawing:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append([x, y])
            logger.debug(f"Nokta eklendi: ({x}, {y}) — Toplam: {len(self.current_points)}")
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.current_points:
                removed = self.current_points.pop()
                logger.debug(f"Nokta silindi: ({removed[0]}, {removed[1]})")

    def _draw_overlay(self) -> np.ndarray:
        """Mevcut çizimleri ve tamamlanmış bölgeleri gösterir."""
        overlay = self.original_image.copy()

        # Tamamlanmış bölgeleri çiz (yarı saydam)
        for region_name, region_data in self.regions.items():
            pts = np.array(region_data["points"], dtype=np.int32)
            color = tuple(region_data["color_display"])
            # Yarı saydam dolgu
            filled = overlay.copy()
            cv2.fillPoly(filled, [pts], color)
            cv2.addWeighted(filled, 0.3, overlay, 0.7, 0, overlay)
            # Kenar çizgisi
            cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)
            # Bölge adı
            centroid = pts.mean(axis=0).astype(int)
            cv2.putText(overlay, region_name, tuple(centroid),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Aktif çizim noktalarını göster
        if self.current_points:
            roi_def = ROI_DEFINITIONS[self.current_roi_idx]
            color = roi_def["color"]
            pts = np.array(self.current_points, dtype=np.int32)

            # Noktaları çiz
            for i, pt in enumerate(self.current_points):
                cv2.circle(overlay, tuple(pt), 5, color, -1)
                cv2.putText(overlay, str(i + 1), (pt[0] + 8, pt[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Çizgileri bağla
            if len(self.current_points) > 1:
                cv2.polylines(overlay, [pts], isClosed=False, color=color, thickness=2)

            # Yarı saydam önizleme (3+ nokta)
            if len(self.current_points) >= 3:
                filled = overlay.copy()
                cv2.fillPoly(filled, [pts], color)
                cv2.addWeighted(filled, 0.2, overlay, 0.8, 0, overlay)

        # Bilgi paneli (üst kısım)
        self._draw_info_bar(overlay)

        return overlay

    def _draw_info_bar(self, image: np.ndarray) -> None:
        """Üst kısıma bilgi çubuğu çizer."""
        bar_h = 60
        cv2.rectangle(image, (0, 0), (self.image_w, bar_h), (30, 30, 30), -1)

        if self.current_roi_idx < len(ROI_DEFINITIONS):
            roi_def = ROI_DEFINITIONS[self.current_roi_idx]
            text = f"[{self.current_roi_idx + 1}/{len(ROI_DEFINITIONS)}] {roi_def['name']}: {roi_def['description']}"
            color = roi_def["color"]
        else:
            text = "Tüm bölgeler tamamlandı!"
            color = (0, 255, 0)

        cv2.putText(image, text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(image, "Sol Tik=Nokta Ekle | Sag Tik=Geri Al | ENTER=Tamamla | ESC=Iptal",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    def run(self) -> dict | None:
        """Ana ROI çizim döngüsünü çalıştırır. Başarılıysa config dict döner."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, min(self.image_w, 1280), min(self.image_h, 720))
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        logger.info("ROI çizim aracı başlatıldı. Bölgeleri sırayla çizin.")

        while self.current_roi_idx < len(ROI_DEFINITIONS):
            roi_def = ROI_DEFINITIONS[self.current_roi_idx]
            logger.info(f"\n>>> Şimdi çiz: {roi_def['name']} — {roi_def['description']}")
            self.current_points = []
            self.drawing = True

            while True:
                overlay = self._draw_overlay()
                cv2.imshow(self.window_name, overlay)
                key = cv2.waitKey(30) & 0xFF

                if key == 27:  # ESC
                    logger.warning("İşlem kullanıcı tarafından iptal edildi.")
                    cv2.destroyAllWindows()
                    return None

                elif key == 13:  # ENTER
                    if len(self.current_points) < 3:
                        logger.warning("En az 3 nokta gerekli! Çizime devam edin.")
                        continue

                    self.regions[roi_def["name"]] = {
                        "type": "polygon",
                        "points": self.current_points.copy(),
                        "color_display": list(roi_def["color"])
                    }
                    logger.success(
                        f"{roi_def['name']} tamamlandı — {len(self.current_points)} nokta"
                    )
                    self.drawing = False
                    self.current_roi_idx += 1
                    break

        cv2.destroyAllWindows()

        # Config oluştur ve kaydet
        config = self._build_config()
        self._save_config(config)
        return config

    def _build_config(self) -> dict:
        """ROI config sözlüğünü oluşturur."""
        return {
            "camera_id": "Dam-1",
            "reference_image": self.image_path,
            "image_resolution": [self.image_w, self.image_h],
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "regions": self.regions
        }

    def _save_config(self, config: dict) -> None:
        """Config'i JSON dosyasına kaydeder."""
        config_path = self.config_dir / "roi_config.json"
        config_path.write_text(
            json.dumps(config, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        logger.success(f"ROI config kaydedildi: {config_path}")


def main():
    """ROI Selector'ı çalıştırır."""
    reference_image = os.path.join("assets", "cam1_reference.jpg")

    if not os.path.exists(reference_image):
        logger.error(
            f"Referans görüntü bulunamadı: {reference_image}\n"
            f"Lütfen iVMS-4200'den bir ekran görüntüsü alıp "
            f"'{reference_image}' olarak kaydedin."
        )
        return

    selector = ROISelector(reference_image)
    config = selector.run()

    if config:
        logger.success("ROI seçimi başarıyla tamamlandı!")
        logger.info(f"Bölge sayısı: {len(config['regions'])}")
        for name, data in config["regions"].items():
            logger.info(f"  {name}: {len(data['points'])} nokta")
    else:
        logger.error("ROI seçimi iptal edildi veya başarısız oldu.")


if __name__ == "__main__":
    main()
