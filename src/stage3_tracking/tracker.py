"""
BovineVision-AI — Stage 3: Tracker

Kamera sabit olduğu için inekleri öncelikle uzamsal (Mesafe/Centroid) 
olarak takip eder. Eğer inekler birbirine çok yakınsa Re-ID (Kosinüs) benzerliğine bakar.
Böylece gereksiz ID atamalarının önüne geçilir.
"""

import os
import time
from pathlib import Path
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
from collections import deque
from loguru import logger
from scipy.spatial.distance import cosine, euclidean
from scipy.optimize import linear_sum_assignment

class Tracker:
    """Kapalı Dünya + Otomatik Kayıt + Sürekli Öğrenme (EMA) Tracker"""
    
    def __init__(self, siamese_model_path=None, max_distance: float = 600.0, max_lost_frames: int = 30):
        self.max_dist = max_distance
        self.max_lost = max_lost_frames
        self.strict_spatial_dist = 400.0
        self.siamese_threshold = 0.50
        
        self.isolation_dist = 120.0      # Etrafında en az 120 px boşluk olmalı (Hızlı kayıt için düşürüldü)
        self.enrollment_frames = 3       # Pipeline 1 FPS çalıştığı için 3 frame = 3 Saniye demek
        self.ema_alpha = 0.05            # Sürekli öğrenme hızı (Eski hafıza %95, yeni görüntü %5)
        self.expected_herd_size = 4      # Çiftlikteki beklenen inek sayısı (Sürü Kilidi)
        
        self.active_tracks: dict[int, dict] = {}
        self.unknown_tracks: dict[int, dict] = {} # Otomatik kayıt bekleme odası
        self.gallery: dict[int, np.ndarray] = {}
        
        self.next_id = 1
        self.unknown_next_id = 1000
        self.dataset_root = "data/dataset_siamese"
        
        # Siamese model loading
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.siamese = None
        if siamese_model_path:
            try:
                from src.stage3_tracking.siamese_net import CowSiameseNet
                self.siamese = CowSiameseNet(embedding_dim=128, pretrained=False).to(self.device)
                self.siamese.load_state_dict(torch.load(siamese_model_path, map_location=self.device))
                self.siamese.eval()
                
                self.transform = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                logger.success("Siamese Re-ID modeli yüklendi.")
                self._build_gallery(self.dataset_root)
            except Exception as e:
                logger.error(f"Siamese modeli yüklenemedi: {e}")

    def _build_gallery(self, dataset_path: str):
        root = Path(dataset_path)
        if not root.exists(): root.mkdir(parents=True, exist_ok=True)
            
        max_id = 0
        for folder in root.iterdir():
            if not folder.is_dir() or not folder.name.startswith("cow"): continue
            
            try: cow_id = int(folder.name.replace("cow", ""))
            except ValueError: continue
            
            max_id = max(max_id, cow_id)
            features = []
            for img_path in list(folder.glob("*.jpg")) + list(folder.glob("*.png")):
                try:
                    img = Image.open(img_path).convert("RGB")
                    tensor = self.transform(img).unsqueeze(0).to(self.device)
                    with torch.no_grad(): feat = self.siamese(tensor)
                    features.append(feat.cpu().numpy()[0])
                except Exception: pass
                    
            if features:
                self.gallery[cow_id] = np.mean(np.array(features), axis=0)
                
        self.next_id = max_id + 1
        logger.success(f"Dinamik Galeri oluşturuldu. Tanımlı inekler: {list(self.gallery.keys())}")

    def _extract_feature(self, frame, bbox) -> np.ndarray:
        if not self.siamese: return None
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1: return None
        
        crop = frame[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(crop_rgb)
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.siamese(tensor)
        return feat.cpu().numpy()[0], crop

    def _compute_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        if feat1 is None or feat2 is None: return 0.0
        return max(0.0, min(1.0 - cosine(feat1, feat2), 1.0))

    def _check_isolated(self, target_idx: int, detections: list[dict]) -> bool:
        """Kutunun etrafında isolation_dist piksel çapında başka kutu var mı kontrol eder."""
        target_c = detections[target_idx]["centroid"]
        for i, det in enumerate(detections):
            if i == target_idx: continue
            if euclidean(target_c, det["centroid"]) < self.isolation_dist:
                return False
        return True

    def update(self, frame: np.ndarray, detections: list[dict]) -> list[dict]:
        if not detections:
            for tracks in [self.active_tracks, self.unknown_tracks]:
                for trk_id in list(tracks.keys()):
                    tracks[trk_id]["lost_frames"] += 1
                    if tracks[trk_id]["lost_frames"] > self.max_lost:
                        del tracks[trk_id]
            return []
            
        unassigned_dets = list(range(len(detections)))
        assigned_pairs = [] # (det_idx, trk_id, is_unknown_track)
        
        # AŞAMA 1: Uzamsal (Spatial) Eşleştirme (Hem Aktif Hem Bilinmeyenler İçin)
        all_tracks = list(self.active_tracks.keys()) + list(self.unknown_tracks.keys())
        if unassigned_dets and all_tracks:
            dist_matrix = np.zeros((len(detections), len(all_tracks)))
            for i, det in enumerate(detections):
                for j, trk_id in enumerate(all_tracks):
                    trk_dict = self.active_tracks if trk_id in self.active_tracks else self.unknown_tracks
                    dist_matrix[i, j] = euclidean(det["centroid"], trk_dict[trk_id]["last_centroid"])
            
            for i in range(len(detections)):
                for j, trk_id in enumerate(all_tracks):
                    if dist_matrix[i, j] < self.strict_spatial_dist:
                        if np.sum(dist_matrix[i, :] < self.strict_spatial_dist) == 1 and \
                           np.sum(dist_matrix[:, j] < self.strict_spatial_dist) == 1:
                            is_unk = trk_id in self.unknown_tracks
                            assigned_pairs.append((i, trk_id, is_unk))
                            
        for i, trk_id, _ in assigned_pairs:
            if i in unassigned_dets: unassigned_dets.remove(i)

        # AŞAMA 2: Gallery Feature Eşleştirme (Yalnızca Galeri ID'leri İçin)
        if unassigned_dets and self.gallery:
            # Hangi galeri ID'leri şu an atanmamış?
            assigned_active = [t for _, t, is_u in assigned_pairs if not is_u]
            free_gallery_ids = [g_id for g_id in self.gallery.keys() if g_id not in assigned_active]
            
            if free_gallery_ids:
                cost_matrix = np.zeros((len(unassigned_dets), len(free_gallery_ids)))
                det_features = {}
                
                for idx, i in enumerate(unassigned_dets):
                    res = self._extract_feature(frame, detections[i]["bbox"])
                    feat = res[0] if res else None
                    det_features[i] = feat
                    
                    for jdx, g_id in enumerate(free_gallery_ids):
                        trk_feat = self.gallery[g_id]
                        if g_id in self.active_tracks:
                            if euclidean(detections[i]["centroid"], self.active_tracks[g_id]["last_centroid"]) > self.max_dist:
                                cost_matrix[idx, jdx] = 1000.0
                                continue
                        sim = self._compute_similarity(feat, trk_feat)
                        cost_matrix[idx, jdx] = 1.0 - sim
                        
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                for r, c in zip(row_ind, col_ind):
                    if cost_matrix[r, c] < 1000.0 and (1.0 - cost_matrix[r, c]) >= self.siamese_threshold:
                        assigned_pairs.append((unassigned_dets[r], free_gallery_ids[c], False))

        # Atamaları Uygula ve Kalanları Bilinmeyen Yap
        for i, trk_id, is_unk in assigned_pairs:
            if i in unassigned_dets: unassigned_dets.remove(i)

        # AŞAMA 3: Yeni Bilinmeyen (Unknown) Tespitler
        for i in unassigned_dets:
            u_id = self.unknown_next_id
            self.unknown_next_id += 1
            assigned_pairs.append((i, u_id, True))
            self.unknown_tracks[u_id] = {
                "lost_frames": 0, "last_centroid": detections[i]["centroid"],
                "frames_alive": 0, "crops": []
            }

        # Sürekli Öğrenme (Continuous Learning) & Otomatik Kayıt İşlemleri
        tracked_detections = []
        final_assigned_active = set()
        final_assigned_unknown = set()
        
        for i, trk_id, is_unk in assigned_pairs:
            det = detections[i]
            is_isolated = self._check_isolated(i, detections)
            
            if not is_unk:
                # BİLİNEN İNEK -> Sürekli Öğrenme (EMA)
                det["id"] = trk_id
                final_assigned_active.add(trk_id)
                
                if trk_id not in self.active_tracks:
                    self.active_tracks[trk_id] = {"lost_frames": 0, "last_centroid": det["centroid"]}
                else:
                    self.active_tracks[trk_id]["lost_frames"] = 0
                    self.active_tracks[trk_id]["last_centroid"] = det["centroid"]
                    
                if is_isolated:
                    res = self._extract_feature(frame, det["bbox"])
                    if res and res[0] is not None:
                        # EMA ile hafızayı organik olarak güncelle
                        self.gallery[trk_id] = (1 - self.ema_alpha) * self.gallery[trk_id] + self.ema_alpha * res[0]
                        
            else:
                # BİLİNMEYEN İNEK -> Bekleme Odası
                det["id"] = -1 # Ekranda ID basma veya 'Unknown' bas
                final_assigned_unknown.add(trk_id)
                
                track_data = self.unknown_tracks[trk_id]
                track_data["lost_frames"] = 0
                track_data["last_centroid"] = det["centroid"]
                track_data["frames_alive"] += 1
                
                if is_isolated and len(track_data["crops"]) < 5:
                    res = self._extract_feature(frame, det["bbox"])
                    if res and res[0] is not None:
                        track_data["crops"].append({"feat": res[0], "img": res[1]})
                
                # Terfi Zamanı! (Auto-Enrollment veya İnceleme)
                if track_data["frames_alive"] >= self.enrollment_frames and len(track_data["crops"]) >= 2:
                    if len(self.gallery) < self.expected_herd_size:
                        # --- NORMAL OTOMATİK KAYIT ---
                        new_cow_id = self.next_id
                        self.next_id += 1
                        
                        # Galeriyi oluştur
                        feats = [c["feat"] for c in track_data["crops"]]
                        self.gallery[new_cow_id] = np.mean(np.array(feats), axis=0)
                        
                        # Kayıt Klasörüne kaydet (Kalıcı olması için)
                        save_dir = Path(self.dataset_root) / f"cow{new_cow_id}"
                        save_dir.mkdir(parents=True, exist_ok=True)
                        for idx_crop, c in enumerate(track_data["crops"]):
                            cv2.imwrite(str(save_dir / f"auto_{int(time.time())}_{idx_crop}.jpg"), c["img"])
                        
                        # Bilinenlere transfer et
                        self.active_tracks[new_cow_id] = {"lost_frames": 0, "last_centroid": det["centroid"]}
                        del self.unknown_tracks[trk_id]
                        final_assigned_unknown.remove(trk_id)
                        final_assigned_active.add(new_cow_id)
                        det["id"] = new_cow_id
                        
                        logger.success(f"!!! YENİ İNEK KAYDEDİLDİ !!! ID: {new_cow_id} galeriye eklendi.")
                    else:
                        # --- KAPASİTE DOLU (SÜRÜ KİLİDİ) -> İNCELEME KLASÖRÜ ---
                        save_dir = Path(self.dataset_root) / "unassigned_review"
                        save_dir.mkdir(parents=True, exist_ok=True)
                        for idx_crop, c in enumerate(track_data["crops"]):
                            cv2.imwrite(str(save_dir / f"review_pose_{int(time.time())}_{idx_crop}.jpg"), c["img"])
                            
                        logger.warning("Bilinmeyen bir poz yakalandı! Kapasite dolu olduğu için 'unassigned_review' klasörüne atıldı.")
                        
                        # Sürekli aynı pozu kaydetmemesi için Unknown Track'i hafızadan sil
                        del self.unknown_tracks[trk_id]
                        final_assigned_unknown.remove(trk_id)
                        det["id"] = -1

            tracked_detections.append(det)

        # Atanamayanları Eskit
        for t_dict, final_set in [(self.active_tracks, final_assigned_active), (self.unknown_tracks, final_assigned_unknown)]:
            for t_id in list(t_dict.keys()):
                if t_id not in final_set:
                    t_dict[t_id]["lost_frames"] += 1
                    if t_dict[t_id]["lost_frames"] > self.max_lost:
                        del t_dict[t_id]
                        
        return tracked_detections
