import numpy as np
import cv2
import torch
from loguru import logger

# Cutie Core Imports
try:
    from cutie.inference.inference_core import InferenceCore
    from cutie.utils.get_default_model import get_default_model
except ImportError:
    logger.error("Cutie modülü bulunamadı. Lütfen 'pip install -e src/stage3_tracking/Cutie' komutunu çalıştırın.")

class CutieTracker:
    """
    Cutie (VOS) algoritmasını kullanan ve pikseller üzerinden inekleri takip eden sınıf.
    İlk karede (Initialization) YOLO maskelerine ihtiyaç duyar.
    """
    
    def __init__(self, max_internal_size=480):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Cutie Tracker yükleniyor... (Cihaz: {self.device})")
        
        self.is_initialized = False
        self.processor = None
        self.object_ids = []
        
        try:
            # Birden fazla video işlerken Hydra'nın çökmemsi için önceki state'i temizle
            try:
                from hydra.core.global_hydra import GlobalHydra
                GlobalHydra.instance().clear()
            except ImportError:
                pass
                
            self.cutie_model = get_default_model()
            self.cutie_model.to(self.device)
            self.cutie_model.eval()
            self.cfg = self.cutie_model.cfg
            self.max_internal_size = max_internal_size
            
            logger.success("Cutie (SOTA VOS) modeli başarıyla yüklendi.")
        except Exception as e:
            logger.error(f"Cutie model yüklenemedi: {e}")
            self.cutie_model = None

    def initialize(self, frame: np.ndarray, detections: list[dict]) -> bool:
        """
        Sistemi YOLO'dan gelen ilk inek maskeleriyle başlatır.
        
        Args:
            frame: İlk video karesi (BGR)
            detections: detector.py'den gelen liste (maske ve id içermeli)
        """
        if not self.cutie_model or not detections:
            return False
            
        self.processor = InferenceCore(self.cutie_model, cfg=self.cfg)
        self.processor.max_internal_size = self.max_internal_size
        
        H, W = frame.shape[:2]
        multi_mask = np.zeros((H, W), dtype=np.uint8)
        
        self.object_ids = []
        for i, det in enumerate(detections):
            # Cutie objeleri 1'den başlar (0 = Arkaplan)
            obj_id = i + 1
            cow_id = det.get("id", obj_id) 
            self.object_ids.append((obj_id, cow_id))
            
            mask = det.get("mask")
            if mask is not None:
                multi_mask[mask > 0] = obj_id
            else:
                # Maske gelmediyse bounding box'ı kullan (Cutie için son çare)
                x1, y1, x2, y2 = det["bbox"]
                cv2.ellipse(multi_mask, ((x1+x2)//2, (y1+y2)//2), ((x2-x1)//2, (y2-y1)//2), 0, 0, 360, obj_id, -1)
                
        # PyTorch Tensor Dönüşümü
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().to(self.device) / 255.0
        mask_tensor = torch.from_numpy(multi_mask).to(self.device)
        
        # Cutie'yi nesne listesiyle başlat
        objects_to_track = [obj[0] for obj in self.object_ids]
        with torch.no_grad():
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                self.processor.step(image_tensor, mask_tensor, objects=objects_to_track)
            
        self.is_initialized = True
        logger.info(f"Cutie Tracker {len(self.object_ids)} inek ile başlatıldı.")
        return True

    def track(self, frame: np.ndarray) -> list[dict]:
        """
        Gerçek zamanlı takip işlemi. Her karede çağrılır.
        Cutie, YOLO olmadan kendi hafızasındaki inekleri piksellerde bulur.
        """
        if not self.is_initialized or not self.processor:
            return []
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().to(self.device) / 255.0
        
        with torch.no_grad():
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                output_prob = self.processor.step(image_tensor)
                output_mask = self.processor.output_prob_to_mask(output_prob)
            
        output_mask_np = output_mask.cpu().numpy() # Şekil: (H, W)
        
        tracked_detections = []
        for obj_id, cow_id in self.object_ids:
            # Cutie'nin bu inek için ürettiği maske alanını al
            obj_pixels = (output_mask_np == obj_id).astype(np.uint8)
            
            # Eğer inek başka ineğin arkasında tamamen kaldıysa veya kadrajdan çıktıysa:
            if np.sum(obj_pixels) < 100:
                continue # Bu karede ineği bulamadık
                
            # Maskeden tekrar bounding box ve centroid çıkartıyoruz
            # Böylece stage4_analytics modülü (Yatma/Yeme analizleri) bozulmadan çalışmaya devam eder
            contours, _ = cv2.findContours(obj_pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                cx = x + w // 2
                cy = y + h # Ayak hizasını merkez alıyoruz
                
                tracked_detections.append({
                    "id": cow_id,
                    "bbox": [x, y, x + w, y + h],
                    "centroid": (cx, cy),
                    "confidence": 1.0, # Cutie bulduysa her zaman emindir (pixel tracking)
                    "aspect_ratio": round(w / float(h), 2) if h > 0 else 0,
                    "bbox_area": w * h,
                    "keypoints": None,
                    "mask": obj_pixels
                })
                
        return tracked_detections
