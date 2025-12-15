import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Optional, Tuple


class YOLODetector:
    """
    YOLO-based fish detector wrapper.
    Supports YOLOv8/v10/v11 models trained for single-class fish detection.
    """
    
    def __init__(
        self,
        model_path: str,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.6,
        imgsz: int = 832,
        device: str = '0'
    ):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to trained YOLO model weights (.pt file)
            conf_thresh: Confidence threshold for detections
            iou_thresh: IoU threshold for NMS
            imgsz: Input image size for inference (must be multiple of 32)
            device: Device to run inference on ('0', 'cpu', etc.)
        """
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.device = device
        
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect fish in a single frame.
        
        Args:
            frame: Input frame (BGR format, shape: [H, W, 3])
            
        Returns:
            List of detection dictionaries, each containing:
                - bbox: [x1, y1, x2, y2] in pixel coordinates
                - conf: confidence score (0-1)
                - cls: class id (always 0 for fish)
        """
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
            stream=False
        )[0]
        
        detections = []
        if results.boxes is not None:
            for box in results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                
                detections.append({
                    'bbox': np.array([x1, y1, x2, y2], dtype=np.float32),
                    'conf': conf,
                    'cls': cls
                })
        
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Detect fish in a batch of frames (more efficient for batch processing).
        
        Args:
            frames: List of input frames
            
        Returns:
            List of detection lists (one per frame)
        """
        results_list = self.model.predict(
            source=frames,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
            stream=False
        )
        
        batch_detections = []
        for results in results_list:
            detections = []
            if results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': np.array([x1, y1, x2, y2], dtype=np.float32),
                        'conf': conf,
                        'cls': cls
                    })
            batch_detections.append(detections)
        
        return batch_detections
    
    def update_thresholds(self, conf_thresh: Optional[float] = None, 
                         iou_thresh: Optional[float] = None):
        """
        Update detection thresholds dynamically.
        
        Args:
            conf_thresh: New confidence threshold
            iou_thresh: New IoU threshold for NMS
        """
        if conf_thresh is not None:
            self.conf_thresh = conf_thresh
        if iou_thresh is not None:
            self.iou_thresh = iou_thresh

