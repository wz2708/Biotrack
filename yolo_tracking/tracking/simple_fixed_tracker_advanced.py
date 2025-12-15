"""
Simple Fixed Tracker - Removed Kalman Filter, using simple and reliable motion estimation

For fast and agile fish, Kalman filter's linear motion model is not suitable.
This version uses:
1. Simple velocity estimation (average displacement of recent frames)
2. Conservative prediction (limit maximum movement distance)
3. Mainly rely on area + position matching, rather than motion prediction
"""

import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple
from scipy.optimize import linear_sum_assignment


class SimpleFixedTrack:
    """
    Simple Fixed Track - No Kalman filter, using simple velocity estimation.
    """
    def __init__(self, track_id: int, bbox: np.ndarray, conf: float, frame_id: int):
        self.track_id = track_id
        self.bbox = bbox.copy()
        self.conf = conf
        self.start_frame = frame_id
        self.last_update_frame = frame_id
        self.age = 0
        self.hits = 1
        self.misses = 0
        
        # Trajectory history (for velocity estimation and smoothing)
        self.bbox_history = [bbox.copy()]
        self.center_history = []  # Center point history
        self.max_history = 5
        
        # Initialize center point
        center = self._get_center(bbox)
        self.center_history.append(center)
        
        # Store last update center for distance checking (prevents using drifted prediction)
        self.last_update_center = center.copy()
        # Store recent update centers for better position estimation when lost
        self.recent_update_centers = [center.copy()]  # Last few known positions
        self.max_recent_centers = 5
        
        # Area tracking: use initial mask area (first frame fixed value) for matching
        self.initial_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])  # Fallback to bbox area
        self.initial_mask_area = None  # Will be set when frame is available (first frame only)
        self.avg_area = self.initial_area  # Keep for backward compatibility
        self.area_ema_alpha = 0.9  # EMA coefficient for avg_area (not used for matching)
        
        # Simple velocity estimation (no Kalman)
        self.velocity = np.array([0.0, 0.0])  # [vx, vy]
        self.velocity_history = []
        self.max_velocity_history = 3  # Only use last 3 frames for velocity estimation
        
        # Appearance feature (optional, simple color histogram)
        self.feature = None
        self.feature_bins = 16
        
        # ID locking mechanism (prevent ID swaps for confirmed tracks)
        self.is_locked = False
        self.lock_frame = None
        
        # Track overlap history with other tracks for forced separation
        self.overlap_history = {}  # {other_track_id_tuple: [frame_ids where overlapped]}
        
    def _get_center(self, bbox):
        """Get bbox center point"""
        return np.array([
            (bbox[0] + bbox[2]) / 2.0,
            (bbox[1] + bbox[3]) / 2.0
        ])
    
    def predict(self):
        """
        Simple prediction: use average velocity of recent frames, but very conservative.
        For fast swimming fish, prediction is often inaccurate, so limit prediction distance.
        """
        if len(self.center_history) < 2:
            # Not enough history, don't predict
            return self.bbox
        
        # Calculate simple velocity (average displacement of recent 3 frames)
        recent_centers = self.center_history[-min(3, len(self.center_history)):]
        if len(recent_centers) >= 2:
            velocities = [recent_centers[i] - recent_centers[i-1] 
                         for i in range(1, len(recent_centers))]
            self.velocity = np.mean(velocities, axis=0) if velocities else np.array([0.0, 0.0])
        else:
            self.velocity = np.array([0.0, 0.0])
        
        # Very conservative prediction: limit maximum movement distance
        current_center = self._get_center(self.bbox)
        
        # Adjust prediction distance based on miss count
        if self.misses == 0:
            # With detection: allow larger movement (fish may swim fast)
            max_movement = 80.0  # pixels
        elif self.misses <= 3:
            # Short-term miss: medium movement
            max_movement = 50.0
        elif self.misses <= 6:
            # Medium-term miss: small movement
            max_movement = 30.0
        else:
            # Long-term miss: almost no movement
            max_movement = 15.0
        
        # Limit velocity magnitude
        speed = np.linalg.norm(self.velocity)
        if speed > max_movement:
            if speed > 1e-6:
                self.velocity = self.velocity / speed * max_movement
        
        # Predict next position
        predicted_center = current_center + self.velocity
        
        # Keep bbox size unchanged
        w = self.bbox[2] - self.bbox[0]
        h = self.bbox[3] - self.bbox[1]
        
        predicted_bbox = np.array([
            predicted_center[0] - w/2,
            predicted_center[1] - h/2,
            predicted_center[0] + w/2,
            predicted_center[1] + h/2
        ])
        
        self.bbox = predicted_bbox
        return self.bbox
    
    def update_with_detection(self, bbox: np.ndarray, conf: float, frame_id: int, frame: Optional[np.ndarray] = None, enable_reid: bool = False, lock_after_hits: Optional[int] = None):
        """Update track with detection"""
        # Trajectory smoothing: use moving average
        if len(self.bbox_history) > 0:
            alpha = 0.6  # Smoothing coefficient (lower to trust detection more)
            smoothed_bbox = alpha * bbox + (1 - alpha) * self.bbox_history[-1]
            bbox = smoothed_bbox
        
        self.bbox = bbox.copy()
        self.conf = conf
        self.last_update_frame = frame_id
        self.hits += 1
        self.misses = 0
        
        # Lock track if it has enough hits (prevents ID swaps)
        if lock_after_hits is not None and self.hits >= lock_after_hits and not self.is_locked:
            self.is_locked = True
            self.lock_frame = frame_id
        
        # Update trajectory history
        self.bbox_history.append(bbox.copy())
        if len(self.bbox_history) > self.max_history:
            self.bbox_history.pop(0)
        
        # Update center point history
        center = self._get_center(bbox)
        self.center_history.append(center)
        if len(self.center_history) > self.max_history:
            self.center_history.pop(0)
        
        # Update last update center (actual detection position, not prediction)
        self.last_update_center = center.copy()
        # Update recent centers history
        self.recent_update_centers.append(center.copy())
        if len(self.recent_update_centers) > self.max_recent_centers:
            self.recent_update_centers.pop(0)
        
        # Update area (EMA)
        current_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        self.avg_area = self.area_ema_alpha * self.avg_area + (1 - self.area_ema_alpha) * current_area
        
        # Update velocity (based on actual displacement)
        if len(self.center_history) >= 2:
            actual_velocity = center - self.center_history[-2]
            self.velocity_history.append(actual_velocity)
            if len(self.velocity_history) > self.max_velocity_history:
                self.velocity_history.pop(0)
        
        # Update appearance feature if enabled and frame provided
        if enable_reid and frame is not None:
            self.feature = self._extract_feature(frame, bbox, bins=self.feature_bins)
    
    def mark_missed(self):
        """Mark as missed"""
        self.misses += 1
        self.age += 1
    
    def hard_reset(self, bbox: np.ndarray, conf: float, frame_id: int):
        """Hard reset (for recovery)"""
        self.bbox = bbox.copy()
        self.conf = conf
        self.last_update_frame = frame_id
        self.hits += 1
        self.misses = 0
        
        # Update history
        center = self._get_center(bbox)
        self.bbox_history = [bbox.copy()]
        self.center_history = [center]
        self.last_update_center = center.copy()
        self.recent_update_centers = [center.copy()]
        
        # Reset velocity
        self.velocity = np.array([0.0, 0.0])
        self.velocity_history = []
        
        # Update area
        current_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        self.avg_area = 0.7 * self.avg_area + 0.3 * current_area
    
    def get_expected_area(self) -> float:
        """Get expected area (for matching) - use initial mask area (first frame fixed value)"""
        if self.initial_mask_area is not None:
            return self.initial_mask_area
        return self.initial_area  # Use initial bbox area as fallback
    
    def calculate_mask_area(self, bbox: np.ndarray, frame: np.ndarray) -> float:
        """
        Calculate mask area (number of black pixels) within bbox.
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            frame: Original frame (BGR)
            
        Returns:
            Number of black pixels in bbox
        """
        if frame is None:
            return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])  # Fallback to bbox area
        
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        # Extract bbox region
        bbox_region = frame[y1:y2, x1:x2]
        
        # Convert to grayscale
        gray = cv2.cvtColor(bbox_region, cv2.COLOR_BGR2GRAY) if len(bbox_region.shape) == 3 else bbox_region
        
        # Count black pixels (threshold < 50)
        black_pixels = np.sum(gray < 50)
        
        return float(black_pixels)
    
    def extract_feature(self, frame: np.ndarray, bbox: np.ndarray, bins: int = 16) -> Optional[np.ndarray]:
        """
        Extract simple HSV color histogram as appearance feature.
        Returns L2-normalized histogram vector.
        """
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [bins, bins, bins], [0, 180, 0, 256, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist
    
    def to_dict(self) -> Dict:
        return {
            'track_id': self.track_id,
            'bbox': self.bbox.copy(),
            'conf': self.conf,
            'age': self.age,
            'hits': self.hits
        }


class SimpleFixedTracker:
    """
    Simple Fixed Tracker - No Kalman filter, mainly rely on area + position matching.
    
    Core strategies:
    1. No Kalman filter prediction (avoid wrong direction)
    2. Use simple velocity estimation (average displacement of recent frames)
    3. Very conservative prediction (limit maximum movement distance)
    4. Mainly rely on area + position for matching
    5. When track is lost, search in reasonable range, not rely on prediction
    """
    
    def __init__(
        self,
        num_tracks: int = 4,
        high_conf_thresh: float = 0.3,
        low_conf_thresh: float = 0.1,
        match_thresh_high: float = 0.7,
        match_thresh_low: float = 0.1,
        max_distance: float = 50.0,  # For 912x912: ~5.5% of width, reasonable for 50fps
        # Area matching parameters (most important feature)
        area_weight: float = 0.6,  # Area weight (60%)
        area_tolerance: float = 0.4,
        # Fallback parameters
        max_miss_for_intervention: int = 3,  # Earlier intervention
        max_miss_for_recovery: int = 8,  # Earlier recovery
        # Search parameters
        search_radius: float = 150.0,  # Search radius when lost
        # Optional stabilizers (AB test switches)
        enable_new_track_conf_filter: bool = False,
        new_track_min_conf: float = 0.3,
        enable_dedup: bool = False,
        dedup_iou_thresh: float = 0.7,
        enable_hard_cap: bool = False,
        # Optional appearance (ReID-like) using color histogram (lightweight, no model)
        enable_reid: bool = False,
        reid_weight: float = 0.2,
        # ID locking and spatial constraints (prevent ID swaps)
        enable_id_lock: bool = False,
        lock_after_hits: int = 3,  # Lock track after this many hits
        enable_spatial_constraint: bool = False,
        min_swap_distance: float = 100.0,  # Minimum distance to allow ID swap
        # Detection deduplication (pre-process detections before tracking)
        enable_det_dedup: bool = False,
        det_dedup_iou_thresh: float = 0.5,  # IoU threshold for detection deduplication
        # Overlap separation (force separation when tracks overlap for too long)
        enable_overlap_separation: bool = False,
        overlap_iou_thresh: float = 0.3,  # IoU threshold to consider overlap
        overlap_duration_frames: int = 50,  # Frames (1 second at 50fps) to trigger separation
    ):
        self.num_tracks = num_tracks
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.match_thresh_high = match_thresh_high
        self.match_thresh_low = match_thresh_low
        self.max_distance = max_distance
        self.enable_new_track_conf_filter = enable_new_track_conf_filter
        self.new_track_min_conf = new_track_min_conf
        self.enable_dedup = enable_dedup
        self.dedup_iou_thresh = dedup_iou_thresh
        self.enable_hard_cap = enable_hard_cap
        self.enable_reid = enable_reid
        self.reid_weight = reid_weight
        self.enable_id_lock = enable_id_lock
        self.lock_after_hits = lock_after_hits
        self.enable_spatial_constraint = enable_spatial_constraint
        self.min_swap_distance = min_swap_distance
        self.enable_det_dedup = enable_det_dedup
        self.det_dedup_iou_thresh = det_dedup_iou_thresh
        self.enable_overlap_separation = enable_overlap_separation
        self.overlap_iou_thresh = overlap_iou_thresh
        self.overlap_duration_frames = overlap_duration_frames
        
        # Area matching parameters
        self.area_weight = area_weight
        self.area_tolerance = area_tolerance
        
        # Fallback parameters
        self.max_miss_for_intervention = max_miss_for_intervention
        self.max_miss_for_recovery = max_miss_for_recovery
        self.search_radius = search_radius
        
        self.tracks = []
        self.initialized = False
        self.frame_count = 0
    
    def update(self, detections: List[Dict], frame_id: Optional[int] = None, frame: Optional[np.ndarray] = None) -> List[Dict]:
        """Update tracker
        
        Args:
            detections: List of detections
            frame_id: Current frame ID
            frame: Original frame (BGR) for mask area calculation
        """
        if frame_id is None:
            frame_id = self.frame_count
        self.frame_count += 1
        
        # Store frame for mask area calculation
        self.current_frame = frame
        
        # Pre-process detections: deduplication if enabled
        if self.enable_det_dedup and len(detections) > 1:
            detections = self._deduplicate_detections(detections)
        
        # Initialize
        if not self.initialized:
            self._initialize_tracks(detections, frame_id)
            if self.enable_dedup:
                self._deduplicate_tracks()
            if self.enable_hard_cap:
                self._enforce_max_tracks()
            return self._get_output()
        
        # Predict all tracks (using simple velocity estimation)
        for track in self.tracks:
            track.predict()
        
        # Handle empty detections
        if len(detections) == 0:
            for track in self.tracks:
                track.mark_missed()
            if self.enable_dedup:
                self._deduplicate_tracks()
            if self.enable_hard_cap:
                self._enforce_max_tracks()
            return self._get_output()
        
        # ========== Two-stage matching ==========
        
        # Stage 1: High confidence matching
        dets_high = [d for d in detections if d['conf'] > self.high_conf_thresh]
        if len(dets_high) > 0:
            det_features = None
            if self.enable_reid and self.current_frame is not None:
                det_features = [track.extract_feature(self.current_frame, d['bbox'], bins=track.feature_bins) for d in dets_high]
            matches_high, unmatched_tracks_high = self._associate_area_based(
                self.tracks, dets_high, self.match_thresh_high, det_features=det_features, reid_weight=self.reid_weight if self.enable_reid else 0.0
            )
            
            # Update matched tracks
            for track_idx, det_idx in matches_high:
                track = self.tracks[track_idx]
                det_bbox = dets_high[det_idx]['bbox']
                if self.enable_new_track_conf_filter and dets_high[det_idx]['conf'] < self.new_track_min_conf:
                    continue
                # Calculate mask area if frame is available (only set initial_mask_area once)
                if self.current_frame is not None and track.initial_mask_area is None:
                    mask_area = track.calculate_mask_area(det_bbox, self.current_frame)
                    if mask_area > 0:
                        track.initial_mask_area = mask_area
                
                track.update_with_detection(
                    det_bbox,
                    dets_high[det_idx]['conf'],
                    frame_id,
                    lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                )
        else:
            unmatched_tracks_high = list(range(len(self.tracks)))
        
        # Stage 1.5: Active track rescue
        if len(unmatched_tracks_high) > 0:
            active_unmatched = [idx for idx in unmatched_tracks_high 
                              if self.tracks[idx].misses <= 1]
            
            if len(active_unmatched) > 0:
                used_dets_high = set([det_idx for _, det_idx in matches_high])
                remaining_dets = [d for i, d in enumerate(detections) 
                                if i not in used_dets_high and d['conf'] > 0.05]
                
                if len(remaining_dets) > 0:
                    active_tracks = [self.tracks[idx] for idx in active_unmatched]
                    det_features_rescue = None
                    if self.enable_reid and self.current_frame is not None:
                        det_features_rescue = [track.extract_feature(self.current_frame, d['bbox'], bins=track.feature_bins) for d in remaining_dets]
                    matches_rescue, still_unmatched = self._associate_area_based(
                        active_tracks, remaining_dets, 0.3, use_area_strict=False,
                        det_features=det_features_rescue,
                        reid_weight=self.reid_weight if self.enable_reid else 0.0
                    )
                    
                    for local_idx, det_idx in matches_rescue:
                        track_idx = active_unmatched[local_idx]
                        track = self.tracks[track_idx]
                        det_bbox = remaining_dets[det_idx]['bbox']
                        if self.enable_new_track_conf_filter and remaining_dets[det_idx]['conf'] < self.new_track_min_conf:
                            continue
                        # Set initial_mask_area if not set yet
                        if self.current_frame is not None and track.initial_mask_area is None:
                            mask_area = track.calculate_mask_area(det_bbox, self.current_frame)
                            if mask_area > 0:
                                track.initial_mask_area = mask_area
                        track.update_with_detection(
                            det_bbox,
                            remaining_dets[det_idx]['conf'],
                            frame_id,
                            lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                        )
                    
                    rescued_track_indices = [active_unmatched[local_idx] 
                                           for local_idx, _ in matches_rescue]
                    unmatched_tracks_high = [idx for idx in unmatched_tracks_high 
                                            if idx not in rescued_track_indices]
        
        # Stage 2: Low confidence matching
        dets_low = [d for d in detections 
                   if self.low_conf_thresh < d['conf'] <= self.high_conf_thresh]
        
        if len(dets_low) > 0 and len(unmatched_tracks_high) > 0:
            unmatched_tracks_list = [self.tracks[i] for i in unmatched_tracks_high]
            det_features_low = None
            if self.enable_reid and self.current_frame is not None:
                det_features_low = [track.extract_feature(self.current_frame, d['bbox'], bins=track.feature_bins) for d in dets_low]
            matches_low, final_unmatched = self._associate_area_based(
                unmatched_tracks_list, dets_low, self.match_thresh_low,
                det_features=det_features_low,
                reid_weight=self.reid_weight if self.enable_reid else 0.0
            )
            
            for local_idx, det_idx in matches_low:
                track_idx = unmatched_tracks_high[local_idx]
                track = self.tracks[track_idx]
                det_bbox = dets_low[det_idx]['bbox']
                if self.enable_new_track_conf_filter and dets_low[det_idx]['conf'] < self.new_track_min_conf:
                    continue
                # Set initial_mask_area if not set yet
                if self.current_frame is not None and track.initial_mask_area is None:
                    mask_area = track.calculate_mask_area(det_bbox, self.current_frame)
                    if mask_area > 0:
                        track.initial_mask_area = mask_area
                track.update_with_detection(
                    det_bbox,
                    dets_low[det_idx]['conf'],
                    frame_id,
                    lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                )
            
            for local_idx in final_unmatched:
                track_idx = unmatched_tracks_high[local_idx]
                self.tracks[track_idx].mark_missed()
        else:
            for track_idx in unmatched_tracks_high:
                self.tracks[track_idx].mark_missed()
        
        # ========== Fallback mechanisms ==========
        
        # Fallback 1: Early intervention (based on area + position search, not rely on prediction)
        self._early_intervention_area_based(detections, frame_id)
        
        # Fallback 2: Forced recovery - try every frame for long-lost tracks
        # Don't wait for anomaly detection, actively try to recover
        long_lost_tracks = [i for i, track in enumerate(self.tracks) 
                           if track.misses > self.max_miss_for_recovery]
        if len(long_lost_tracks) > 0:
            self._forced_recovery_area_based(detections, long_lost_tracks, frame_id)
        
        # Fallback 3: Detect and fix duplicate bboxes on same object
        self._detect_and_fix_duplicate_assignments(detections, frame_id)
        
        # Optional dedup and hard cap
        if self.enable_dedup:
            self._deduplicate_tracks()
        if self.enable_hard_cap:
            self._enforce_max_tracks()
        
        # Check for long-term overlaps and force separation
        if self.enable_overlap_separation:
            self._check_and_separate_overlaps(frame_id, detections)
        
        return self._get_output()
    
    def _associate_area_based(
        self, 
        tracks: List[SimpleFixedTrack], 
        detections: List[Dict], 
        iou_thresh: float,
        use_area_strict: bool = True,
        det_features: Optional[List[Optional[np.ndarray]]] = None,
        reid_weight: float = 0.0
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        """
        Area-based matching: mainly rely on area + position, not motion prediction.
        """
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks)))
        
        cost_matrix = np.zeros((len(tracks), len(detections)))
        
        for i, track in enumerate(tracks):
            track_bbox = track.bbox
            # CRITICAL: Use last_update_center if track has misses (prevent using drifted prediction)
            if track.misses > 0:
                track_center = track.last_update_center
            else:
                track_center = self._get_center(track_bbox)
            track_area = track.get_expected_area()
            
            for j, det in enumerate(detections):
                det_bbox = det['bbox']
                det_center = self._get_center(det_bbox)
                # Calculate mask area if frame is available, otherwise use bbox area
                if self.current_frame is not None:
                    det_area = tracks[i].calculate_mask_area(det_bbox, self.current_frame)
                    if det_area == 0:  # Fallback to bbox area if mask area is 0
                        det_area = (det_bbox[2] - det_bbox[0]) * (det_bbox[3] - det_bbox[1])
                else:
                    det_area = (det_bbox[2] - det_bbox[0]) * (det_bbox[3] - det_bbox[1])
                
                # CRITICAL: Hard distance limit - reject if too far
                dist = np.linalg.norm(track_center - det_center)
                if dist > self.max_distance:
                    cost_matrix[i, j] = 10.0  # Very high cost to reject
                    continue
                
                # ID Locking: If track is locked, require very strict conditions to reassign
                if self.enable_id_lock and track.is_locked:
                    # For locked tracks, require:
                    # 1. Very close distance (< max_distance * 0.5)
                    # 2. High IoU (> 0.5)
                    # 3. Good area match
                    if dist > self.max_distance * 0.5:
                        cost_matrix[i, j] = 10.0  # Reject if too far
                        continue
                    iou = self._compute_iou(track_bbox, det_bbox)
                    if iou < 0.5:
                        cost_matrix[i, j] = 10.0  # Reject if IoU too low
                        continue
                    # Area must match well
                    if track_area > 0:
                        area_ratio = det_area / track_area
                        if area_ratio < 0.5 or area_ratio > 2.0:
                            cost_matrix[i, j] = 10.0  # Reject if area mismatch
                            continue
                
                # Spatial constraint: Prevent ID swaps between distant tracks
                if self.enable_spatial_constraint:
                    # Check if this detection is closer to another track
                    for other_idx, other_track in enumerate(tracks):
                        if other_idx == i:
                            continue
                        other_center = other_track.last_update_center if other_track.misses > 0 else self._get_center(other_track.bbox)
                        dist_to_other = np.linalg.norm(det_center - other_center)
                        dist_to_current = dist
                        
                        # If detection is much closer to another track and that track is not locked,
                        # penalize this match to prevent ID swap
                        if dist_to_other < dist_to_current * 0.7:  # Detection is 30%+ closer to other track
                            if not (self.enable_id_lock and other_track.is_locked):
                                # Add penalty to prevent swap
                                cost_matrix[i, j] += 2.0  # Significant penalty
                
                # 1. IoU cost (20%)
                iou = self._compute_iou(track_bbox, det_bbox)
                iou_cost = 1.0 - iou
                
                # 2. Center distance cost (20%)
                norm_dist = min(1.0, dist / self.max_distance)
                
                # 3. Area cost (60% - most important feature!)
                if track_area > 0:
                    area_ratio = det_area / track_area
                    if area_ratio > 1.0:
                        area_cost = (area_ratio - 1.0) / (1.0 + self.area_tolerance)
                    else:
                        area_cost = (1.0 / area_ratio - 1.0) / (1.0 + self.area_tolerance)
                    area_cost = min(1.0, area_cost)
                    
                    # Strict area check
                    if use_area_strict:
                        area_diff_ratio = abs(det_area - track_area) / track_area
                        if area_diff_ratio > self.area_tolerance:
                            area_cost = min(1.0, area_cost * 2.0)
                else:
                    area_cost = 0.5
                
                # Combined cost: 20% IoU + 20% distance + 60% Area
                cost = 0.2 * iou_cost + 0.2 * norm_dist + self.area_weight * area_cost
                
                # Optional ReID (appearance) cost: using simple HSV hist similarity
                if reid_weight > 0 and det_features is not None:
                    det_feat = det_features[j]
                    trk_feat = track.feature
                    if det_feat is not None and trk_feat is not None:
                        sim = np.dot(det_feat, trk_feat)
                        # bhatta-like: convert sim to cost; sim in [0,1] approximately after norm
                        reid_cost = 1.0 - sim
                        cost += reid_weight * reid_cost
                
                cost_matrix[i, j] = cost
        
        cost_matrix = np.nan_to_num(cost_matrix, nan=1.0, posinf=1.0, neginf=1.0)
        cost_matrix = np.clip(cost_matrix, 0.0, 10.0)  # Allow high cost for rejection
        
        # Hungarian matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matches = []
        unmatched_tracks = []
        cost_thresh = 1.0 - iou_thresh
        
        for i, j in zip(row_ind, col_ind):
            # Reject matches with very high cost (distance violations)
            if cost_matrix[i, j] >= 5.0:
                unmatched_tracks.append(i)
            elif cost_matrix[i, j] < cost_thresh:
                matches.append((i, j))
            else:
                unmatched_tracks.append(i)
        
        for i in range(len(tracks)):
            if i not in row_ind:
                unmatched_tracks.append(i)
        
        return matches, unmatched_tracks
    
    def _early_intervention_area_based(self, detections: List[Dict], frame_id: int):
        """
        Early intervention: search based on area + position, not rely on motion prediction.
        """
        for track in self.tracks:
            if track.misses in [self.max_miss_for_intervention, 
                              self.max_miss_for_intervention + 1]:
                
                # Use last_update_center if track has misses
                if track.misses > 0:
                    track_center = track.last_update_center
                else:
                    track_center = self._get_center(track.bbox)
                track_area = track.get_expected_area()
                
                best_det = None
                best_score = float('inf')
                
                # Search within search radius
                for det in detections:
                    det_center = self._get_center(det['bbox'])
                    # CRITICAL: Use mask area for matching (consistent with other matching functions)
                    if self.current_frame is not None:
                        det_area = track.calculate_mask_area(det['bbox'], self.current_frame)
                        if det_area == 0:
                            det_area = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
                    else:
                        det_area = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
                    
                    # Use search_radius for early intervention (more lenient than normal matching)
                    dist = np.linalg.norm(track_center - det_center)
                    if dist > self.search_radius:
                        continue
                    
                    # Area check (most important) - using mask area
                    if track_area > 0:
                        area_ratio = det_area / track_area
                        if area_ratio < 0.4 or area_ratio > 2.5:
                            continue
                    
                    # Calculate score: 40% distance + 60% Area
                    dist_score = dist / self.search_radius
                    area_score = abs(1.0 - area_ratio) if track_area > 0 else 0.5
                    score = 0.4 * dist_score + 0.6 * area_score
                    
                    if score < best_score:
                        best_score = score
                        best_det = det
                
                if best_det is not None and best_score < 0.6:
                    # Set initial_mask_area if not set yet
                    if self.current_frame is not None and track.initial_mask_area is None:
                        mask_area = track.calculate_mask_area(best_det['bbox'], self.current_frame)
                        if mask_area > 0:
                            track.initial_mask_area = mask_area
                    track.update_with_detection(
                        best_det['bbox'], 
                        best_det['conf'], 
                        frame_id,
                        lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                    )
    
    def _detect_anomalies(self, frame_id: int) -> List[int]:
        """Detect anomalous tracks"""
        anomalies = []
        
        for i, track in enumerate(self.tracks):
            # Long-term miss
            if track.misses > self.max_miss_for_recovery:
                anomalies.append(i)
                print(f"  [Frame {frame_id}] Anomaly detected - Track {track.track_id}: consecutive misses: {track.misses}")
        
        return anomalies
    
    def _forced_recovery_area_based(
        self, 
        detections: List[Dict], 
        anomaly_indices: List[int], 
        frame_id: int
    ):
        """
        Forced recovery: based on area + position, not rely on prediction.
        """
        if len(detections) == 0:
            return
        
        used_detections = set()
        
        for track_idx in anomaly_indices:
            track = self.tracks[track_idx]
            
            # CRITICAL: Use average of recent update centers for better position estimation
            # This is more accurate than single last_update_center when track has been lost
            if len(track.recent_update_centers) > 0:
                # Use average of recent known positions (more stable)
                track_center = np.mean(track.recent_update_centers, axis=0)
            elif hasattr(track, 'last_update_center'):
                track_center = track.last_update_center
            else:
                track_center = self._get_center(track.bbox)
            
            track_area = track.get_expected_area()
            
            best_det_idx = None
            best_score = float('inf')
            
            for det_idx, det in enumerate(detections):
                if det_idx in used_detections:
                    continue
                
                det_center = self._get_center(det['bbox'])
                # Calculate mask area if frame is available
                if self.current_frame is not None:
                    det_area = track.calculate_mask_area(det['bbox'], self.current_frame)
                    if det_area == 0:
                        det_area = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
                else:
                    det_area = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
                
                # CRITICAL: For forced recovery, use more lenient distance limit
                # Normal matching uses max_distance (strict), but recovery needs to be more flexible
                # Scale distance limit based on how long track has been lost
                dist = np.linalg.norm(track_center - det_center)
                recovery_distance_limit = self.max_distance * (2.0 + track.misses * 0.1)  # Scale with misses
                recovery_distance_limit = min(recovery_distance_limit, self.search_radius)  # Cap at search_radius
                
                if dist > recovery_distance_limit:
                    continue
                
                # Area check - must be reasonable (more lenient for recovery)
                if track_area > 0:
                    area_ratio = det_area / track_area
                    if area_ratio < 0.25 or area_ratio > 4.0:  # More lenient for recovery
                        continue
                
                # Distance score (30%) - normalize by recovery distance limit
                dist_score = min(1.0, dist / recovery_distance_limit)
                
                # Area score (50% - most important!)
                if track_area > 0:
                    area_ratio = det_area / track_area
                    area_score = abs(1.0 - area_ratio)
                else:
                    area_score = 0.5
                
                # Conflict penalty (20%) - check if too close to other tracks
                conflict_penalty = 0
                min_dist_to_others = float('inf')
                for other_idx, other_track in enumerate(self.tracks):
                    if other_idx == track_idx:
                        continue
                    # Use other track's last known position
                    if len(other_track.recent_update_centers) > 0:
                        other_center = np.mean(other_track.recent_update_centers, axis=0)
                    elif hasattr(other_track, 'last_update_center'):
                        other_center = other_track.last_update_center
                    else:
                        other_center = self._get_center(other_track.bbox)
                    
                    dist_to_other = np.linalg.norm(det_center - other_center)
                    min_dist_to_others = min(min_dist_to_others, dist_to_other)
                    
                    if dist_to_other < 80:  # Too close to another track
                        conflict_penalty += (80 - dist_to_other) / 80.0
                
                # Bonus if detection is well-separated from other tracks
                separation_bonus = 0
                if min_dist_to_others > 100:
                    separation_bonus = 0.1  # Small bonus for good separation
                
                final_score = 0.3 * dist_score + 0.5 * area_score + 0.2 * conflict_penalty - separation_bonus
                
                if final_score < best_score:
                    best_score = final_score
                    best_det_idx = det_idx
            
            # CRITICAL: Additional validation before recovery (more lenient for long-lost tracks)
            # For very long losses, be more aggressive in recovery
            recovery_threshold = 0.8 if track.misses < 20 else 0.95  # More lenient for very long losses
            if best_det_idx is not None and best_score < recovery_threshold:
                recovery_bbox = detections[best_det_idx]['bbox']
                recovery_center = self._get_center(recovery_bbox)
                recovery_dist = np.linalg.norm(track_center - recovery_center)
                
                # Validate: Check if recovery position conflicts with other tracks
                # But be more lenient if track has been lost for a long time
                min_separation = 60 if track.misses < 30 else 40  # More lenient for very long losses
                is_valid = True
                conflict_dist = None
                for other_idx, other_track in enumerate(self.tracks):
                    if other_idx == track_idx:
                        continue
                    if len(other_track.recent_update_centers) > 0:
                        other_center = np.mean(other_track.recent_update_centers, axis=0)
                    elif hasattr(other_track, 'last_update_center'):
                        other_center = other_track.last_update_center
                    else:
                        other_center = self._get_center(other_track.bbox)
                    
                    dist_to_other = np.linalg.norm(recovery_center - other_center)
                    if dist_to_other < min_separation:  # Too close to another track
                        # CRITICAL: If match score is very good (< 0.3), allow recovery even if close
                        # This handles the case where two fish are close but we have high confidence match
                        if best_score < 0.3:
                            # Very good match - check if area also matches well
                            if self.current_frame is not None:
                                recovery_mask_area = track.calculate_mask_area(recovery_bbox, self.current_frame)
                                if recovery_mask_area > 0:
                                    track_area = track.get_expected_area()
                                    if track_area > 0:
                                        area_ratio = recovery_mask_area / track_area
                                        # If area matches well (0.5-2.0), allow recovery even if close
                                        if 0.5 <= area_ratio <= 2.0:
                                            is_valid = True  # Override - good match
                                            break
                        
                        is_valid = False
                        conflict_dist = dist_to_other
                        conflict_track_id = other_track.track_id
                        break
                
                if is_valid:
                    # Calculate and set initial mask area if not set yet
                    if self.current_frame is not None and track.initial_mask_area is None:
                        mask_area = track.calculate_mask_area(recovery_bbox, self.current_frame)
                        if mask_area > 0:
                            track.initial_mask_area = mask_area
                    
                    track.hard_reset(
                        recovery_bbox,
                        detections[best_det_idx]['conf'],
                        frame_id
                    )
                    used_detections.add(best_det_idx)
                    print(f"  [Frame {frame_id}] Recovered Track {track.track_id} with score {best_score:.2f}, dist={recovery_dist:.1f}px, misses={track.misses}")
                else:
                    print(f"  [Frame {frame_id}] Rejected recovery for Track {track.track_id}: too close to Track {conflict_track_id} (dist={conflict_dist:.1f}px < {min_separation}px, misses={track.misses}, score={best_score:.2f})")
    
    def _get_center(self, bbox):
        """Get bbox center point"""
        return np.array([
            (bbox[0] + bbox[2]) / 2.0,
            (bbox[1] + bbox[3]) / 2.0
        ])
    
    def _detect_and_fix_duplicate_assignments(self, detections: List[Dict], frame_id: int):
        """
        Detect if two tracks are assigned to the same object (duplicate bboxes).
        If detected, trigger reassignment based on initial mask area.
        
        This handles the case where one track's bbox jumps to another fish,
        causing one fish to have no bbox and another to have two bboxes.
        """
        if len(self.tracks) < 2 or len(detections) == 0:
            return
        
        # Check all pairs of tracks
        for i in range(len(self.tracks)):
            for j in range(i + 1, len(self.tracks)):
                track_i = self.tracks[i]
                track_j = self.tracks[j]
                
                # Skip if either track is lost
                if track_i.misses > 5 or track_j.misses > 5:
                    continue
                
                # Calculate distance between track centers
                center_i = self._get_center(track_i.bbox)
                center_j = self._get_center(track_j.bbox)
                dist = np.linalg.norm(center_i - center_j)
                
                # If two tracks are very close (< 80px), they might be on the same object
                if dist < 80:
                    # Calculate IoU to confirm overlap
                    iou = self._compute_iou(track_i.bbox, track_j.bbox)
                    
                    # If IoU is high (> 0.3), they are likely on the same object
                    if iou > 0.3:
                        # Get expected areas (initial mask areas)
                        area_i = track_i.get_expected_area()
                        area_j = track_j.get_expected_area()
                        
                        # Find the best matching detections for both tracks
                        best_det_i = None
                        best_det_j = None
                        best_det_idx_i = None
                        best_det_idx_j = None
                        best_score_i = float('inf')
                        best_score_j = float('inf')
                        
                        for det_idx, det in enumerate(detections):
                            det_center = self._get_center(det['bbox'])
                            det_dist_i = np.linalg.norm(track_i.last_update_center - det_center)
                            det_dist_j = np.linalg.norm(track_j.last_update_center - det_center)
                            
                            # Calculate mask area for this detection
                            if self.current_frame is not None:
                                det_mask_area = track_i.calculate_mask_area(det['bbox'], self.current_frame)
                            else:
                                det_mask_area = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
                            
                            # Score for track i
                            if det_dist_i < self.max_distance * 2:  # More lenient for reassignment
                                area_ratio_i = det_mask_area / area_i if area_i > 0 else 1.0
                                area_score_i = abs(1.0 - area_ratio_i)
                                dist_score_i = min(1.0, det_dist_i / (self.max_distance * 2))
                                score_i = 0.6 * area_score_i + 0.4 * dist_score_i
                                
                                if score_i < best_score_i:
                                    best_score_i = score_i
                                    best_det_i = det
                                    best_det_idx_i = det_idx
                            
                            # Score for track j
                            if det_dist_j < self.max_distance * 2:
                                area_ratio_j = det_mask_area / area_j if area_j > 0 else 1.0
                                area_score_j = abs(1.0 - area_ratio_j)
                                dist_score_j = min(1.0, det_dist_j / (self.max_distance * 2))
                                score_j = 0.6 * area_score_j + 0.4 * dist_score_j
                                
                                if score_j < best_score_j:
                                    best_score_j = score_j
                                    best_det_j = det
                                    best_det_idx_j = det_idx
                        
                        # If we found better matches and they are different detections
                        if (best_det_i is not None and best_det_j is not None and 
                            best_det_idx_i is not None and best_det_idx_j is not None and
                            best_det_idx_i != best_det_idx_j and 
                            best_score_i < 0.5 and best_score_j < 0.5):
                            
                            # Reassign tracks to their best matching detections
                            print(f"  [Frame {frame_id}] Reassigning: Track {track_i.track_id} and Track {track_j.track_id} were on same object (dist={dist:.1f}px, IoU={iou:.2f})")
                            
                            # Calculate area ratios for logging
                            if self.current_frame is not None:
                                mask_area_i = track_i.calculate_mask_area(best_det_i['bbox'], self.current_frame)
                                mask_area_j = track_j.calculate_mask_area(best_det_j['bbox'], self.current_frame)
                                area_ratio_i = mask_area_i / area_i if area_i > 0 else 0
                                area_ratio_j = mask_area_j / area_j if area_j > 0 else 0
                            else:
                                area_ratio_i = area_ratio_j = 0
                            
                            print(f"    [Frame {frame_id}] Track {track_i.track_id} -> new detection (score={best_score_i:.2f}, area_ratio={area_ratio_i:.2f})")
                            print(f"    [Frame {frame_id}] Track {track_j.track_id} -> new detection (score={best_score_j:.2f}, area_ratio={area_ratio_j:.2f})")
                            
                            track_i.update_with_detection(
                                best_det_i['bbox'], 
                                best_det_i['conf'], 
                                frame_id,
                                lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                            )
                            track_j.update_with_detection(
                                best_det_j['bbox'], 
                                best_det_j['conf'], 
                                frame_id,
                                lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                            )
                            
                            # Set initial mask areas if not set
                            if self.current_frame is not None:
                                if track_i.initial_mask_area is None:
                                    mask_area_i = track_i.calculate_mask_area(best_det_i['bbox'], self.current_frame)
                                    if mask_area_i > 0:
                                        track_i.initial_mask_area = mask_area_i
                                if track_j.initial_mask_area is None:
                                    mask_area_j = track_j.calculate_mask_area(best_det_j['bbox'], self.current_frame)
                                    if mask_area_j > 0:
                                        track_j.initial_mask_area = mask_area_j
                            
                            return  # Only fix one pair per frame
    
    def _deduplicate_tracks(self):
        """Remove highly overlapping tracks, keep the stronger one."""
        if len(self.tracks) <= 1:
            return
        to_remove = set()
        n = len(self.tracks)
        for i in range(n):
            if i in to_remove:
                continue
            for j in range(i + 1, n):
                if j in to_remove:
                    continue
                iou = self._compute_iou(self.tracks[i].bbox, self.tracks[j].bbox)
                if iou >= self.dedup_iou_thresh:
                    ti, tj = self.tracks[i], self.tracks[j]
                    score_i = (ti.hits, ti.conf, -ti.misses)
                    score_j = (tj.hits, tj.conf, -tj.misses)
                    if score_i >= score_j:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
                        break
        if to_remove:
            self.tracks = [t for idx, t in enumerate(self.tracks) if idx not in to_remove]
    
    def _enforce_max_tracks(self):
        """Hard limit the number of tracks to num_tracks."""
        if self.num_tracks is None:
            return
        if len(self.tracks) <= self.num_tracks:
            return
        # Sort by priority: higher hits, higher conf, lower misses
        self.tracks = sorted(
            self.tracks,
            key=lambda t: (t.hits, t.conf, -t.misses),
            reverse=True
        )[: self.num_tracks]
    
    def _deduplicate_detections(self, detections: List[Dict]) -> List[Dict]:
        """
        Remove duplicate detections before tracking.
        If multiple detections have high IoU, keep only the one with highest confidence.
        """
        if len(detections) <= 1:
            return detections
        
        # Sort by confidence (descending)
        sorted_dets = sorted(detections, key=lambda d: d['conf'], reverse=True)
        kept = []
        kept_indices = set()
        
        for i, det_i in enumerate(sorted_dets):
            if i in kept_indices:
                continue
            
            # Check overlap with already kept detections
            is_duplicate = False
            for j, det_j in enumerate(sorted_dets):
                if j >= i or j not in kept_indices:
                    continue
                
                iou = self._compute_iou(det_i['bbox'], det_j['bbox'])
                if iou > self.det_dedup_iou_thresh:
                    # This detection overlaps too much with a kept one, skip it
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                kept.append(det_i)
                kept_indices.add(i)
        
        return kept
    
    def _initialize_tracks(self, detections: List[Dict], frame_id: int):
        """Initialize fixed number of tracks"""
        sorted_dets = sorted(detections, key=lambda d: d['conf'], reverse=True)
        init_dets = sorted_dets[:self.num_tracks]
        
        while len(init_dets) < self.num_tracks:
            if len(init_dets) > 0:
                dummy = init_dets[-1].copy()
                bbox = dummy['bbox'].copy()
                bbox[0] += 50
                dummy['bbox'] = bbox
                init_dets.append(dummy)
            else:
                init_dets.append({
                    'bbox': np.array([100, 100, 150, 150], dtype=np.float32),
                    'conf': 0.5
                })
        
        for i, det in enumerate(init_dets):
            track = SimpleFixedTrack(i + 1, det['bbox'], det['conf'], frame_id)
            # Set initial_mask_area immediately if frame is available
            if self.current_frame is not None:
                mask_area = track.calculate_mask_area(det['bbox'], self.current_frame)
                if mask_area > 0:
                    track.initial_mask_area = mask_area
            self.tracks.append(track)
        
        self.initialized = True
    
    def _get_output(self) -> List[Dict]:
        """Get output tracks"""
        return [track.to_dict() for track in self.tracks]
    
    @staticmethod
    def _compute_iou(bbox1, bbox2):
        """Compute IoU"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _check_and_separate_overlaps(self, frame_id: int, detections: List[Dict]):
        """
        Check if any two tracks have been overlapping for too long, and force separation.
        This prevents two bboxes from sticking to the same fish for extended periods.
        """
        if len(self.tracks) < 2 or len(detections) < 2:
            return
        
        # Update overlap history for all track pairs
        for i in range(len(self.tracks)):
            track_i = self.tracks[i]
            for j in range(i + 1, len(self.tracks)):
                track_j = self.tracks[j]
                
                # Skip if either track is lost
                if track_i.misses > 5 or track_j.misses > 5:
                    continue
                
                # Calculate IoU
                iou = self._compute_iou(track_i.bbox, track_j.bbox)
                
                # Check if overlapping
                if iou > self.overlap_iou_thresh:
                    # Update overlap history
                    key = tuple(sorted([track_i.track_id, track_j.track_id]))
                    if key not in track_i.overlap_history:
                        track_i.overlap_history[key] = []
                        track_j.overlap_history[key] = []
                    
                    track_i.overlap_history[key].append(frame_id)
                    track_j.overlap_history[key].append(frame_id)
                    
                    # Check if overlap duration exceeds threshold
                    overlap_frames = track_i.overlap_history[key]
                    if len(overlap_frames) >= self.overlap_duration_frames:
                        # Check if overlap is continuous (not interrupted)
                        recent_frames = overlap_frames[-self.overlap_duration_frames:]
                        if len(recent_frames) == self.overlap_duration_frames:
                            # Check continuity (frames should be consecutive or very close)
                            frame_gaps = [recent_frames[k] - recent_frames[k-1] for k in range(1, len(recent_frames))]
                            if all(gap <= 2 for gap in frame_gaps):  # Allow 1-2 frame gaps
                                # Force separation: find best detections for each track
                                print(f"  [Frame {frame_id}] FORCE SEPARATION: Track {track_i.track_id} and Track {track_j.track_id} overlapped for {len(recent_frames)} frames (IoU={iou:.2f})")
                                
                                # Find best matching detections
                                best_det_i = None
                                best_det_j = None
                                best_score_i = float('inf')
                                best_score_j = float('inf')
                                
                                area_i = track_i.get_expected_area()
                                area_j = track_j.get_expected_area()
                                
                                for det in detections:
                                    det_center = self._get_center(det['bbox'])
                                    dist_i = np.linalg.norm(track_i.last_update_center - det_center)
                                    dist_j = np.linalg.norm(track_j.last_update_center - det_center)
                                    
                                    # Calculate mask area
                                    if self.current_frame is not None:
                                        det_mask_area = track_i.calculate_mask_area(det['bbox'], self.current_frame)
                                    else:
                                        det_mask_area = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
                                    
                                    # Score for track i
                                    if dist_i < self.max_distance * 3:  # Very lenient for forced separation
                                        area_ratio_i = det_mask_area / area_i if area_i > 0 else 1.0
                                        area_score_i = abs(1.0 - area_ratio_i)
                                        dist_score_i = min(1.0, dist_i / (self.max_distance * 3))
                                        score_i = 0.7 * area_score_i + 0.3 * dist_score_i
                                        
                                        if score_i < best_score_i:
                                            best_score_i = score_i
                                            best_det_i = det
                                    
                                    # Score for track j
                                    if dist_j < self.max_distance * 3:
                                        area_ratio_j = det_mask_area / area_j if area_j > 0 else 1.0
                                        area_score_j = abs(1.0 - area_ratio_j)
                                        dist_score_j = min(1.0, dist_j / (self.max_distance * 3))
                                        score_j = 0.7 * area_score_j + 0.3 * dist_score_j
                                        
                                        if score_j < best_score_j:
                                            best_score_j = score_j
                                            best_det_j = det
                                
                                # Force reassignment if we found good matches
                                if (best_det_i is not None and best_det_j is not None and 
                                    best_det_i is not best_det_j and
                                    best_score_i < 0.6 and best_score_j < 0.6):
                                    
                                    print(f"    [Frame {frame_id}] Forcing Track {track_i.track_id} -> new detection (score={best_score_i:.2f})")
                                    print(f"    [Frame {frame_id}] Forcing Track {track_j.track_id} -> new detection (score={best_score_j:.2f})")
                                    
                                    track_i.update_with_detection(
                                        best_det_i['bbox'],
                                        best_det_i['conf'],
                                        frame_id,
                                        lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                                    )
                                    track_j.update_with_detection(
                                        best_det_j['bbox'],
                                        best_det_j['conf'],
                                        frame_id,
                                        lock_after_hits=self.lock_after_hits if self.enable_id_lock else None
                                    )
                                    
                                    # Clear overlap history after separation
                                    track_i.overlap_history.pop(key, None)
                                    track_j.overlap_history.pop(key, None)
                else:
                    # Not overlapping, clear history if exists
                    key = tuple(sorted([track_i.track_id, track_j.track_id]))
                    if key in track_i.overlap_history:
                        track_i.overlap_history.pop(key, None)
                    if key in track_j.overlap_history:
                        track_j.overlap_history.pop(key, None)
    
    def reset(self):
        """Reset tracker"""
        self.tracks = []
        self.initialized = False
        self.frame_count = 0
