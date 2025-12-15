import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import colorsys


class Visualizer:
    """
    Visualization utilities for multi-object tracking results.
    """
    
    def __init__(
        self,
        num_colors: int = 100,
        line_thickness: int = 2,
        font_scale: float = 0.6,
        show_confidence: bool = True,
        show_track_id: bool = True,
        trail_length: int = 30
    ):
        """
        Initialize visualizer.
        
        Args:
            num_colors: Number of distinct colors for track IDs
            line_thickness: Thickness of bounding box lines
            font_scale: Font scale for text
            show_confidence: Whether to show confidence scores
            show_track_id: Whether to show track IDs
            trail_length: Length of trajectory trails (0 to disable)
        """
        self.num_colors = num_colors
        self.line_thickness = line_thickness
        self.font_scale = font_scale
        self.show_confidence = show_confidence
        self.show_track_id = show_track_id
        self.trail_length = trail_length
        
        self.colors = self._generate_colors(num_colors)
        self.track_history = {}
    
    def _generate_colors(self, n: int) -> List[Tuple[int, int, int]]:
        """
        Generate n distinct colors using HSV color space.
        
        Args:
            n: Number of colors to generate
            
        Returns:
            List of (B, G, R) tuples
        """
        colors = []
        for i in range(n):
            hue = i / n
            saturation = 0.9
            value = 0.9
            
            rgb = colorsys.hsv_to_rgb(hue, saturation, value)
            bgr = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))
            colors.append(bgr)
        
        return colors
    
    def _get_color(self, track_id: int) -> Tuple[int, int, int]:
        """
        Get color for a track ID.
        
        Args:
            track_id: Track identifier
            
        Returns:
            (B, G, R) color tuple
        """
        return self.colors[track_id % self.num_colors]
    
    def draw_tracks(
        self,
        frame: np.ndarray,
        tracks: List[Dict],
        detections: Optional[List[Dict]] = None
    ) -> np.ndarray:
        """
        Draw tracking results on frame.
        
        Args:
            frame: Input frame (BGR)
            tracks: List of track dicts with 'track_id', 'bbox', 'conf' keys
            detections: Optional list of raw detections to draw in gray
            
        Returns:
            Annotated frame
        """
        vis_frame = frame.copy()
        
        # Draw raw detections if provided (in gray, behind tracks)
        if detections is not None:
            for det in detections:
                bbox = det['bbox'].astype(int)
                cv2.rectangle(
                    vis_frame,
                    (bbox[0], bbox[1]),
                    (bbox[2], bbox[3]),
                    (128, 128, 128),
                    1
                )
        
        # Draw tracks
        for track in tracks:
            track_id = track['track_id']
            bbox = track['bbox'].astype(int)
            conf = track.get('conf', 1.0)
            
            color = self._get_color(track_id)
            
            # Draw bounding box
            cv2.rectangle(
                vis_frame,
                (bbox[0], bbox[1]),
                (bbox[2], bbox[3]),
                color,
                self.line_thickness
            )
            
            # Draw label
            label_parts = []
            if self.show_track_id:
                label_parts.append(f"ID:{track_id}")
            if self.show_confidence:
                label_parts.append(f"{conf:.2f}")
            
            if label_parts:
                label = " ".join(label_parts)
                
                (label_w, label_h), baseline = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    self.line_thickness
                )
                
                cv2.rectangle(
                    vis_frame,
                    (bbox[0], bbox[1] - label_h - baseline - 5),
                    (bbox[0] + label_w, bbox[1]),
                    color,
                    -1
                )
                
                cv2.putText(
                    vis_frame,
                    label,
                    (bbox[0], bbox[1] - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    (255, 255, 255),
                    self.line_thickness
                )
            
            # Update and draw trajectory trail
            if self.trail_length > 0:
                center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
                
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                
                self.track_history[track_id].append(center)
                
                if len(self.track_history[track_id]) > self.trail_length:
                    self.track_history[track_id].pop(0)
                
                points = self.track_history[track_id]
                if len(points) > 1:
                    for i in range(1, len(points)):
                        thickness = max(1, int(self.line_thickness * (i / len(points))))
                        cv2.line(
                            vis_frame,
                            points[i - 1],
                            points[i],
                            color,
                            thickness
                        )
        
        return vis_frame
    
    def draw_info(
        self,
        frame: np.ndarray,
        frame_id: int,
        fps: Optional[float] = None,
        num_tracks: Optional[int] = None
    ) -> np.ndarray:
        """
        Draw information overlay on frame.
        
        Args:
            frame: Input frame
            frame_id: Current frame ID
            fps: Processing FPS to display
            num_tracks: Number of active tracks
            
        Returns:
            Frame with info overlay
        """
        vis_frame = frame.copy()
        
        info_lines = [f"Frame: {frame_id}"]
        if fps is not None:
            info_lines.append(f"FPS: {fps:.1f}")
        if num_tracks is not None:
            info_lines.append(f"Tracks: {num_tracks}")
        
        y_offset = 30
        for line in info_lines:
            cv2.putText(
                vis_frame,
                line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            y_offset += 30
        
        return vis_frame
    
    def reset_history(self):
        """Reset trajectory history (useful when processing new video)."""
        self.track_history = {}
    
    def create_trajectory_map(
        self,
        frame_shape: Tuple[int, int],
        background: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Create a trajectory map showing all accumulated paths.
        
        Args:
            frame_shape: (height, width) of output image
            background: Optional background image to overlay on
            
        Returns:
            Trajectory map image
        """
        if background is not None:
            traj_map = background.copy()
        else:
            traj_map = np.zeros((frame_shape[0], frame_shape[1], 3), dtype=np.uint8)
        
        for track_id, points in self.track_history.items():
            if len(points) < 2:
                continue
            
            color = self._get_color(track_id)
            
            for i in range(1, len(points)):
                cv2.line(traj_map, points[i - 1], points[i], color, 2)
            
            if len(points) > 0:
                cv2.circle(traj_map, points[-1], 5, color, -1)
        
        return traj_map

