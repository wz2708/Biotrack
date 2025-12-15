import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Iterator


class VideoReader:
    """
    Video reader with convenient frame iteration and seeking capabilities.
    """
    
    def __init__(self, video_path: str, start_frame: int = 0, end_frame: Optional[int] = None):
        """
        Initialize video reader.
        
        Args:
            video_path: Path to input video file
            start_frame: Starting frame index (0-based)
            end_frame: Ending frame index (exclusive). None means read to end.
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        self.start_frame = max(0, start_frame)
        self.end_frame = min(self.total_frames, end_frame) if end_frame else self.total_frames
        self.current_frame = 0
        
        if self.start_frame > 0:
            self.seek(self.start_frame)
    
    def seek(self, frame_idx: int):
        """
        Seek to specific frame.
        
        Args:
            frame_idx: Target frame index
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self.current_frame = frame_idx
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read next frame.
        
        Returns:
            success: Whether read was successful
            frame: Frame array (BGR) or None if failed
        """
        if self.current_frame >= self.end_frame:
            return False, None
        
        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
        return ret, frame
    
    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        """
        Iterate through frames.
        
        Yields:
            frame_id: Frame index
            frame: Frame array (BGR)
        """
        while self.current_frame < self.end_frame:
            ret, frame = self.read()
            if not ret:
                break
            yield self.current_frame - 1, frame
    
    def __len__(self) -> int:
        """Return number of frames to process."""
        return self.end_frame - self.start_frame
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
    
    def release(self):
        """Release video capture."""
        if self.cap is not None:
            self.cap.release()
    
    def get_info(self) -> dict:
        """Get video information."""
        return {
            'path': self.video_path,
            'fps': self.fps,
            'width': self.width,
            'height': self.height,
            'total_frames': self.total_frames,
            'start_frame': self.start_frame,
            'end_frame': self.end_frame
        }


class VideoWriter:
    """
    Video writer with automatic codec selection.
    """
    
    def __init__(
        self,
        output_path: str,
        fps: float,
        width: int,
        height: int,
        codec: str = 'mp4v'
    ):
        """
        Initialize video writer.
        
        Args:
            output_path: Path to output video file
            fps: Frames per second
            width: Frame width
            height: Frame height
            codec: FourCC codec code ('mp4v', 'H264', 'XVID', etc.)
        """
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        
        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not self.writer.isOpened():
            raise ValueError(f"Failed to create video writer: {output_path}")
        
        self.frame_count = 0
    
    def write(self, frame: np.ndarray):
        """
        Write a frame.
        
        Args:
            frame: Frame array (BGR format, shape: [height, width, 3])
        """
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        
        self.writer.write(frame)
        self.frame_count += 1
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
    
    def release(self):
        """Release video writer."""
        if self.writer is not None:
            self.writer.release()


def trim_video(
    input_path: str,
    output_path: str,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    codec: str = 'mp4v'
) -> dict:
    """
    Trim video to specified frame range or time range.
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        start_frame: Starting frame index (0-based)
        end_frame: Ending frame index (exclusive)
        start_time: Starting time in seconds (overrides start_frame if provided)
        end_time: Ending time in seconds (overrides end_frame if provided)
        codec: FourCC codec code
        
    Returns:
        Dictionary with trim information
    """
    reader = VideoReader(input_path)
    
    # Convert time to frames if provided
    if start_time is not None:
        start_frame = int(start_time * reader.fps)
    if end_time is not None:
        end_frame = int(end_time * reader.fps)
    
    # Update reader range
    reader.start_frame = max(0, start_frame)
    reader.end_frame = min(reader.total_frames, end_frame) if end_frame else reader.total_frames
    reader.seek(reader.start_frame)
    
    # Create writer
    writer = VideoWriter(
        output_path,
        reader.fps,
        reader.width,
        reader.height,
        codec
    )
    
    # Copy frames
    frame_count = 0
    for frame_id, frame in reader:
        writer.write(frame)
        frame_count += 1
    
    reader.release()
    writer.release()
    
    return {
        'input': input_path,
        'output': output_path,
        'start_frame': reader.start_frame,
        'end_frame': reader.end_frame,
        'frames_written': frame_count,
        'duration_sec': frame_count / reader.fps
    }

