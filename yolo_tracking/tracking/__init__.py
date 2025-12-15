"""
YOLO Tracking - Three Simple Fixed Tracker Variants

1. SimpleFixedTracker: Original version with trainable ReID support
2. SimpleFixedTrackerBasic: Minimal version (best performance, no extra features)
3. SimpleFixedTrackerAdvanced: Full-featured version with many optional switches
"""

from .simple_fixed_tracker import SimpleFixedTracker
from .simple_fixed_tracker_basic import SimpleFixedTracker as SimpleFixedTrackerBasic
from .simple_fixed_tracker_advanced import SimpleFixedTracker as SimpleFixedTrackerAdvanced

__all__ = [
    'SimpleFixedTracker',
    'SimpleFixedTrackerBasic', 
    'SimpleFixedTrackerAdvanced'
]
