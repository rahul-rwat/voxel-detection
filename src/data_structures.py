"""
Shared data structures for the application.
"""
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np

@dataclass
class SystemConfig:
    """Main system configuration."""
    num_cameras: int = 2
    voxel_grid_size: Tuple[int, int, int] = (400, 400, 400)
    fps_target: int = 30
    motion_threshold: float = 25.0
    max_distance: float = 10.0
    enable_gpu: bool = True
    log_level: str = "INFO"
    auto_save_interval: int = 300

@dataclass
class VoxelConfig:
    """Configuration for the voxel processor."""
    grid_size: Tuple[int, int, int] = (400, 400, 400)
    voxel_size: float = 0.05  # meters
    max_distance: float = 10.0
    center_point: Tuple[float, float, float] = (0, 0, 2.0)

@dataclass
class CameraFrame:
    """Represents a single frame from a camera."""
    camera_id: int
    frame: np.ndarray
    motion_mask: Optional[np.ndarray]
    timestamp: float

@dataclass
class BoundingBox:
    """Represents a 3D bounding box."""
    id: int
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]
    confidence: float

@dataclass
class VoxelData:
    """Represents the complete voxel grid data."""
    grid: np.ndarray
    timestamp: float
