
"""Camera management system with multi-processing support"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Any
import multiprocessing as mp
import time
import threading

@dataclass 
class CameraConfig:
    camera_id: int
    resolution: tuple = (640, 480)
    fps: int = 30
    auto_exposure: bool = True

class CameraManager:
    """Manages multiple cameras with efficient processing"""
    
    def __init__(self, configs: List[CameraConfig], shared_data: Dict[str, Any]):
        self.configs = configs
        self.shared_data = shared_data
        self.cameras = {}
        self.capture_threads = {}
        self.running = False
        
    def initialize(self) -> bool:
        """Initialize all cameras"""
        for config in self.configs:
            camera = cv2.VideoCapture(config.camera_id)
            if not camera.isOpened():
                return False
                
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.resolution[0])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.resolution[1])
            camera.set(cv2.CAP_PROP_FPS, config.fps)
            
            self.cameras[config.camera_id] = camera
        
        return True
    
    def start_capture(self):
        """Start capturing from all cameras"""
        self.running = True
        for camera_id in self.cameras:
            thread = threading.Thread(
                target=self._capture_loop,
                args=(camera_id,),
                daemon=True
            )
            thread.start()
            self.capture_threads[camera_id] = thread
    
    def _capture_loop(self, camera_id: int):
        """Main capture loop for a single camera"""
        camera = self.cameras[camera_id]
        
        while self.running:
            ret, frame = camera.read()
            if ret:
                # Store frame in shared data
                camera_frames = self.shared_data.get('camera_frames', {})
                camera_frames[camera_id] = frame.copy()
                self.shared_data['camera_frames'] = camera_frames
            
            time.sleep(1.0 / 30.0)  # 30 FPS
    
    def stop_capture(self):
        """Stop capturing from all cameras"""
        self.running = False
        for thread in self.capture_threads.values():
            thread.join(timeout=1.0)
    
    def cleanup(self):
        """Release all camera resources"""
        self.stop_capture()
        for camera in self.cameras.values():
            camera.release()
