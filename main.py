#!/usr/bin/env python3
"""
Real-Time Multi-Camera Voxel Grid Visualization System
Author: Advanced Computer Vision System
Version: 1.0
"""

import sys
import os
import logging
import multiprocessing as mp
import threading
import time
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

# Third-party imports
import dearpygui.dearpygui as dpg
import cv2
import pyvista as pv

# --- CORRECTED LOCAL IMPORTS ---
from src.camera_manager import CameraManager, CameraConfig
from src.voxel_processor import VoxelProcessor
from src.motion_detector import MotionDetector, MotionConfig
from src.calibration_system import CalibrationSystem
from src.bounding_box_tracker import BoundingBoxTracker
from src.gui_components import GUIManager
from src.utils import setup_logging, ConfigManager, ErrorHandler
# VoxelConfig and other data classes are now correctly imported from data_structures
from src.data_structures import VoxelConfig, VoxelData, CameraFrame, BoundingBox

# Create a module-level logger and error handler for decorators
module_logger = setup_logging("VoxelSystem", "INFO")
error_handler = ErrorHandler(module_logger)


@dataclass
class SystemConfig:
    """Main system configuration"""
    # Change num_cameras to a list of specific indices
    camera_indices: List[int] = (0,1) # Default to [0, 1] but now it can be changed
    @property
    def num_cameras(self) -> int:
        return len(self.camera_indices)
        
    voxel_grid_size: Tuple[int, int, int] = (400, 400, 400)
    fps_target: int = 30
    motion_threshold: float = 25.0

class RealTimeVoxelSystem:
    """Main application class for the real-time voxel visualization system"""
    
    def __init__(self):
        self.config = SystemConfig()
        # --- ADD YOUR CAMERA INDICES HERE ---
        # If you only have one camera at /dev/video0, use [0]
        # If you have cameras at /dev/video0 and /dev/video2, use [0, 2]
        self.config.camera_indices = [0, 2] 
        
        self.logger = module_logger 
        
        # Core components
        self.camera_manager = None
        self.voxel_processor = None
        self.motion_detector = None
        self.calibration_system = None
        self.bbox_tracker = None
        self.gui_manager = None
        
        # Data structures
        self.shared_data = mp.Manager().dict()
        self.camera_queues = {}
        self.voxel_data = None
        
        # Control flags
        self.running = mp.Value('b', False)
        self.calibration_mode = mp.Value('b', False)
        self.processes = []
        
        # Performance monitoring
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.current_fps = 0.0
        
    @error_handler.handle_exceptions
    def initialize(self) -> bool:
        """Initialize all system components"""
        self.logger.info("Initializing Real-Time Voxel System...")
        
        self._init_shared_data()
        
        if not self._init_camera_manager(): return False
        if not self._init_voxel_processor(): return False
        if not self._init_motion_detector(): return False
        if not self._init_calibration_system(): return False
        if not self._init_bbox_tracker(): return False
        if not self._init_gui(): return False
        
        self.logger.info("System initialization completed successfully")
        return True

    
    def _init_shared_data(self):
        """Initialize shared memory structures"""
        self.shared_data['voxel_grid'] = np.zeros(self.config.voxel_grid_size, dtype=np.float32)
        self.shared_data['motion_threshold'] = self.config.motion_threshold
        self.shared_data['detection_sensitivity'] = 0.5
        self.shared_data['bounding_boxes'] = []
        self.shared_data['camera_positions'] = {}
        self.shared_data['system_stats'] = {
            'fps': 0.0,
            'processed_frames': 0,
            'detected_objects': 0
        }
    
    @error_handler.handle_exceptions
    def _init_camera_manager(self) -> bool:
        """Initialize camera management system"""
        try:
            camera_configs = []
            for i in range(self.config.num_cameras):
                config = CameraConfig(
                    camera_id=i,
                    resolution=(640, 480),
                    fps=30,
                    auto_exposure=True
                )
                camera_configs.append(config)
            
            self.camera_manager = CameraManager(camera_configs, self.shared_data)
            return self.camera_manager.initialize()
            
        except Exception as e:
            self.error_handler.log_error(f"Camera manager initialization failed: {e}")
            return False
    
    @error_handler.handle_exceptions
    def _init_voxel_processor(self) -> bool:
        """Initialize voxel processing system"""
        try:
            voxel_config = VoxelConfig(
                grid_size=self.config.voxel_grid_size,
                voxel_size=0.05,  # 5cm voxels
                max_distance=self.config.max_distance,
                center_point=(0, 0, 2.0)  # 2m in front
            )
            
            self.voxel_processor = VoxelProcessor(voxel_config, self.shared_data)
            return self.voxel_processor.initialize()
            
        except Exception as e:
            self.error_handler.log_error(f"Voxel processor initialization failed: {e}")
            return False
    
    @error_handler.handle_exceptions
    def _init_motion_detector(self) -> bool:
        """Initialize motion detection system"""
        try:
            motion_config = MotionConfig(
                threshold=self.config.motion_threshold,
                min_area=100,
                max_area=50000,
                blur_kernel_size=5
            )
            
            self.motion_detector = MotionDetector(motion_config, self.shared_data)
            return self.motion_detector.initialize()
            
        except Exception as e:
            self.error_handler.log_error(f"Motion detector initialization failed: {e}")
            return False
    
    @error_handler.handle_exceptions
    def _init_calibration_system(self) -> bool:
        """Initialize camera calibration system"""
        try:
            self.calibration_system = CalibrationSystem(
                num_cameras=self.config.num_cameras,
                shared_data=self.shared_data
            )
            return self.calibration_system.initialize()
            
        except Exception as e:
            self.error_handler.log_error(f"Calibration system initialization failed: {e}")
            return False
    
    @error_handler.handle_exceptions
    def _init_bbox_tracker(self) -> bool:
        """Initialize bounding box tracking system"""
        try:
            self.bbox_tracker = BoundingBoxTracker(
                voxel_config=self.voxel_processor.config,
                shared_data=self.shared_data
            )
            return self.bbox_tracker.initialize()
            
        except Exception as e:
            self.error_handler.log_error(f"Bounding box tracker initialization failed: {e}")
            return False
    
    @error_handler.handle_exceptions
    def _init_gui(self) -> bool:
        """Initialize GUI system"""
        try:
            self.gui_manager = GUIManager(
                system_config=self.config,
                shared_data=self.shared_data,
                callbacks={
                    'start_system': self.start_processing,
                    'stop_system': self.stop_processing,
                    'toggle_calibration': self.toggle_calibration_mode,
                    'update_sensitivity': self.update_motion_sensitivity,
                    'save_calibration': self.save_calibration,
                    'load_calibration': self.load_calibration,
                    'reset_voxels': self.reset_voxel_grid
                }
            )
            return self.gui_manager.initialize()
            
        except Exception as e:
            self.error_handler.log_error(f"GUI initialization failed: {e}")
            return False
    
    @error_handler.handle_exceptions
    def start_processing(self):
        # ...
        self.running.value = True
        
        # Start camera processes with specific indices
        for camera_index in self.config.camera_indices:
            process = mp.Process(
                target=self._camera_process,
                args=(camera_index,), # Pass the correct index
                name=f"Camera-{camera_index}"
            )
            process.start()
            self.processes.append(process)
        
        # Start voxel processing
        voxel_process = mp.Process(
            target=self._voxel_process,
            name="VoxelProcessor"
        )
        voxel_process.start()
        self.processes.append(voxel_process)
        
        # Start bounding box tracking
        bbox_process = mp.Process(
            target=self._bbox_process,
            name="BoundingBoxTracker"
        )
        bbox_process.start()
        self.processes.append(bbox_process)
        
        # Start GUI update thread
        gui_thread = threading.Thread(
            target=self._gui_update_loop,
            name="GUIUpdate",
            daemon=True
        )
        gui_thread.start()
        
        self.logger.info("All processes started successfully")
    
    @error_handler.handle_exceptions
    def stop_processing(self):
        """Stop the processing pipeline"""
        self.logger.info("Stopping processing pipeline...")
        self.running.value = False
        
        # Wait for processes to finish
        for process in self.processes:
            process.join(timeout=5.0)
            if process.is_alive():
                self.logger.warning(f"Force terminating process {process.name}")
                process.terminate()
        
        self.processes.clear()
        self.logger.info("All processes stopped")
    
    def _camera_process(self, camera_id: int):
        """Camera capture process"""
        try:
            # Use the correct camera index passed to the process
            camera = cv2.VideoCapture(camera_id)
            if not camera.isOpened():
                self.logger.error(f"Failed to open camera {camera_id}")
                return

            # Configure camera
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            
            frame_buffer = []
            max_buffer_size = 5
            
            while self.running.value:
                ret, frame = camera.read()
                if not ret:
                    continue
                
                # Maintain frame buffer for motion detection
                frame_buffer.append(frame.copy())
                if len(frame_buffer) > max_buffer_size:
                    frame_buffer.pop(0)
                
                # Process motion detection
                if len(frame_buffer) >= 2:
                    motion_mask = self._detect_motion(
                        frame_buffer[-2], frame_buffer[-1], camera_id
                    )
                    
                    if motion_mask is not None and np.any(motion_mask):
                        # Store frame data for voxel processing
                        camera_frame = CameraFrame(
                            camera_id=camera_id,
                            frame=frame,
                            motion_mask=motion_mask,
                            timestamp=time.time()
                        )
                        
                        self._store_camera_frame(camera_frame)
                
                time.sleep(1.0 / 30.0)  # 30 FPS
                
        except Exception as e:
            self.error_handler.log_error(f"Camera process {camera_id} error: {e}")
        finally:
            if 'camera' in locals():
                camera.release()
    
    def _detect_motion(self, prev_frame: np.ndarray, curr_frame: np.ndarray, 
                      camera_id: int) -> Optional[np.ndarray]:
        """Detect motion between consecutive frames"""
        try:
            # Convert to grayscale
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate difference
            diff = cv2.absdiff(prev_gray, curr_gray)
            
            # Apply threshold
            threshold = self.shared_data.get('motion_threshold', 25.0)
            _, motion_mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
            
            # Apply morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
            
            return motion_mask
            
        except Exception as e:
            self.error_handler.log_error(f"Motion detection error for camera {camera_id}: {e}")
            return None
    
    def _store_camera_frame(self, camera_frame: CameraFrame):
        """Store camera frame for processing"""
        try:
            camera_data = self.shared_data.get('camera_frames', {})
            camera_data[camera_frame.camera_id] = camera_frame
            self.shared_data['camera_frames'] = camera_data
            
        except Exception as e:
            self.error_handler.log_error(f"Error storing camera frame: {e}")
    
    def _voxel_process(self):
        """Voxel processing main loop"""
        try:
            while self.running.value:
                camera_frames = self.shared_data.get('camera_frames', {})
                
                if len(camera_frames) < 2:  # Need at least 2 cameras
                    time.sleep(0.01)
                    continue
                
                # Process voxel grid update
                updated_voxels = self.voxel_processor.process_frames(camera_frames)
                
                if updated_voxels is not None:
                    self.shared_data['voxel_grid'] = updated_voxels
                    self._update_performance_stats()
                
                time.sleep(1.0 / self.config.fps_target)
                
        except Exception as e:
            self.error_handler.log_error(f"Voxel process error: {e}")
    
    def _bbox_process(self):
        """Bounding box tracking main loop"""
        try:
            while self.running.value:
                voxel_grid = self.shared_data.get('voxel_grid')
                
                if voxel_grid is not None:
                    bounding_boxes = self.bbox_tracker.update(voxel_grid)
                    self.shared_data['bounding_boxes'] = bounding_boxes
                    self.shared_data['system_stats']['detected_objects'] = len(bounding_boxes)
                
                time.sleep(0.1)  # 10 Hz update rate
                
        except Exception as e:
            self.error_handler.log_error(f"Bounding box process error: {e}")
    
    def _gui_update_loop(self):
        """GUI update loop running in separate thread"""
        try:
            while self.running.value:
                self.gui_manager.update(self.shared_data)
                time.sleep(1.0 / 60.0)  # 60 FPS GUI updates
                
        except Exception as e:
            self.error_handler.log_error(f"GUI update error: {e}")
    
    def _update_performance_stats(self):
        """Update performance statistics"""
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.frame_count / (current_time - self.last_fps_time)
            self.shared_data['system_stats']['fps'] = self.current_fps
            self.shared_data['system_stats']['processed_frames'] = self.frame_count
            
            self.frame_count = 0
            self.last_fps_time = current_time
    
    @error_handler.handle_exceptions
    def toggle_calibration_mode(self):
        """Toggle calibration mode on/off"""
        current_mode = self.calibration_mode.value
        self.calibration_mode.value = not current_mode
        
        if self.calibration_mode.value:
            self.logger.info("Calibration mode activated")
            self.calibration_system.start_calibration()
        else:
            self.logger.info("Calibration mode deactivated")
            self.calibration_system.stop_calibration()
    
    @error_handler.handle_exceptions
    def update_motion_sensitivity(self, sensitivity: float):
        """Update motion detection sensitivity"""
        # Convert sensitivity (0-1) to threshold (0-100)
        threshold = (1.0 - sensitivity) * 100.0
        self.shared_data['motion_threshold'] = threshold
        self.logger.info(f"Motion sensitivity updated: {sensitivity:.2f} (threshold: {threshold:.1f})")
    
    @error_handler.handle_exceptions
    def save_calibration(self):
        """Save current calibration data"""
        try:
            calibration_data = self.calibration_system.get_calibration_data()
            
            # Save to file
            config_path = Path("config/calibration.json")
            with open(config_path, 'w') as f:
                json.dump(calibration_data, f, indent=2)
            
            self.logger.info("Calibration data saved successfully")
            
        except Exception as e:
            self.error_handler.log_error(f"Failed to save calibration: {e}")
    
    @error_handler.handle_exceptions
    def load_calibration(self):
        """Load calibration data from file"""
        try:
            config_path = Path("config/calibration.json")
            
            if not config_path.exists():
                self.logger.warning("No calibration file found")
                return
            
            with open(config_path, 'r') as f:
                calibration_data = json.load(f)
            
            self.calibration_system.load_calibration_data(calibration_data)
            self.logger.info("Calibration data loaded successfully")
            
        except Exception as e:
            self.error_handler.log_error(f"Failed to load calibration: {e}")
    
    @error_handler.handle_exceptions
    def reset_voxel_grid(self):
        """Reset the voxel grid to zeros"""
        self.shared_data['voxel_grid'] = np.zeros(self.config.voxel_grid_size, dtype=np.float32)
        self.logger.info("Voxel grid reset")
    
    @error_handler.handle_exceptions
    def run(self):
        """Main application run loop"""
        try:
            if not self.initialize():
                self.logger.error("System initialization failed")
                return False
            
            self.logger.info("Starting Real-Time Voxel System...")
            
            # Start GUI
            self.gui_manager.run()
            
            return True
            
        except KeyboardInterrupt:
            self.logger.info("Received keyboard interrupt")
        except Exception as e:
            self.error_handler.log_error(f"Application error: {e}")
        finally:
            self.cleanup()
    
    @error_handler.handle_exceptions
    def cleanup(self):
        """Cleanup resources"""
        self.logger.info("Cleaning up system resources...")
        
        # Stop processing
        self.stop_processing()
        
        # Cleanup components
        if self.camera_manager:
            self.camera_manager.cleanup()
            
        if self.voxel_processor:
            self.voxel_processor.cleanup()
            
        if self.gui_manager:
            self.gui_manager.cleanup()
        
        self.logger.info("Cleanup completed")


def main():
    """Main entry point"""
    # Set multiprocessing start method
    if hasattr(mp, 'set_start_method'):
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass  # Already set
    
    # Create and run system
    system = RealTimeVoxelSystem()
    success = system.run()
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
