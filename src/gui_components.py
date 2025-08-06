"""
GUI Components for Real-Time Voxel System
Implements the main user interface using DearPyGui
"""

import numpy as np
import dearpygui.dearpygui as dpg
from typing import Dict, Any, Callable
import time
import threading
from dataclasses import dataclass

from .utils import ErrorHandler, setup_logging
from .data_structures import SystemConfig, BoundingBox

class GUIManager:
    """Main GUI manager using DearPyGui for optimal performance"""
    
    def __init__(self, system_config: SystemConfig, shared_data: Dict[str, Any], 
                 callbacks: Dict[str, Callable]):
        self.config = system_config
        self.shared_data = shared_data
        self.callbacks = callbacks
        self.logger = setup_logging("GUIManager", "INFO")
        self.error_handler = ErrorHandler(self.logger)
        
        # GUI state
        self.is_running = False
        self.calibration_mode = False
        self.selected_object_id = None
        
        # Performance tracking
        self.gui_fps = 60.0
        self.last_update = time.time()
        
    @property
    def error_handler(self):
        return self._error_handler
    
    @error_handler.setter 
    def error_handler(self, handler):
        self._error_handler = handler
    
    def initialize(self) -> bool:
        """Initialize the GUI system"""
        try:
            dpg.create_context()
            
            # Setup viewport
            dpg.create_viewport(
                title="Real-Time Multi-Camera Voxel System v1.0",
                width=1920,
                height=1080,
                min_width=1280,
                min_height=720
            )
            
            # Create main windows
            self._create_main_window()
            self._create_control_panel()
            self._create_visualization_window()
            self._create_calibration_panel()
            self._create_performance_monitor()
            
            # Setup callbacks
            self._setup_callbacks()
            
            # Configure theme
            self._setup_theme()
            
            dpg.setup_dearpygui()
            return True
            
        except Exception as e:
            self.error_handler.log_error(f"GUI initialization failed: {e}")
            return False
    
    def _create_main_window(self):
        """Create the main application window"""
        with dpg.window(label="Main Control", tag="main_window", width=400, height=600, pos=(10, 10)):
            dpg.add_text("Real-Time Voxel System", tag="title_text")
            dpg.add_separator()
            
            # System controls
            with dpg.group(label="System Controls"):
                dpg.add_button(label="Start System", tag="start_btn", callback=self._on_start_clicked)
                dpg.add_same_line()
                dpg.add_button(label="Stop System", tag="stop_btn", callback=self._on_stop_clicked, enabled=False)
                
                dpg.add_button(label="Reset Voxel Grid", tag="reset_btn", callback=self._on_reset_clicked)
                
            dpg.add_separator()
            
            # Motion detection controls
            with dpg.group(label="Motion Detection"):
                dpg.add_text("Detection Sensitivity")
                dpg.add_slider_float(
                    label="Sensitivity", tag="sensitivity_slider", 
                    default_value=0.5, min_value=0.0, max_value=1.0,
                    callback=self._on_sensitivity_changed
                )
                
                dpg.add_checkbox(label="Show Motion Mask", tag="show_motion_mask", default_value=True)
                
            dpg.add_separator()
            
            # Calibration controls
            with dpg.group(label="Calibration"):
                dpg.add_button(
                    label="Toggle Calibration Mode", tag="calibration_btn",
                    callback=self._on_calibration_clicked
                )
                dpg.add_same_line()
                dpg.add_text("OFF", tag="calibration_status", color=(255, 0, 0))
                
                dpg.add_button(label="Save Calibration", tag="save_cal_btn", callback=self._on_save_calibration)
                dpg.add_same_line()
                dpg.add_button(label="Load Calibration", tag="load_cal_btn", callback=self._on_load_calibration)
    
    def _create_control_panel(self):
        """Create camera and voxel control panel"""
        with dpg.window(label="Camera Controls", tag="camera_window", width=350, height=500, pos=(430, 10)):
            dpg.add_text("Camera Configuration")
            dpg.add_separator()
            
            # Camera selection
            with dpg.group():
                dpg.add_text("Active Cameras:")
                for i in range(self.config.num_cameras):
                    with dpg.group(horizontal=True):
                        dpg.add_checkbox(label=f"Camera {i}", tag=f"camera_{i}_enabled", default_value=True)
                        dpg.add_button(label="View", tag=f"camera_{i}_view", callback=lambda s, a, u: self._show_camera_view(u))
            
            dpg.add_separator()
            
            # Voxel grid configuration
            dpg.add_text("Voxel Grid Settings")
            with dpg.group():
                dpg.add_slider_float(label="Grid Scale", tag="grid_scale", default_value=1.0, min_value=0.1, max_value=5.0)
                dpg.add_slider_float(label="Voxel Size", tag="voxel_size", default_value=0.05, min_value=0.01, max_value=0.2)
                dpg.add_slider_float(label="Max Distance", tag="max_distance", default_value=10.0, min_value=1.0, max_value=50.0)
            
            dpg.add_separator()
            
            # Visualization options
            dpg.add_text("Visualization Options")
            with dpg.group():
                dpg.add_checkbox(label="Show Bounding Boxes", tag="show_bbox", default_value=True)
                dpg.add_checkbox(label="Show Camera Positions", tag="show_cameras", default_value=True)
                dpg.add_checkbox(label="Show Grid Lines", tag="show_grid", default_value=False)
                dpg.add_slider_float(label="Point Size", tag="point_size", default_value=2.0, min_value=0.5, max_value=10.0)
    
    def _create_visualization_window(self):
        """Create 3D visualization window"""
        with dpg.window(label="3D Visualization", tag="viz_window", width=800, height=600, pos=(800, 10)):
            # Create 3D plot
            with dpg.plot(label="Voxel Grid", tag="voxel_plot", height=550, width=780):
                dpg.add_plot_axis(dpg.mvXAxis, label="X", tag="x_axis")
                dpg.add_plot_axis(dpg.mvYAxis, label="Y", tag="y_axis")
                dpg.add_plot_axis(dpg.mvZAxis, label="Z", tag="z_axis")
                
                # Initialize empty scatter plot
                dpg.add_scatter_series([], [], parent="y_axis", tag="voxel_points")
            
            # Visualization controls
            with dpg.group(horizontal=True):
                dpg.add_button(label="Reset View", callback=self._reset_view)
                dpg.add_button(label="Top View", callback=lambda: self._set_view("top"))
                dpg.add_button(label="Side View", callback=lambda: self._set_view("side"))
                dpg.add_button(label="Front View", callback=lambda: self._set_view("front"))
    
    def _create_calibration_panel(self):
        """Create calibration interface"""
        with dpg.window(label="Calibration Panel", tag="calibration_window", width=400, height=400, 
                       pos=(10, 630), show=False):
            dpg.add_text("Multi-Camera Calibration")
            dpg.add_separator()
            
            dpg.add_text("Instructions:")
            dpg.add_text("1. Select a moving object visible in multiple cameras")
            dpg.add_text("2. Click on the object in each camera view")
            dpg.add_text("3. System will calculate 3D position and distances")
            
            dpg.add_separator()
            
            # Calibration object selection
            with dpg.group():
                dpg.add_text("Selected Object:")
                dpg.add_input_text(label="Object ID", tag="selected_object_id", readonly=True)
                
                dpg.add_text("3D Position:")
                dpg.add_input_float3(label="XYZ", tag="object_3d_pos", readonly=True)
                
                dpg.add_text("Distance from Origin:")
                dpg.add_input_float(label="Distance (m)", tag="object_distance", readonly=True)
            
            dpg.add_separator()
            
            with dpg.group(horizontal=True):
                dpg.add_button(label="Clear Selection", callback=self._clear_calibration_selection)
                dpg.add_button(label="Calculate Distance", callback=self._calculate_distance)
    
    def _create_performance_monitor(self):
        """Create performance monitoring panel"""
        with dpg.window(label="Performance Monitor", tag="perf_window", width=300, height=250, 
                       pos=(1610, 10)):
            dpg.add_text("System Performance")
            dpg.add_separator()
            
            # Performance metrics
            with dpg.table(header_row=True, tag="perf_table"):
                dpg.add_table_column(label="Metric")
                dpg.add_table_column(label="Value")
                
                with dpg.table_row():
                    dpg.add_text("FPS")
                    dpg.add_text("0.0", tag="fps_value")
                
                with dpg.table_row():
                    dpg.add_text("Processed Frames")
                    dpg.add_text("0", tag="frames_value")
                
                with dpg.table_row():
                    dpg.add_text("Detected Objects")
                    dpg.add_text("0", tag="objects_value")
                
                with dpg.table_row():
                    dpg.add_text("Active Cameras")
                    dpg.add_text(str(self.config.num_cameras), tag="cameras_value")
                
                with dpg.table_row():
                    dpg.add_text("Memory Usage")
                    dpg.add_text("0 MB", tag="memory_value")
            
            # Performance plot
            with dpg.plot(label="FPS History", height=100, width=280, tag="fps_plot"):
                dpg.add_plot_axis(dpg.mvXAxis, label="Time", tag="fps_x_axis")
                dpg.add_plot_axis(dpg.mvYAxis, label="FPS", tag="fps_y_axis")
                dpg.add_line_series([], [], parent="fps_y_axis", tag="fps_line")
    
    def _setup_theme(self):
        """Configure GUI theme for professional appearance"""
        with dpg.theme() as global_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (25, 25, 25))
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (35, 35, 35))
                dpg.add_theme_color(dpg.mvThemeCol_Button, (70, 70, 70))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (90, 90, 90))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (110, 110, 110))
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (100, 150, 200))
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (120, 170, 220))
                
        dpg.bind_theme(global_theme)
    
    def _setup_callbacks(self):
        """Setup GUI callbacks and event handlers"""
        # Mouse click handler for object selection in calibration mode
        with dpg.handler_registry():
            dpg.add_mouse_click_handler(callback=self._on_mouse_click)
            dpg.add_key_press_handler(callback=self._on_key_press)
    
    # Event handlers
    def _on_start_clicked(self):
        """Handle start system button click"""
        if not self.is_running:
            self.callbacks['start_system']()
            self.is_running = True
            dpg.configure_item("start_btn", enabled=False)
            dpg.configure_item("stop_btn", enabled=True)
    
    def _on_stop_clicked(self):
        """Handle stop system button click"""
        if self.is_running:
            self.callbacks['stop_system']()
            self.is_running = False
            dpg.configure_item("start_btn", enabled=True)
            dpg.configure_item("stop_btn", enabled=False)
    
    def _on_reset_clicked(self):
        """Handle reset voxel grid button click"""
        self.callbacks['reset_voxels']()
    
    def _on_sensitivity_changed(self, sender, value):
        """Handle sensitivity slider change"""
        self.callbacks['update_sensitivity'](value)
    
    def _on_calibration_clicked(self):
        """Handle calibration mode toggle"""
        self.calibration_mode = not self.calibration_mode
        self.callbacks['toggle_calibration']()
        
        if self.calibration_mode:
            dpg.set_value("calibration_status", "ON")
            dpg.configure_item("calibration_status", color=(0, 255, 0))
            dpg.show_item("calibration_window")
        else:
            dpg.set_value("calibration_status", "OFF")
            dpg.configure_item("calibration_status", color=(255, 0, 0))
            dpg.hide_item("calibration_window")
    
    def _on_save_calibration(self):
        """Handle save calibration button click"""
        self.callbacks['save_calibration']()
    
    def _on_load_calibration(self):
        """Handle load calibration button click"""
        self.callbacks['load_calibration']()
    
    def _on_mouse_click(self, sender, data):
        """Handle mouse clicks for object selection"""
        if self.calibration_mode:
            # Handle calibration object selection
            mouse_pos = dpg.get_mouse_pos()
            self._handle_calibration_click(mouse_pos)
    
    def _on_key_press(self, sender, key):
        """Handle keyboard shortcuts"""
        if key == dpg.mvKey_Escape:
            if self.calibration_mode:
                self._on_calibration_clicked()  # Turn off calibration mode
        elif key == dpg.mvKey_R:
            self._on_reset_clicked()
        elif key == dpg.mvKey_S and dpg.is_key_down(dpg.mvKey_Control):
            self._on_save_calibration()
    
    def _show_camera_view(self, camera_id: int):
        """Show individual camera view window"""
        window_tag = f"camera_{camera_id}_window"
        if dpg.does_item_exist(window_tag):
            dpg.delete_item(window_tag)
        
        with dpg.window(label=f"Camera {camera_id}", tag=window_tag, width=480, height=360):
            dpg.add_text(f"Camera {camera_id} Live View")
            # Add image placeholder - will be updated with real camera feed
            dpg.add_image("camera_texture", tag=f"camera_{camera_id}_image")
    
    def _handle_calibration_click(self, mouse_pos):
        """Handle mouse click during calibration mode"""
        # Convert screen coordinates to 3D coordinates
        # This would integrate with the calibration system
        pass
    
    def _clear_calibration_selection(self):
        """Clear calibration object selection"""
        self.selected_object_id = None
        dpg.set_value("selected_object_id", "")
        dpg.set_value("object_3d_pos", [0.0, 0.0, 0.0])
        dpg.set_value("object_distance", 0.0)
    
    def _calculate_distance(self):
        """Calculate distance for selected calibration object"""
        if self.selected_object_id:
            # This would integrate with the calibration system
            # to calculate actual 3D distances
            pass
    
    def _reset_view(self):
        """Reset 3D visualization view"""
        # Reset plot axes
        dpg.fit_axis_data("x_axis")
        dpg.fit_axis_data("y_axis")
    
    def _set_view(self, view_type: str):
        """Set specific view angle for 3D visualization"""
        if view_type == "top":
            # Set top-down view
            pass
        elif view_type == "side":
            # Set side view
            pass
        elif view_type == "front":
            # Set front view
            pass
    
    def update(self, shared_data: Dict[str, Any]):
        """Update GUI with latest data"""
        try:
            current_time = time.time()
            
            # Update performance metrics
            stats = shared_data.get('system_stats', {})
            dpg.set_value("fps_value", f"{stats.get('fps', 0.0):.1f}")
            dpg.set_value("frames_value", str(stats.get('processed_frames', 0)))
            dpg.set_value("objects_value", str(stats.get('detected_objects', 0)))
            
            # Update voxel visualization
            self._update_voxel_visualization(shared_data)
            
            # Update bounding boxes
            self._update_bounding_boxes(shared_data)
            
            # Update camera feeds
            self._update_camera_feeds(shared_data)
            
            self.last_update = current_time
            
        except Exception as e:
            self.error_handler.log_error(f"GUI update error: {e}")
    
    def _update_voxel_visualization(self, shared_data: Dict[str, Any]):
        """Update 3D voxel visualization"""
        try:
            voxel_grid = shared_data.get('voxel_grid')
            if voxel_grid is None:
                return
            
            # Find non-zero voxels
            non_zero = np.where(voxel_grid > 0.1)  # Threshold for visualization
            
            if len(non_zero[0]) > 0:
                # Convert indices to world coordinates
                x_coords = non_zero[0] * 0.05  # Voxel size
                y_coords = non_zero[1] * 0.05
                z_coords = non_zero[2] * 0.05
                
                # Update scatter plot
                if dpg.does_item_exist("voxel_points"):
                    dpg.configure_item("voxel_points", x=x_coords, y=y_coords)
            
        except Exception as e:
            self.error_handler.log_error(f"Voxel visualization update error: {e}")
    
    def _update_bounding_boxes(self, shared_data: Dict[str, Any]):
        """Update bounding box visualization"""
        try:
            bboxes = shared_data.get('bounding_boxes', [])
            
            # Clear existing bounding boxes
            for i in range(10):  # Assume max 10 objects
                bbox_tag = f"bbox_{i}"
                if dpg.does_item_exist(bbox_tag):
                    dpg.delete_item(bbox_tag)
            
            # Draw new bounding boxes
            for i, bbox in enumerate(bboxes[:10]):  # Limit to 10 objects
                if isinstance(bbox, BoundingBox):
                    self._draw_bounding_box(bbox, i)
                    
        except Exception as e:
            self.error_handler.log_error(f"Bounding box update error: {e}")
    
    def _draw_bounding_box(self, bbox: BoundingBox, index: int):
        """Draw a single bounding box in 3D visualization"""
        try:
            # Create bounding box wireframe
            # This would integrate with the 3D plotting system
            pass
            
        except Exception as e:
            self.error_handler.log_error(f"Bounding box drawing error: {e}")
    
    def _update_camera_feeds(self, shared_data: Dict[str, Any]):
        """Update camera feed displays"""
        try:
            camera_frames = shared_data.get('camera_frames', {})
            
            for camera_id, frame_data in camera_frames.items():
                image_tag = f"camera_{camera_id}_image"
                if dpg.does_item_exist(image_tag):
                    # Convert frame to texture and update
                    # This would require converting OpenCV frame to DearPyGui texture
                    pass
                    
        except Exception as e:
            self.error_handler.log_error(f"Camera feed update error: {e}")
    
    def run(self):
        """Run the GUI main loop"""
        try:
            dpg.show_viewport()
            dpg.start_dearpygui()
            
        except Exception as e:
            self.error_handler.log_error(f"GUI run error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup GUI resources"""
        try:
            dpg.destroy_context()
        except Exception as e:
            self.error_handler.log_error(f"GUI cleanup error: {e}")
