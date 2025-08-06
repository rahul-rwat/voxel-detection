import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import threading
import queue
from PIL import Image, ImageTk
import numpy as np
import time
import math

def list_cameras(max_cams=5):
    """Scans for available camera indices."""
    cams = []
    for idx in range(max_cams):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cams.append(idx)
            cap.release()
    return cams

class CalibrationManager:
    """Manages the state of the calibration process."""
    def __init__(self):
        self.reset()

    def reset(self):
        """Resets the selection state."""
        self.first_selection = None
        self.pairs = []

    def set_first_selection(self, cam_id, box_center):
        """Stores the first bounding box selection."""
        self.first_selection = {'cam_id': cam_id, 'point': box_center}
        print(f"[Calibrate] First point selected in Camera {cam_id} at {box_center}")

    def add_pair(self, cam_id, box_center):
        """Pairs the second selection with the first and logs it."""
        if self.first_selection is None:
            return
        
        if self.first_selection['cam_id'] == cam_id:
            print("[Calibrate] Second point must be from a different camera.")
            return

        pair = (self.first_selection['point'], box_center)
        self.pairs.append(pair)
        
        print("-" * 30)
        print(f"✅ Correspondence Pair Logged:")
        print(f"  - Cam {self.first_selection['cam_id']}: {pair[0]}")
        print(f"  - Cam {cam_id}: {pair[1]}")
        print(f"Total pairs: {len(self.pairs)}")
        print("-" * 30)

        # Reset for the next pair
        self.first_selection = None
        return True # Indicates a pair was successfully made

class CameraView(tk.Frame):
    """A widget for a single camera feed with motion detection."""
    def __init__(self, master, cam_index, calibration_manager):
        super().__init__(master, bd=2, relief=tk.RIDGE)
        self.cam_index = cam_index
        self.calibration_manager = calibration_manager
        self.display_width = 480
        self.display_height = 360
        self.is_running = False
        self.in_calibration_mode = False
        self.active_boxes = [] # List of (x, y, w, h)
        self.selected_box_index = -1
        
        # --- UI ---
        self.title_label = tk.Label(self, text=f"Camera {cam_index}", font=("Arial", 10, "bold"))
        self.title_label.pack(pady=2)
        self.image_label = tk.Label(self, width=self.display_width, height=self.display_height, bg="black")
        self.image_label.pack(padx=5, pady=5)
        self.image_label.bind("<Button-1>", self.on_canvas_click)

        # --- Threading ---
        self.frame_queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.capture_thread = None
        self.prev_gray = None

    def start(self):
        self.is_running = True
        self.stop_event.clear()
        self.capture_thread = threading.Thread(target=self.run_capture, daemon=True)
        self.capture_thread.start()
        self.after(100, self.update_frame)

    def stop(self):
        self.is_running = False
        self.stop_event.set()
        if self.capture_thread:
            self.capture_thread.join(timeout=0.5)
        # Clear queue
        while not self.frame_queue.empty():
            try: self.frame_queue.get_nowait()
            except queue.Empty: break

    def run_capture(self):
        cap = cv2.VideoCapture(self.cam_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.display_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.display_height)
        
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            if not self.frame_queue.full():
                self.frame_queue.put(cv2.resize(frame, (self.display_width, self.display_height)))
            time.sleep(0.01)
        cap.release()

    def update_frame(self):
        if not self.is_running:
            return
        
        try:
            frame = self.frame_queue.get_nowait()
        except queue.Empty:
            self.after(20, self.update_frame)
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display_img = frame.copy()
        self.active_boxes = []

        if self.prev_gray is not None:
            diff = cv2.absdiff(self.prev_gray, gray)
            _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            mask = cv2.dilate(mask, None, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for i, cnt in enumerate(contours):
                if cv2.contourArea(cnt) < 500: continue
                x, y, w, h = cv2.boundingRect(cnt)
                self.active_boxes.append((x, y, w, h))
                
                # Draw bounding box
                box_color = (0, 255, 0) # Default green
                if self.in_calibration_mode:
                    # Highlight selected box in blue
                    if i == self.selected_box_index:
                        box_color = (255, 0, 0) # Blue
                    # Highlight first selection in another camera
                    elif (self.calibration_manager.first_selection and 
                          self.calibration_manager.first_selection['cam_id'] == self.cam_index and
                          self.is_point_in_box(self.calibration_manager.first_selection['point'], (x,y,w,h))):
                        box_color = (255, 0, 0) # Blue
                
                cv2.rectangle(display_img, (x, y), (x + w, y + h), box_color, 2)

        self.prev_gray = gray
        
        # Convert for Tkinter
        img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img)
        imgtk = ImageTk.PhotoImage(image=img_pil)
        self.image_label.imgtk = imgtk # Keep reference
        self.image_label.configure(image=imgtk)
        
        self.after(20, self.update_frame)
        
    def on_canvas_click(self, event):
        if not self.in_calibration_mode: return

        for i, box in enumerate(self.active_boxes):
            if self.is_point_in_box((event.x, event.y), box):
                self.selected_box_index = i
                center_x = box[0] + box[2] // 2
                center_y = box[1] + box[3] // 2
                
                if self.calibration_manager.first_selection is None:
                    self.calibration_manager.set_first_selection(self.cam_index, (center_x, center_y))
                else:
                    if self.calibration_manager.add_pair(self.cam_index, (center_x, center_y)):
                        self.selected_box_index = -1 # Reset selection on successful pair
                return
    
    def set_calibration_mode(self, is_calibrating):
        self.in_calibration_mode = is_calibrating
        if not is_calibrating:
            self.selected_box_index = -1
        # Update title color to indicate mode
        self.title_label.config(fg="red" if is_calibrating else "black")

    @staticmethod
    def is_point_in_box(point, box):
        x_click, y_click = point
        x, y, w, h = box
        return x <= x_click <= x + w and y <= y_click <= y + h


class MainApp(tk.Tk):
    """The main application window."""
    def __init__(self):
        super().__init__()
        self.title("Multi-Camera Calibrator")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        
        self.in_calibration_mode = False
        self.calibration_manager = CalibrationManager()
        self.camera_views = {}

        # --- Control Panel ---
        control_frame = tk.Frame(self, pady=10)
        control_frame.pack(fill=tk.X)
        
        self.calibrate_btn = ttk.Button(control_frame, text="Start Calibration", command=self.toggle_calibration)
        self.calibrate_btn.pack(side=tk.LEFT, padx=10)
        
        self.info_label = ttk.Label(control_frame, text="Click 'Start Calibration' then select the same object in two different views.")
        self.info_label.pack(side=tk.LEFT, padx=10)

        # --- Camera Grid ---
        self.camera_grid_frame = tk.Frame(self)
        self.camera_grid_frame.pack(fill=tk.BOTH, expand=True)
        
        self.setup_cameras()

    def setup_cameras(self):
        available_cams = list_cameras()
        if not available_cams:
            messagebox.showerror("Error", "No cameras found!")
            self.destroy()
            return
        
        # Create a grid layout
        num_cams = len(available_cams)
        cols = math.ceil(math.sqrt(num_cams))
        rows = math.ceil(num_cams / cols)
        
        for i, cam_idx in enumerate(available_cams):
            row = i // cols
            col = i % cols
            
            view = CameraView(self.camera_grid_frame, cam_idx, self.calibration_manager)
            view.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            self.camera_views[cam_idx] = view
            view.start()
            
        for i in range(rows): self.camera_grid_frame.grid_rowconfigure(i, weight=1)
        for i in range(cols): self.camera_grid_frame.grid_columnconfigure(i, weight=1)

    def toggle_calibration(self):
        self.in_calibration_mode = not self.in_calibration_mode
        if self.in_calibration_mode:
            self.calibrate_btn.config(text="Stop Calibration")
            self.info_label.config(text="CALIBRATION ACTIVE: Select a box in cam 1, then the same object in cam 2.")
            self.calibration_manager.reset()
        else:
            self.calibrate_btn.config(text="Start Calibration")
            self.info_label.config(text="Click 'Start Calibration' to begin.")

        for view in self.camera_views.values():
            view.set_calibration_mode(self.in_calibration_mode)
            
    def on_close(self):
        for view in self.camera_views.values():
            view.stop()
        self.destroy()

if __name__ == "__main__":
    app = MainApp()
    app.mainloop()
