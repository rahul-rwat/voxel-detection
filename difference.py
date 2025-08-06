import tkinter as tk
from tkinter import ttk
import cv2
import threading
import queue
from PIL import Image, ImageTk
import numpy as np
import time

def list_cameras(max_cams=5):
    cams = []
    for idx in range(max_cams):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cams.append(idx)
            cap.release()
    return cams

class CameraCaptureThread(threading.Thread):
    def __init__(self, cam_index, frame_queue, stop_event, width=640, height=480):
        super().__init__()
        self.cam_index = cam_index
        self.frame_queue = frame_queue
        self.stop_event = stop_event
        self.width = width
        self.height = height
        self.cap = None

    def run(self):
        self.cap = cv2.VideoCapture(self.cam_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                continue
            if not self.frame_queue.full():
                self.frame_queue.put(frame)
            time.sleep(0.01)
        self.cap.release()

class DiffViewerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Real-Time Frame Difference with Minimum Bounding Boxes")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # Camera selection
        self.cams = list_cameras()
        self.selected_cam = tk.IntVar(value=self.cams[0] if self.cams else -1)
        ttk.Label(self, text="Select Camera:").grid(row=0, column=0, padx=5, pady=5)
        self.cam_combo = ttk.Combobox(self, values=self.cams, textvariable=self.selected_cam, state="readonly")
        self.cam_combo.grid(row=0, column=1, padx=5, pady=5)
        self.cam_combo.bind("<<ComboboxSelected>>", self.on_camera_change)

        # Start/Stop buttons
        self.start_btn = ttk.Button(self, text="Start", command=self.start_camera)
        self.start_btn.grid(row=1, column=0, padx=5, pady=5)
        self.stop_btn = ttk.Button(self, text="Stop", command=self.stop_camera, state="disabled")
        self.stop_btn.grid(row=1, column=1, padx=5, pady=5)

        # Video display
        self.display_width = 640
        self.display_height = 480
        self.image_label = tk.Label(self, width=self.display_width, height=self.display_height)
        self.image_label.grid(row=2, column=0, columnspan=2, padx=5, pady=5)

        # Internal state
        self.frame_queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.capture_thread = None
        self.current_image = None
        self.prev_gray = None

        self.min_box_size = 50  # Minimum bounding box width and height

    def start_camera(self):
        self.stop_event.clear()
        cam_idx = self.selected_cam.get()
        self.capture_thread = CameraCaptureThread(cam_idx, self.frame_queue, self.stop_event,
                                                 width=self.display_width, height=self.display_height)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.after(0, self.update_frame)

    def stop_camera(self):
        self.stop_event.set()
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.prev_gray = None

    def on_camera_change(self, event=None):
        self.stop_camera()
        self.after(200, self.start_camera)

    def update_frame(self):
        try:
            frame = self.frame_queue.get_nowait()
        except queue.Empty:
            self.after(10, self.update_frame)
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display_img = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)  # black background

        if self.prev_gray is not None:
            diff_img = cv2.absdiff(self.prev_gray, gray)
            _, mask = cv2.threshold(diff_img, 25, 255, cv2.THRESH_BINARY)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)

                # Enforce minimum bounding box size (50x50)
                if w < self.min_box_size:
                    diff = self.min_box_size - w
                    x = max(0, x - diff // 2)
                    w = self.min_box_size
                    if x + w > gray.shape[1]:
                        x = gray.shape[1] - w

                if h < self.min_box_size:
                    diff = self.min_box_size - h
                    y = max(0, y - diff // 2)
                    h = self.min_box_size
                    if y + h > gray.shape[0]:
                        y = gray.shape[0] - h

                # Draw red bounding box on the black background
                cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 0, 255), 2)

            # Show difference pixels as white for visibility
            display_img[mask > 0] = [255, 255, 255]

        self.prev_gray = gray

        img = Image.fromarray(display_img)
        imgtk = ImageTk.PhotoImage(image=img)
        self.current_image = imgtk  # keep reference
        self.image_label.configure(image=imgtk)

        if not self.stop_event.is_set():
            self.after(10, self.update_frame)

    def on_close(self):
        self.stop_camera()
        self.destroy()

if __name__ == "__main__":
    app = DiffViewerApp()
    app.mainloop()
