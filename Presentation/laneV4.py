"""
Lightweight Lane Detection System -- Desktop App

Run this locally (VS Code, terminal, etc). Put your trained model file in
the same folder as this script (or edit MODEL_PATH below), then run:

    python lane_detection_app.py

Requires: tensorflow, opencv-python, pillow, numpy
Install with:
    pip install tensorflow opencv-python pillow numpy
"""

import os
import time
import threading
import numpy as np
import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf

# ---------------------------------------------------------------------
# CONFIG -- edit these if your model file has a different name/location
# ---------------------------------------------------------------------
MODEL_PATH = "best_model_large.keras"
INPUT_SIZE = (256, 256)
THRESHOLD = 0.5


# ---------------------------------------------------------------------
# Preprocessing (self-contained -- same logic used during training)
# ---------------------------------------------------------------------
def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def get_roi_vertices(img_width, img_height):
    return np.array([[
        (int(0.15 * img_width), int(0.20 * img_height)),
        (int(0.85 * img_width), int(0.20 * img_height)),
        (int(1.0 * img_width), int(0.40 * img_height)),
        (int(1.0 * img_width), img_height),
        (int(0.0 * img_width), img_height),
        (int(0.0 * img_width), int(0.40 * img_height)),
    ]], dtype=np.int32)


def apply_roi_mask(image):
    h, w = image.shape[:2]
    vertices = get_roi_vertices(w, h)
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, vertices, (255, 255, 255))
    return cv2.bitwise_and(image, mask)


def preprocess_image(image, target_size=INPUT_SIZE, use_roi=True):
    enhanced = apply_clahe(image)
    if use_roi:
        enhanced = apply_roi_mask(enhanced)
    resized = cv2.resize(enhanced, target_size, interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32) / 255.0


# ---------------------------------------------------------------------
# Custom loss/metrics needed to load the .keras model file
# ---------------------------------------------------------------------
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    total = tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    dice = (2.0 * intersection + smooth) / (total + smooth)
    return 1.0 - tf.reduce_mean(dice)


def bce_dice_loss(y_true, y_pred):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + dice_loss(y_true, y_pred)


def iou_score(y_true, y_pred, threshold=0.5, smooth=1e-6):
    y_pred_bin = tf.cast(y_pred > threshold, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred_bin, axis=[1, 2, 3])
    union = (tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred_bin, axis=[1, 2, 3]) - intersection)
    return tf.reduce_mean((intersection + smooth) / (union + smooth))


def dice_coefficient(y_true, y_pred, threshold=0.5, smooth=1e-6):
    y_pred_bin = tf.cast(y_pred > threshold, tf.float32)
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred_bin, axis=[1, 2, 3])
    total = tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred_bin, axis=[1, 2, 3])
    return tf.reduce_mean((2.0 * intersection + smooth) / (total + smooth))


def load_lane_model(model_path):
    return tf.keras.models.load_model(
        model_path,
        custom_objects={
            "bce_dice_loss": bce_dice_loss,
            "iou_score": iou_score,
            "dice_coefficient": dice_coefficient,
        },
    )


def predict_on_frame(model, bgr_frame, threshold=THRESHOLD, min_contour_area=50):
    orig_h, orig_w = bgr_frame.shape[:2]

    x = preprocess_image(bgr_frame, use_roi=True)
    x_batch = np.expand_dims(x, axis=0)

    start = time.perf_counter()
    pred = model.predict(x_batch, verbose=0)[0]
    inference_ms = (time.perf_counter() - start) * 1000

    # 1. Binary thresholding & Morphological operations
    raw_mask = (pred[:, :, 0] > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)

    # Upscale cleaned mask to original frame dimensions
    mask_full = cv2.resize(cleaned_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
      # --- NEW: only keep detections in the lower part of the frame ---
    LANE_REGION_TOP = 0.55   # fraction of image height where lane search starts (0=top, 1=bottom)
    cutoff_y = int(orig_h * LANE_REGION_TOP)
    mask_full[:cutoff_y, :] = 0
    # -----------------------------------------------------------------
    # 2. Contour extraction and filtering
    contours, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered_mask = np.zeros_like(mask_full)
    curve_overlay = np.zeros_like(bgr_frame)

    for cnt in contours:
        if cv2.contourArea(cnt) >= min_contour_area:
            cv2.drawContours(filtered_mask, [cnt], -1, 1, thickness=cv2.FILLED)
            
            # 3. 2nd-order Polynomial curve fitting
            pts = cnt.reshape(-1, 2)
            if len(pts) >= 3:
                y_pts = pts[:, 1]
                x_pts = pts[:, 0]
                try:
                    poly_coeffs = np.polyfit(y_pts, x_pts, 2)
                    y_eval = np.linspace(np.min(y_pts), np.max(y_pts), int(np.max(y_pts) - np.min(y_pts) + 1))
                    x_eval = poly_coeffs[0] * (y_eval ** 2) + poly_coeffs[1] * y_eval + poly_coeffs[2]
                    
                    curve_pts = np.vstack((x_eval, y_eval)).T.astype(np.int32)
                    cv2.polylines(curve_overlay, [curve_pts], isClosed=False, color=(0, 255, 0), thickness=3)
                except np.linalg.LinAlgError:
                    pass

    base_rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    
    # Blend fitted polynomial overlay onto the original frame
    overlay_bgr = cv2.addWeighted(bgr_frame, 1.0, curve_overlay, 0.8, 0)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    mask_rgb = cv2.cvtColor(filtered_mask * 255, cv2.COLOR_GRAY2RGB)

    return base_rgb, overlay_rgb, mask_rgb, inference_ms


# ---------------------------------------------------------------------
# GUI Application
# ---------------------------------------------------------------------
class LaneDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Lightweight Lane Detection System")
        self.root.geometry("1000x800")

        self.model = None
        self.param_count = 0
        self.stop_event = threading.Event()
        self.worker_thread = None

        self._build_ui()
        self._load_model()

    # ---- UI layout ----
    def _build_ui(self):
        title = tk.Label(self.root, text="Lightweight Lane Detection System",
                          font=("Segoe UI", 20, "bold"))
        title.pack(pady=15)

        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=5)

        self.btn_live = tk.Button(button_frame, text="Live Camera", width=15,
                                   bg="#3d7ec2", fg="white",
                                   command=self.start_live_camera)
        self.btn_live.grid(row=0, column=0, padx=5)

        self.btn_image = tk.Button(button_frame, text="Upload Image", width=15,
                                    bg="#3d7ec2", fg="white",
                                    command=self.upload_image)
        self.btn_image.grid(row=0, column=1, padx=5)

        self.btn_video = tk.Button(button_frame, text="Upload Video", width=15,
                                    bg="#3d7ec2", fg="white",
                                    command=self.upload_video)
        self.btn_video.grid(row=0, column=2, padx=5)

        self.btn_stop = tk.Button(button_frame, text="Stop", width=15,
                                   bg="#c0392b", fg="white",
                                   command=self.stop_processing)
        self.btn_stop.grid(row=0, column=3, padx=5)

        options_frame = tk.Frame(self.root)
        options_frame.pack(pady=8)

        self.show_overlay_var = tk.BooleanVar(value=True)
        self.show_mask_var = tk.BooleanVar(value=False)

        tk.Checkbutton(options_frame, text="Show Lane Overlay",
                        variable=self.show_overlay_var).grid(row=0, column=0, padx=10)
        tk.Checkbutton(options_frame, text="Show Binary Mask",
                        variable=self.show_mask_var).grid(row=0, column=1, padx=10)

        self.display_label = tk.Label(self.root, bg="black")
        self.display_label.pack(pady=10, expand=True, fill="both")

        status_frame = tk.Frame(self.root, bg="#e0e0e0")
        status_frame.pack(side="bottom", fill="x")

        self.status_var = tk.StringVar(value="Status: Ready")
        self.model_var = tk.StringVar(value="Model: (loading...)")
        self.params_var = tk.StringVar(value="Parameters: -")
        self.fps_var = tk.StringVar(value="FPS: -")
        self.inference_var = tk.StringVar(value="Inference: -")

        for var in [self.status_var, self.model_var, self.params_var,
                    self.fps_var, self.inference_var]:
            tk.Label(status_frame, textvariable=var, bg="#e0e0e0",
                     font=("Segoe UI", 9)).pack(side="left", padx=12, pady=4)

    # ---- Model loading ----
    def _load_model(self):
        if not os.path.isfile(MODEL_PATH):
            messagebox.showerror(
                "Model not found",
                f"Could not find '{MODEL_PATH}' in this folder.\n\n"
                f"Put your trained .keras model file next to this script, "
                f"or edit MODEL_PATH at the top of the file."
            )
            self.status_var.set("Status: Model not found")
            return

        self.status_var.set("Status: Loading model...")
        self.root.update()
        try:
            self.model = load_lane_model(MODEL_PATH)
            self.param_count = self.model.count_params()
            # warmup so the first real prediction isn't artificially slow
            _ = self.model.predict(np.zeros((1, *INPUT_SIZE, 3), dtype=np.float32), verbose=0)

            self.model_var.set(f"Model: {os.path.basename(MODEL_PATH)}")
            self.params_var.set(f"Parameters: {self.param_count:,}")
            self.status_var.set("Status: Model loaded, ready")
        except Exception as e:
            messagebox.showerror("Error loading model", str(e))
            self.status_var.set("Status: Failed to load model")

    # ---- Display helper ----
    def _display_frame(self, base_rgb, overlay_rgb, mask_rgb, inference_ms):
        show_overlay = self.show_overlay_var.get()
        show_mask = self.show_mask_var.get()

        if show_overlay and show_mask:
            combined = np.hstack([overlay_rgb, mask_rgb])
        elif show_overlay:
            combined = overlay_rgb
        elif show_mask:
            combined = mask_rgb
        else:
            combined = base_rgb

        img = Image.fromarray(combined)

        # fit to the display area while keeping aspect ratio -- scales UP
        # for small images and DOWN for large ones (PIL's thumbnail() only
        # ever shrinks, which is why this was staying tiny before)
        max_w = self.display_label.winfo_width() or 900
        max_h = self.display_label.winfo_height() or 500
        img_w, img_h = img.size
        scale = min(max_w / img_w, max_h / img_h)
        new_w, new_h = max(1, int(img_w * scale)), max(1, int(img_h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)

        photo = ImageTk.PhotoImage(img)
        self.display_label.configure(image=photo)
        self.display_label.image = photo  # keep a reference, avoid garbage collection

        fps = 1000 / inference_ms if inference_ms > 0 else 0
        self.fps_var.set(f"FPS: {fps:.1f}")
        self.inference_var.set(f"Inference: {inference_ms:.0f} ms")

    # ---- Image mode ----
    def upload_image(self):
        if self.model is None:
            messagebox.showwarning("No model", "Model isn't loaded yet.")
            return
        path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return

        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Error", f"Could not read image: {path}")
            return

        base_rgb, overlay_rgb, mask_rgb, ms = predict_on_frame(self.model, frame)
        self._display_frame(base_rgb, overlay_rgb, mask_rgb, ms)
        self.status_var.set(f"Status: Processed image - {os.path.basename(path)}")

    # ---- Video mode (runs in a background thread so the GUI stays responsive) ----
    def upload_video(self):
        if self.model is None:
            messagebox.showwarning("No model", "Model isn't loaded yet.")
            return
        path = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return

        self.stop_event.clear()
        self.status_var.set(f"Status: Playing video - {os.path.basename(path)}")
        self.worker_thread = threading.Thread(target=self._video_loop, args=(path,), daemon=True)
        self.worker_thread.start()

    def _video_loop(self, path):
        cap = cv2.VideoCapture(path)
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break
            base_rgb, overlay_rgb, mask_rgb, ms = predict_on_frame(self.model, frame)
            self.root.after(0, self._display_frame, base_rgb, overlay_rgb, mask_rgb, ms)
            time.sleep(0.01)  # small yield so the GUI thread can keep up
        cap.release()
        self.root.after(0, lambda: self.status_var.set("Status: Video finished"))

    # ---- Live camera mode (also runs in a background thread) ----
    def start_live_camera(self):
        if self.model is None:
            messagebox.showwarning("No model", "Model isn't loaded yet.")
            return
        self.stop_event.clear()
        self.status_var.set("Status: Live camera running")
        self.worker_thread = threading.Thread(target=self._live_loop, daemon=True)
        self.worker_thread.start()

    def _live_loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror(
                "Camera error", "Could not open webcam (index 0)."))
            return
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break
            base_rgb, overlay_rgb, mask_rgb, ms = predict_on_frame(self.model, frame)
            self.root.after(0, self._display_frame, base_rgb, overlay_rgb, mask_rgb, ms)
        cap.release()
        self.root.after(0, lambda: self.status_var.set("Status: Camera stopped"))

    # ---- Stop ----
    def stop_processing(self):
        self.stop_event.set()
        self.status_var.set("Status: Stopped")


if __name__ == "__main__":
    root = tk.Tk()
    app = LaneDetectionApp(root)
    root.mainloop()