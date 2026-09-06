import torch
import torch.nn.functional as F
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import threading
import tempfile
from pathlib import Path

# Import from the training scripts
from Face_dectection_train import (
    MultiScaleFaceDetector, generate_anchors, letterbox,
    decode_boxes, IMAGE_SIZE as DET_IMG_SIZE
)
from face_recog_train import ResNet18

# =========================
# CONFIGURATION
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "models/face_recognition_v1.pth"
DETECTOR_PATH = "models/face_detection.pth"
IMAGE_SIZE = DET_IMG_SIZE          # 640
FACE_MARGIN = 0.2
T_ACCEPT = 0.65
T_REJECT = 0.80
MIN_FACE_SIZE = 60
MIN_SHARPNESS = 50.0
MIN_SIMILARITY = 0.3

# =========================
# LOCAL NMS
# =========================
def nms(boxes, scores, iou_threshold=0.1):
    if boxes.numel() == 0:
        return torch.tensor([], dtype=torch.long, device=DEVICE)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i.item())
        if order.numel() == 1:
            break
        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])
        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou < iou_threshold]
    return torch.tensor(keep, device=DEVICE)

# =========================
# QUALITY FILTERS
# =========================
def is_blurry(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# =========================
# FACE DETECTION & PREPROCESS
# =========================
def detect_and_preprocess(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, None, []

    img_letter, scale, pad_x, pad_y = letterbox(img)
    tensor = torch.from_numpy(img_letter).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out3, out4, out5 = detector(tensor)
        preds = torch.cat([
            out3.permute(0, 2, 3, 1).reshape(1, -1, 5),
            out4.permute(0, 2, 3, 1).reshape(1, -1, 5),
            out5.permute(0, 2, 3, 1).reshape(1, -1, 5)
        ], dim=1)[0]

    conf = torch.sigmoid(preds[:, 4])
    mask = conf > 0.7
    if mask.sum() == 0:
        return None, img, []

    boxes = decode_boxes(anchors[mask], preds[mask, :4])
    keep = nms(boxes, conf[mask])
    boxes = boxes[keep].cpu().numpy()

    h, w = img.shape[:2]
    face_tensors = []
    face_crops = []

    for box in boxes:
        x1 = (box[0] - pad_x) / scale
        y1 = (box[1] - pad_y) / scale
        x2 = (box[2] - pad_x) / scale
        y2 = (box[3] - pad_y) / scale
        x1 = max(0.0, min(w - 1.0, x1))
        y1 = max(0.0, min(h - 1.0, y1))
        x2 = max(0.0, min(w - 1.0, x2))
        y2 = max(0.0, min(h - 1.0, y2))
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        if x2 <= x1 or y2 <= y1:
            continue

        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * FACE_MARGIN), int(bh * FACE_MARGIN)
        x1 = max(0, x1 - mx)
        y1 = max(0, y1 - my)
        x2 = min(w, x2 + mx)
        y2 = min(h, y2 + my)
        side = max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, cx + side // 2)
        y2 = min(h, cy + side // 2)

        if x2 <= x1 or y2 <= y1:
            continue

        face_crop = img[y1:y2, x1:x2]
        if face_crop.shape[0] < MIN_FACE_SIZE or face_crop.shape[1] < MIN_FACE_SIZE:
            continue
        if is_blurry(face_crop) < MIN_SHARPNESS:
            continue

        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (128, 128))
        tensor_face = torch.from_numpy(face_resized).permute(2, 0, 1).float() / 255.0
        face_tensors.append(tensor_face)
        face_crops.append(face_crop)

    if not face_tensors:
        return None, img, []
    return torch.stack(face_tensors).to(DEVICE), img, face_crops

# =========================
# CAMERA CAPTURE HELPER
# =========================
def capture_image_from_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Could not open webcam.")
        return None

    # Create a named window and set instructions
    cv2.namedWindow("Capture Face - Press SPACE to capture, ESC to cancel")
    captured_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, "Press SPACE to capture, ESC to cancel", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Capture Face - Press SPACE to capture, ESC to cancel", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # SPACE
            captured_frame = frame.copy()
            break
        elif key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured_frame is None:
        return None

    # Save captured frame to a temporary file
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        temp_path = tmp.name
        cv2.imwrite(temp_path, captured_frame)
    return temp_path

# =========================
# MATCH DISPLAY WIDGET
# =========================
class MatchDisplay(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        canvas = tk.Canvas(self)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scroll_frame = tk.Frame(canvas)
        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def clear(self):
        for w in self.scroll_frame.winfo_children():
            w.destroy()

    def add_match(self, face1, face2, text):
        row = tk.Frame(self.scroll_frame, bd=1, relief="solid", padx=5, pady=5)
        row.pack(fill="x", pady=5)
        img1 = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(face1, cv2.COLOR_BGR2RGB)).resize((120, 120)))
        lbl1 = tk.Label(row, image=img1)
        lbl1.image = img1
        lbl1.pack(side=tk.LEFT, padx=5)
        txt = tk.Label(row, text=text, font=("Consolas", 10), justify=tk.LEFT)
        txt.pack(side=tk.LEFT, padx=10)
        img2 = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(face2, cv2.COLOR_BGR2RGB)).resize((120, 120)))
        lbl2 = tk.Label(row, image=img2)
        lbl2.image = img2
        lbl2.pack(side=tk.LEFT, padx=5)

# =========================
# MAIN APPLICATION
# =========================
class FaceMatchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Match Viewer")
        self.root.geometry("1200x800")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.img1_path = None
        self.img2_path = None
        self.compare_thread = None
        self.running = False

        self.load_models()
        self.create_widgets()
        self.update_status("Ready. Select or capture two images to compare.")

    def load_models(self):
        global model, detector, anchors
        model = ResNet18(embedding_dim=512).to(DEVICE)
        if not Path(CHECKPOINT_PATH).exists():
            raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        model.eval()

        detector = MultiScaleFaceDetector().to(DEVICE)
        if not Path(DETECTOR_PATH).exists():
            raise FileNotFoundError(f"Detector checkpoint not found: {DETECTOR_PATH}")
        detector.load_state_dict(torch.load(DETECTOR_PATH, map_location=DEVICE))
        detector.eval()

        anchors = generate_anchors().to(DEVICE)

    def create_widgets(self):
        top_frame = tk.Frame(self.root)
        top_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        top_frame.columnconfigure(0, weight=1)
        top_frame.columnconfigure(1, weight=1)
        top_frame.rowconfigure(0, weight=1)

        self.panel1 = tk.Label(top_frame, text="Image 1", bg="#eee", relief=tk.SUNKEN)
        self.panel1.grid(row=0, column=0, sticky="nsew", padx=5)
        self.panel2 = tk.Label(top_frame, text="Image 2", bg="#eee", relief=tk.SUNKEN)
        self.panel2.grid(row=0, column=1, sticky="nsew", padx=5)

        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(fill=tk.X, padx=10, pady=5)

        # Row 1: Select image buttons
        sel_frame = tk.Frame(ctrl_frame)
        sel_frame.pack(fill=tk.X, pady=2)
        tk.Button(sel_frame, text="Select Image 1", command=self.select_image1, width=15).pack(side=tk.LEFT, padx=5)
        tk.Button(sel_frame, text="Select Image 2", command=self.select_image2, width=15).pack(side=tk.LEFT, padx=5)

        # Row 2: Capture from camera buttons
        cap_frame = tk.Frame(ctrl_frame)
        cap_frame.pack(fill=tk.X, pady=2)
        tk.Button(cap_frame, text="📷 Capture Image 1", command=self.capture_image1, width=18,
                  bg="#2196F3", fg="white").pack(side=tk.LEFT, padx=5)
        tk.Button(cap_frame, text="📷 Capture Image 2", command=self.capture_image2, width=18,
                  bg="#2196F3", fg="white").pack(side=tk.LEFT, padx=5)

        # Row 3: Compare button and status
        compare_frame = tk.Frame(ctrl_frame)
        compare_frame.pack(fill=tk.X, pady=5)
        self.compare_btn = tk.Button(compare_frame, text="COMPARE", bg="#4CAF50", fg="white", font=("", 10, "bold"),
                                     command=self.start_comparison, width=15)
        self.compare_btn.pack(side=tk.LEFT, padx=20)
        self.status_var = tk.StringVar(value="Ready")
        status_label = tk.Label(compare_frame, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor=tk.W)
        status_label.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)

        match_frame = tk.LabelFrame(self.root, text="Matches", padx=5, pady=5)
        match_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.match_display = MatchDisplay(match_frame)
        self.match_display.pack(fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(self.root, height=8, wrap=tk.WORD)
        self.result_text.pack(fill=tk.X, padx=10, pady=5)

    def select_image1(self):
        path = filedialog.askopenfilename(title="Select first image", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            self.img1_path = path
            self.display_image_on_panel(self.panel1, path)
            self.update_status(f"Loaded: {Path(path).name}")

    def select_image2(self):
        path = filedialog.askopenfilename(title="Select second image", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            self.img2_path = path
            self.display_image_on_panel(self.panel2, path)
            self.update_status(f"Loaded: {Path(path).name}")

    def capture_image1(self):
        self._capture_for_slot(1)

    def capture_image2(self):
        self._capture_for_slot(2)

    def _capture_for_slot(self, slot):
        self.update_status("Opening camera... Press SPACE to capture, ESC to cancel.")
        # Run camera in a separate thread to avoid freezing GUI
        def capture_worker():
            temp_path = capture_image_from_camera()
            if temp_path:
                # Schedule UI update on main thread
                self.root.after(0, lambda: self._set_captured_image(slot, temp_path))
            else:
                self.root.after(0, lambda: self.update_status("Capture cancelled or failed."))
        threading.Thread(target=capture_worker, daemon=True).start()

    def _set_captured_image(self, slot, temp_path):
        if slot == 1:
            self.img1_path = temp_path
            self.display_image_on_panel(self.panel1, temp_path)
            self.update_status(f"Captured: {Path(temp_path).name}")
        else:
            self.img2_path = temp_path
            self.display_image_on_panel(self.panel2, temp_path)
            self.update_status(f"Captured: {Path(temp_path).name}")

    def display_image_on_panel(self, panel, path):
        try:
            img = Image.open(path)
            panel.update_idletasks()
            max_w = max(panel.winfo_width(), 200)
            max_h = max(panel.winfo_height(), 200)
            img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            panel.configure(image=photo, text="")
            panel.image = photo
        except Exception as e:
            panel.configure(text=f"Error loading\n{Path(path).name}", image="")
            self.update_status(f"Error: {e}")

    def start_comparison(self):
        if not self.img1_path or not self.img2_path:
            self.update_status("Please select or capture both images first.")
            return
        if self.running:
            return
        self.running = True
        self.compare_btn.config(state=tk.DISABLED, text="Comparing...")
        self.result_text.delete(1.0, tk.END)
        self.match_display.clear()
        self.update_status("Processing...")
        self.compare_thread = threading.Thread(target=self.compare_images_worker, daemon=True)
        self.compare_thread.start()
        self.poll_comparison()

    def compare_images_worker(self):
        try:
            faces1, _, crops1 = detect_and_preprocess(self.img1_path)
            faces2, _, crops2 = detect_and_preprocess(self.img2_path)
            if faces1 is None or faces2 is None or len(faces1) == 0 or len(faces2) == 0:
                self.result = {"error": "No valid faces detected in one or both images."}
                return
            with torch.no_grad():
                emb1 = model(faces1)
                emb2 = model(faces2)
                emb1 = F.normalize(emb1, dim=1)
                emb2 = F.normalize(emb2, dim=1)
            sim_matrix = torch.matmul(emb1, emb2.T).cpu().numpy()
            used_j = set()
            matches = []
            for i in range(sim_matrix.shape[0]):
                best_j = np.argmax(sim_matrix[i])
                if best_j in used_j:
                    continue
                sim = sim_matrix[i, best_j]
                if sim < MIN_SIMILARITY:
                    continue
                used_j.add(best_j)
                matches.append((sim, 1 - sim, i, best_j))
            matches.sort(reverse=True)
            self.result = {"matches": matches, "crops1": crops1, "crops2": crops2, "error": None}
        except Exception as e:
            self.result = {"error": str(e)}

    def poll_comparison(self):
        if self.compare_thread and self.compare_thread.is_alive():
            self.root.after(100, self.poll_comparison)
            return
        self.running = False
        self.compare_btn.config(state=tk.NORMAL, text="COMPARE")
        if hasattr(self, "result") and self.result.get("error"):
            self.update_status(f"Error: {self.result['error']}")
            self.result_text.insert(tk.END, f"❌ {self.result['error']}\n")
            return
        matches = self.result.get("matches", [])
        crops1 = self.result.get("crops1", [])
        crops2 = self.result.get("crops2", [])
        if not matches:
            self.update_status("No matching faces found.")
            self.result_text.insert(tk.END, "❌ No matches above similarity threshold.\n")
            return
        displayed = 0
        for sim, dist, i, j in matches:
            if dist > T_REJECT:
                continue
            status = "✅ MATCH" if dist < T_ACCEPT else "⚠️ POSSIBLE"
            text = (f"{status}\nFace1-{i} ↔ Face2-{j}\nSimilarity: {sim:.4f}\nDistance: {dist:.4f}")
            self.match_display.add_match(crops1[i], crops2[j], text)
            self.result_text.insert(tk.END, f"{status}  F1-{i} ↔ F2-{j}   sim={sim:.3f}  dist={dist:.3f}\n")
            displayed += 1
        if displayed == 0:
            self.result_text.insert(tk.END, "⚠️ All matches above REJECT threshold. Try different images.\n")
        self.update_status(f"Comparison done. {displayed} match(es) shown.")

    def update_status(self, msg):
        self.status_var.set(msg)
        self.root.update_idletasks()

# =========================
# RUN APPLICATION
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = FaceMatchApp(root)
    root.mainloop()
