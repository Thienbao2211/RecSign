"""Logic nhận diện biển báo (YOLOv8 + CNN crop) - lấy từ Cell 7 của notebook."""
import os
import subprocess
from collections import defaultdict

import cv2
import numpy as np

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class TrafficSignDetector:
    def __init__(self, yolo_path, cnn_path=None):
        from ultralytics import YOLO

        self.yolo = YOLO(yolo_path)
        # Tên lớp được lưu sẵn trong model YOLO (từ file yolo_dataset.yaml lúc train)
        self.names = {int(k): v for k, v in self.yolo.names.items()}

        self.cnn = None
        self.cnn_error = None
        self.cls_size = 96
        if cnn_path and os.path.exists(cnn_path):
            try:
                from tensorflow import keras

                self.cnn = keras.models.load_model(cnn_path, compile=False)
                self.cls_size = int(self.cnn.input_shape[1])
            except Exception as e:  # noqa: BLE001
                self.cnn_error = str(e)

    # ------------------------------------------------------------------
    def detect(self, frame_bgr, conf=0.25, use_cnn=True):
        """Trả về list dict: box, cls, conf, name (logic kết hợp YOLO + CNN như notebook)."""
        h, w = frame_bgr.shape[:2]
        results = self.yolo.predict(source=frame_bgr, conf=conf, imgsz=640, verbose=False)

        raw = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                raw.append((x1, y1, x2, y2, int(box.cls[0].item()), float(box.conf[0].item())))

        # Dự đoán CNN theo batch cho tất cả vùng crop của khung hình
        probs_list = [None] * len(raw)
        if use_cnn and self.cnn is not None and raw:
            crops, idxs = [], []
            for i, (x1, y1, x2, y2, _, _) in enumerate(raw):
                bw, bh = x2 - x1, y2 - y1
                cx1 = int(max(0, x1 - 0.10 * bw))
                cy1 = int(max(0, y1 - 0.10 * bh))
                cx2 = int(min(w, x2 + 0.10 * bw))
                cy2 = int(min(h, y2 + 0.10 * bh))
                crop = frame_bgr[cy1:cy2, cx1:cx2]
                if crop.shape[0] >= 8 and crop.shape[1] >= 8:
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    rgb = cv2.resize(rgb, (self.cls_size, self.cls_size),
                                     interpolation=cv2.INTER_AREA).astype("float32")
                    crops.append(rgb)
                    idxs.append(i)
            if crops:
                probs = self.cnn(np.stack(crops), training=False).numpy()
                for i, p in zip(idxs, probs):
                    probs_list[i] = p

        dets = []
        for (x1, y1, x2, y2, yolo_cls, yolo_conf), probs in zip(raw, probs_list):
            final_cls, final_conf = yolo_cls, yolo_conf
            if probs is not None and yolo_cls < len(probs):
                cnn_cls = int(np.argmax(probs))
                score_yolo = (yolo_conf + float(probs[yolo_cls])) / 2.0
                if cnn_cls == yolo_cls:
                    final_cls, final_conf = yolo_cls, score_yolo
                else:
                    score_cnn = float(probs[cnn_cls]) / 2.0
                    if score_cnn > score_yolo:
                        final_cls, final_conf = cnn_cls, score_cnn
                    else:
                        final_cls, final_conf = yolo_cls, score_yolo
            dets.append({
                "box": (x1, y1, x2, y2),
                "cls": final_cls,
                "conf": final_conf,
                "name": self.names.get(final_cls, f"Lớp {final_cls}"),
            })
        return dets

    # ------------------------------------------------------------------
    @staticmethod
    def draw(frame_bgr, dets):
        vis = frame_bgr.copy()
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            p1 = (int(round(x1)), int(round(y1)))
            p2 = (int(round(x2)), int(round(y2)))
            cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
            cv2.putText(vis, f"ID {d['cls']}: {d['conf'] * 100:.0f}%",
                        (p1[0], max(18, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return vis

    # ------------------------------------------------------------------
    def process_video(self, in_path, out_path, conf=0.25, use_cnn=True, frame_step=1,
                      progress_cb=None):
        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            raise RuntimeError("Không mở được file video.")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        seen = defaultdict(lambda: {"count": 0, "max_conf": 0.0, "cls": None})
        best_frame, best_n = None, -1
        last_dets, idx = [], 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % frame_step == 0:
                last_dets = self.detect(frame, conf, use_cnn)
                for d in last_dets:
                    s = seen[d["name"]]
                    s["count"] += 1
                    s["cls"] = d["cls"]
                    s["max_conf"] = max(s["max_conf"], d["conf"])
            # Khung bị bỏ qua vẫn dùng lại khung vẽ gần nhất để video không bị nhấp nháy
            vis = self.draw(frame, last_dets)
            if len(last_dets) > best_n and last_dets:
                best_n, best_frame = len(last_dets), vis
            writer.write(vis)
            idx += 1
            if progress_cb and total:
                progress_cb(min(idx / total, 1.0))

        cap.release()
        writer.release()
        return idx, dict(seen), best_frame


def to_h264(src, dst):
    """mp4v của OpenCV không phát được trên trình duyệt -> chuyển sang H.264."""
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [exe, "-y", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-an", dst],
        check=True, capture_output=True,
    )
