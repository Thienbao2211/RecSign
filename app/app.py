import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from RecSign.app.detector import IMAGE_EXTS, VIDEO_EXTS, TrafficSignDetector, to_h264

st.set_page_config(page_title="Nhận diện biển báo giao thông", page_icon="🚦", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------- Sidebar -----------------------------
st.sidebar.header("⚙️ Cấu hình")
yolo_path = st.sidebar.text_input("Model YOLO (.pt)", os.path.join(BASE, "models", "yolo_traffic_signs_best.pt"))
cnn_path = st.sidebar.text_input("Model CNN crop (.keras) - tùy chọn", os.path.join(BASE, "models", "cnn_crop_classifier.keras"))
conf_th = st.sidebar.slider("Ngưỡng tin cậy (CONF_THRESHOLD)", 0.05, 0.95, 0.25, 0.05)
use_cnn = st.sidebar.checkbox("Kết hợp YOLO + CNN crop", value=True)
frame_step = st.sidebar.number_input("Xử lý mỗi N khung hình (video)", 1, 10, 1,
                                     help="Đặt 2-3 để video dài chạy nhanh hơn.")


@st.cache_resource(show_spinner="Đang tải model...")
def load_detector(yolo_p, cnn_p):
    return TrafficSignDetector(yolo_p, cnn_p)


# ----------------------------- Main -----------------------------
st.title("🚦 Nhận diện biển báo giao thông Việt Nam")
st.caption("YOLOv8 + CNN (MobileNetV2) — tải lên hình ảnh hoặc video để nhận diện.")

if not os.path.exists(yolo_path):
    st.error(f"Chưa tìm thấy model YOLO tại: `{yolo_path}`\n\n"
             "Hãy tải file `yolo_traffic_signs_best.pt` từ Kaggle "
             "(`/kaggle/working/TrafficSign_Models/`) và đặt vào thư mục `models/`.")
    st.stop()

detector = load_detector(yolo_path, cnn_path if use_cnn else None)
if use_cnn and detector.cnn is None:
    msg = detector.cnn_error or "không tìm thấy file"
    st.sidebar.warning(f"Không dùng được CNN ({msg[:150]}). Đang chạy chỉ với YOLO.")

uploaded = st.file_uploader(
    "Chọn hình ảnh hoặc video",
    type=[e.lstrip(".") for e in IMAGE_EXTS + VIDEO_EXTS],
)

if uploaded is None:
    st.info("👆 Hãy tải lên một hình ảnh hoặc video để bắt đầu.")
    st.stop()

ext = os.path.splitext(uploaded.name)[1].lower()

# ----------------------------- Hình ảnh -----------------------------
if ext in IMAGE_EXTS:
    img_bgr = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Không đọc được file ảnh.")
        st.stop()

    with st.spinner("Đang nhận diện..."):
        dets = detector.detect(img_bgr, conf_th, use_cnn)
        vis = detector.draw(img_bgr, dets)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption=f"Ảnh dự đoán: {uploaded.name}",
                 use_container_width=True)
    with col2:
        st.subheader("Kết quả")
        if not dets:
            st.warning("Không phát hiện được biển báo giao thông nào.")
        else:
            for i, d in enumerate(dets, 1):
                st.markdown(f"**{i}.** Biển báo: **{d['name']}** (ID {d['cls']}) | "
                            f"Độ tin cậy: **{d['conf'] * 100:.1f}%**")

# ----------------------------- Video -----------------------------
elif ext in VIDEO_EXTS:
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "input" + ext)
        raw_out = os.path.join(tmp, "raw.mp4")
        web_out = os.path.join(tmp, "output.mp4")
        with open(in_path, "wb") as f:
            f.write(uploaded.getvalue())

        bar = st.progress(0.0, text="Đang xử lý video...")
        try:
            n_frames, seen, best_frame = detector.process_video(
                in_path, raw_out, conf_th, use_cnn, int(frame_step),
                progress_cb=lambda p: bar.progress(p, text=f"Đang xử lý video... {p * 100:.0f}%"),
            )
        except Exception as e:  # noqa: BLE001
            bar.empty()
            st.error(f"Lỗi khi xử lý video: {e}")
            st.stop()
        bar.empty()

        # Chuyển sang H.264 để trình duyệt phát được
        try:
            to_h264(raw_out, web_out)
            final_path = web_out
        except Exception:  # noqa: BLE001
            final_path = raw_out
            st.warning("Không chuyển được sang H.264 nên có thể video không xem trực tiếp được; "
                       "hãy tải về để xem.")
        with open(final_path, "rb") as f:
            video_bytes = f.read()

    st.success(f"Đã xử lý xong {n_frames} khung hình từ video: {uploaded.name}")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.video(video_bytes)
        st.download_button("⬇️ Tải video kết quả", video_bytes,
                           file_name="output_traffic_signs.mp4", mime="video/mp4")
        if best_frame is not None:
            st.image(cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB),
                     caption="Khung hình minh họa (nhiều biển báo nhất)", use_container_width=True)
    with col2:
        st.subheader("Các biển báo phát hiện được")
        if not seen:
            st.warning("Không phát hiện được biển báo giao thông nào trong video.")
        else:
            ordered = sorted(seen.items(), key=lambda x: -x[1]["count"])
            for i, (name, info) in enumerate(ordered, 1):
                st.markdown(f"**{i}.** **{name}** (ID {info['cls']}) | "
                            f"Tin cậy cao nhất: **{info['max_conf'] * 100:.1f}%**")
else:
    st.error("Định dạng file không được hỗ trợ.")
