import os, tempfile
import cv2, numpy as np, torch, streamlit as st
import mediapipe as mp
from PIL import Image
from torch import nn
from torchvision import models
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Deepfake Detector (experimental)")

@st.cache_resource
def load():
    tf = models.EfficientNet_B0_Weights.DEFAULT.transforms()
    net = models.efficientnet_b0()
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
    net.load_state_dict(torch.load(os.path.join(HERE, "model_v2.pth"), map_location="cpu"))
    net.eval()
    det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=os.path.join(HERE, "face.tflite"))))
    return tf, net, det

tf, net, detector = load()

def score(rgb):
    rgb = np.ascontiguousarray(rgb)
    found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).detections
    if found:
        b = found[0].bounding_box
        m = int(0.2 * b.width)
        rgb = rgb[max(b.origin_y - m, 0): b.origin_y + b.height + m,
                  max(b.origin_x - m, 0): b.origin_x + b.width + m]
    elif max(rgb.shape[:2]) > 300:  # small images may already be face crops
        return None
    with torch.no_grad():
        return net(tf(Image.fromarray(rgb)).unsqueeze(0)).softmax(1)[0, 0].item()  # class 0 = fake
        
def score_all(rgb):
    rgb = np.ascontiguousarray(rgb)
    found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).detections
    crops = []
    for d in found:
        b = d.bounding_box
        m = int(0.2 * b.width)
        crops.append(rgb[max(b.origin_y - m, 0): b.origin_y + b.height + m,
                         max(b.origin_x - m, 0): b.origin_x + b.width + m])
    if not crops:
        if max(rgb.shape[:2]) > 300:
            return []
        crops = [rgb]  # small image: treat as a face crop
    out = []
    with torch.no_grad():
        for c in crops:
            out.append(net(tf(Image.fromarray(c)).unsqueeze(0)).softmax(1)[0, 0].item())
    return out

def show(scores):
    if not scores:
        st.warning("No face found.")
        return
    avg = sum(scores) / len(scores)
    label = "Likely FAKE" if avg > 0.5 else "No strong signs of manipulation"
    (st.error if avg > 0.5 else st.success)(f"{label}: fake score {avg:.1%} ({len(scores)} faces checked)")

st.title("Deepfake Detector (experimental)")
st.caption("Trained on StyleGAN and Stable Diffusion faces. It can miss other AI generators and face-swap videos, so don't treat the result as proof.")

tab_img, tab_vid = st.tabs(["Image", "Video"])

with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="img")
    if up:
        img = Image.open(up).convert("RGB")
        st.image(img, width=300)
        scores = score_all(np.array(img))
        if not scores:
            st.warning("No face found.")
        for i, s in enumerate(scores, 1):
            (st.error if s > 0.5 else st.success)(f"Face {i}: fake score {s:.1%}")

with tab_vid:
    up = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi"], key="vid")
    if up:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
            f.write(up.read())
        cap = cv2.VideoCapture(f.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        scores = []
        with st.spinner("Analysing frames..."):
            for i in np.linspace(0, max(total - 1, 0), 16, dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if ok:
                    s = score(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if s is not None:
                        scores.append(s)
        cap.release()
        os.remove(f.name)
        show(scores)
