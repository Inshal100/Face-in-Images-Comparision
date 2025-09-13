# app.py
import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import requests

from insightface.app import FaceAnalysis

# ---------------------------
# UI CONFIG & STYLES
# ---------------------------
st.set_page_config(page_title="Face Recognition", page_icon="🧠", layout="centered")

CUSTOM_CSS = """
<style>
.block-container { padding-top: 2rem; max-width: 880px; }
.card {
  background: #0e1117; border: 1px solid rgba(255,255,255,0.08);
  border-radius: 16px; padding: 16px 18px;
  box-shadow: 0 2px 14px rgba(0,0,0,0.18);
}
.submit-wrap { margin-top: 16px; }
.face-overlay {
  position: fixed; top: 50%; left: 50%; width: 56vmin; height: 56vmin;
  border-radius: 50%; border: 4px solid rgba(255,255,255,0.9);
  transform: translate(-50%,-50%); pointer-events: none;
  box-shadow: 0 0 0 9999px rgba(0,0,0,0.35) inset, 0 0 30px rgba(0,0,0,0.35);
  z-index: 9999;
}
.badge { display: inline-block; padding: 6px 10px; border-radius: 12px; font-weight: 700; }
.badge.ok { background: #143d1e; color: #b6f6c9; border: 1px solid #1f6c34; }
.badge.no { background: #3d1414; color: #f6b6b6; border: 1px solid #6c1f1f; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.title("Face Recognition")
st.write(
    "Upload your **ID card image** and your **selfie**. "
    "We detect faces with **InsightFace** and compare them with **ArcFace embeddings**. "
    "This is robust to black-and-white ID photos and eyeglasses."
)

# ---------------------------
# HELPERS (IO + VIS)
# ---------------------------
def _read_bytes_to_bgr(data: bytes) -> np.ndarray:
    nparr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

def _fetch_url_image(url: str) -> np.ndarray:
    r = requests.get(url, timeout=12)
    r.raise_for_status()
    return _read_bytes_to_bgr(r.content)

def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def draw_box(img_bgr: np.ndarray, box, color=(40, 220, 120)) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box)
    out = img_bgr.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    return out

def crop_from_bbox(img_bgr: np.ndarray, box) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(x1, 0), max(y1, 0)
    return img_bgr[y1:y2, x1:x2]

# ---------------------------
# INSIGHTFACE: detector + embedder
# ---------------------------
@st.cache_resource(show_spinner=False)
def get_face_app():
    """
    buffalo_l = strong detector + ArcFace recognition (ONNX, via onnxruntime).
    """
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(1024, 1024))  # larger helps tiny printed faces on IDs
    return app

def detect_best_bbox(app: FaceAnalysis, img_bgr: np.ndarray):
    faces = app.get(img_bgr[:, :, ::-1])  # expects RGB
    if not faces:
        return None, None
    # pick largest face; also return detection score if present
    f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    score = getattr(f, "det_score", None)
    return np.array(f.bbox), score

def upscale_if_small(img_bgr: np.ndarray):
    h, w = img_bgr.shape[:2]
    if max(h, w) < 900:
        scale = 900.0 / max(h, w)
        up = cv2.resize(img_bgr, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
        return up, scale
    return img_bgr, 1.0

# ---------------------------
# ROBUST EMBEDDING (handles B/W + glasses)
# ---------------------------
def colorfulness(bgr: np.ndarray) -> float:
    # Hasler & Süsstrunk colorfulness metric (approx)
    b, g, r = cv2.split(bgr.astype(np.float32))
    rg = np.abs(r - g)
    yb = np.abs(0.5*(r + g) - b)
    mean_rg, std_rg = rg.mean(), rg.std()
    mean_yb, std_yb = yb.mean(), yb.std()
    return np.sqrt(std_rg**2 + std_yb**2) + 0.3*np.sqrt(mean_rg**2 + mean_yb**2)

def clahe_enhance(bgr: np.ndarray) -> np.ndarray:
    # CLAHE on L channel in LAB space (helps B/W printed photos)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def average_and_norm(vectors):
    if not vectors:
        return None
    v = np.mean(np.stack(vectors, axis=0), axis=0).astype(np.float32)
    v /= (np.linalg.norm(v) + 1e-12)
    return v

def embed_once(app: FaceAnalysis, img_bgr: np.ndarray):
    faces = app.get(img_bgr[:, :, ::-1])
    if not faces:
        return None, None, None
    f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    emb = f.normed_embedding.astype(np.float32)  # already L2-normalized
    return np.array(f.bbox), getattr(f, "det_score", None), emb

def embed_robust(img_bgr: np.ndarray):
    """
    Robust embedding:
      1) original
      2) horizontal flip TTA
      3) CLAHE-enhanced pass when the image is low-color/low-contrast
      4) small-image upscale for tiny ID faces
    Returns: bbox_for_display, final_embedding
    """
    app = get_face_app()

    # try original
    bbox0, score0, emb0 = embed_once(app, img_bgr)

    # flip TTA
    img_flip = cv2.flip(img_bgr, 1)
    bboxf, scoref, embf = embed_once(app, img_flip)

    vecs = []
    if emb0 is not None: vecs.append(emb0)
    if embf is not None: vecs.append(embf)

    # low colorfulness → try CLAHE (helps B/W IDs)
    if colorfulness(img_bgr) < 20.0:   # heuristic threshold
        enhanced = clahe_enhance(img_bgr)
        bboxe, scoree, embe = embed_once(app, enhanced)
        if embe is not None:
            vecs.append(embe)

    # tiny images → upscale and try again
    up, scale = upscale_if_small(img_bgr)
    if scale > 1.0:
        bboxu, scoreu, embu = embed_once(app, up)
        if embu is not None:
            vecs.append(embu)
        # choose best bbox among those we have for display (prefer original if exists)
        if bbox0 is not None:
            bbox_for_display = bbox0
        elif bboxu is not None:
            # map back to original
            x1, y1, x2, y2 = bboxu
            bbox_for_display = np.array([x1/scale, y1/scale, x2/scale, y2/scale])
        else:
            bbox_for_display = None
    else:
        bbox_for_display = bbox0

    final_emb = average_and_norm(vecs)
    return bbox_for_display, final_emb

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))  # embeddings are L2-normalized

# Full-width button without deprecation warnings
def full_width_button(label: str, **kwargs):
    try:
        return st.button(label, width="stretch", **{k: v for k, v in kwargs.items() if k != "use_container_width"})
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)

# ---------------------------
# UI – INPUTS
# ---------------------------
st.subheader("Input 1 — Upload card image")
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    id_choice = st.radio("Select source for ID card image:", ["Upload image", "Use camera", "From URL"], horizontal=True)
    id_bgr = None

    if id_choice == "Upload image":
        id_file = st.file_uploader("Upload card image", type=["png", "jpg", "jpeg"], accept_multiple_files=False, key="id_upload")
        if id_file is not None:
            id_bgr = _read_bytes_to_bgr(id_file.read())

    elif id_choice == "Use camera":
        id_cam = st.camera_input("Use camera to capture ID card")
        if id_cam is not None:
            id_bgr = _read_bytes_to_bgr(id_cam.getvalue())

    else:  # From URL
        url = st.text_input("Paste image URL for the ID card")
        if url:
            try:
                id_bgr = _fetch_url_image(url)
            except Exception as e:
                st.error(f"Failed to fetch image: {e}")

    if id_bgr is not None:
        st.image(to_pil(id_bgr), caption="ID card image", width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

st.subheader("Input 2 — Upload your image")
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    selfie_choice = st.radio("Select source for your selfie:", ["Upload image", "Use camera"], horizontal=True)
    if selfie_choice == "Use camera":
        st.markdown('<div class="face-overlay"></div>', unsafe_allow_html=True)

    selfie_bgr = None
    if selfie_choice == "Upload image":
        selfie_file = st.file_uploader("Upload your image", type=["png", "jpg", "jpeg"], accept_multiple_files=False, key="selfie_upload")
        if selfie_file is not None:
            selfie_bgr = _read_bytes_to_bgr(selfie_file.read())
    else:
        selfie_cam = st.camera_input("Use camera to take a selfie (center your face inside the circle)")
        if selfie_cam is not None:
            selfie_bgr = _read_bytes_to_bgr(selfie_cam.getvalue())

    if selfie_bgr is not None:
        st.image(to_pil(selfie_bgr), caption="Your selfie", width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

# Threshold control (cosine similarity)
threshold = st.slider(
    "Decision threshold (cosine similarity)",
    min_value=0.40, max_value=0.90, value=0.60, step=0.01,
    help="Higher = stricter match. Start at 0.60; increase if you see false positives, decrease if false negatives."
)

# ---------------------------
# SUBMIT
# ---------------------------
st.markdown('<div class="submit-wrap"></div>', unsafe_allow_html=True)
submit = full_width_button("Submit", type="primary")

if submit:
    if id_bgr is None or selfie_bgr is None:
        st.error("Please provide both the ID card image and your selfie first.")
    else:
        with st.spinner("Detecting faces and extracting robust embeddings..."):
            # ID card (robust embedding)
            id_bbox, id_vec = embed_robust(id_bgr)
            if id_vec is None:
                st.error("Could not get a reliable face embedding from the ID card image. Try a clearer photo.")
                st.stop()
            if id_bbox is not None:
                st.image(to_pil(draw_box(id_bgr, id_bbox)), caption="Detected face area on ID card", width="stretch")

            # Selfie (robust embedding)
            sf_bbox, sf_vec = embed_robust(selfie_bgr)
            if sf_vec is None:
                st.error("Could not get a reliable face embedding from the selfie. Please recapture with your face centered.")
                st.stop()
            if sf_bbox is not None:
                st.image(to_pil(draw_box(selfie_bgr, sf_bbox)), caption="Detected face area on selfie", width="stretch")

        # Compare embeddings
        with st.spinner("Comparing embeddings..."):
            sim = cosine_similarity(id_vec, sf_vec)
            is_match = (sim >= threshold)

        # Output
        st.subheader("Result")
        if is_match:
            st.markdown('<span class="badge ok">SAME PERSON</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge no">NOT THE SAME</span>', unsafe_allow_html=True)

        st.write(f"**Cosine similarity:** `{sim:.4f}`  |  **Threshold:** `{threshold:.2f}`")

        # Quick preview crops
        def crop_preview(bgr, box, size=112):
            if box is None:
                return Image.new("RGB", (size, size))
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(x1, 0), max(y1, 0)
            crop = bgr[y1:y2, x1:x2]
            if crop.size == 0:
                return Image.new("RGB", (size, size))
            return to_pil(cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC))

        col1, col2 = st.columns(2)
        with col1:
            st.image(crop_preview(id_bgr, id_bbox), caption="ID face crop (112×112)", width=256)
        with col2:
            st.image(crop_preview(selfie_bgr, sf_bbox), caption="Selfie face crop (112×112)", width=256)

        st.caption(
            "Notes: This method is robust to B/W printed IDs and normal eyeglasses. "
            "If you still see mismatches on your setup, collect a few sample pairs and tune the threshold."
        )
