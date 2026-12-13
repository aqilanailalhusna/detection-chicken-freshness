import gc
import io
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path
import base64

# Kurangi konsumsi memori & lonjakan alokasi thread TensorFlow/ONNX di Windows
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.keras"
META_PATH = BASE_DIR / "models" / "meta.json"


def _load_meta() -> dict:
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


META = _load_meta()
BACKBONE = str(META.get("BACKBONE", "resnet50")).lower()
MODEL_LABEL = str(META.get("MODEL_LABEL", "ResNet50 (fine-tune 1e-5)"))
USE_REMBG = bool(META.get("use_rembg", True))
THR_FRESH = float(META.get("thr_fresh_default", 0.5))

IMG_SIZE = 224
LOW_CONF = 0.75
MIN_RES = 100
BLUR_MIN = 50.0
V_MIN, V_MAX = 40, 235
MEAT_MIN_RATIO = 0.08

GREEN, RED, AMBER = "#2E9E5B", "#D64545", "#F2A33A"
DARK_GREEN = "#0B6B3A"

st.set_page_config(page_title="ChickCheck", page_icon="🍗", layout="centered")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, .stMarkdown, .stButton button, label, p, li, summary span:not([data-testid="stIconMaterial"]) {{
  font-family: 'Inter', sans-serif; }}
[data-testid="stIconMaterial"], span[class*="material-symbols"] {{
  font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important; }}
h1, h2, h3, .cc-title {{ font-family: 'Poppins', sans-serif !important; }}
header[data-testid="stHeader"], footer, #MainMenu {{ visibility: hidden; height: 0; }}
.stApp {{
  background-color: #1b1f23;
  background-image: radial-gradient(#2c3238 1px, transparent 1px);
  background-size: 16px 16px;
}}
.block-container {{
  max-width: 430px; margin: 24px auto; padding: 1.4rem 1.2rem 1.6rem !important;
  background: #FBF9F4; border-radius: 22px; color: #2B2F33;
  box-shadow: 0 8px 30px rgba(0,0,0,.35);
}}
.cc-logo {{ display:flex; align-items:center; justify-content:center; gap:12px; margin-top:6px; }}
.cc-logo .mark {{ width:44px; height:44px; border-radius:12px; background:#E4F3EA;
  border:1.5px solid #9BD1B2; display:flex; align-items:center; justify-content:center; font-size:24px; }}
.cc-logo .name {{ font-family:'Poppins',sans-serif; font-weight:700; font-size:30px; color:#14201A; }}
.cc-tag {{ text-align:center; color:#5C6670; font-size:15px; margin:6px 0 16px; }}
.cc-card {{ background:#fff; border:1px solid #ECE7DC; border-radius:16px; padding:16px; margin-bottom:14px;
  box-shadow:0 1px 3px rgba(0,0,0,.05); }}
.cc-card h4 {{ font-family:'Poppins',sans-serif; font-size:17px; margin:0 0 10px; color:#14201A; }}
.cc-steps {{ display:flex; justify-content:space-between; text-align:center; gap:6px; }}
.cc-steps div {{ flex:1; font-size:12px; font-weight:600; color:#2B2F33; }}
.cc-steps .ic {{ width:38px; height:38px; margin:0 auto 6px; border-radius:50%; background:#EAF4EC;
  display:flex; align-items:center; justify-content:center; font-size:18px; }}
.cc-chip {{ display:inline-block; padding:4px 10px; margin:0 6px 6px 0; border-radius:999px; font-size:13px;
  font-weight:600; border:1px solid {GREEN}; color:{DARK_GREEN}; background:#EEF8F1; }}
.cc-chip.bad {{ border-color:{RED}; color:#9B2C2C; background:#FDEEEE; }}
.cc-banner {{ border-radius:16px; padding:16px 18px; margin-bottom:14px; border:2px solid; }}
.cc-banner .t {{ font-family:'Poppins',sans-serif; font-weight:700; font-size:20px; }}
.cc-banner .d {{ font-size:14px; margin-top:4px; color:#2B2F33; }}
.cc-fresh {{ background:#EAF7EF; border-color:{GREEN}; }} .cc-fresh .t {{ color:{DARK_GREEN}; }}
.cc-bad {{ background:#FDEEEE; border-color:{RED}; }} .cc-bad .t {{ color:#A32626; }}
.cc-warn {{ background:#FFF5E3; border-color:{AMBER}; color:#7A4B00; font-size:14px; font-weight:500; }}
.cc-meter-row {{ display:flex; justify-content:space-between; align-items:center; font-weight:600; }}
.cc-meter-row .v {{ font-family:'Poppins',sans-serif; font-size:22px; font-weight:700; }}
.cc-bar {{ height:12px; border-radius:99px; background:#E7E4DA; margin-top:8px; overflow:hidden; }}
.cc-bar span {{ display:block; height:100%; border-radius:99px; }}
.cc-legend {{ height:10px; border-radius:99px; margin-top:8px;
  background:linear-gradient(90deg,{GREEN},#E5C93C,{AMBER},{RED}); }}
.cc-legend-lbl {{ display:flex; justify-content:space-between; font-size:12px; color:#5C6670; margin-top:4px; }}
.cc-cap {{ text-align:center; font-size:12px; color:#5C6670; margin-top:2px; }}
.cc-disc {{ background:#F3F0E7; border-radius:12px; padding:12px 14px; font-size:13px; color:#4A525A; }}
.cc-pill {{ display:flex; border-radius:999px; background:#ECE9DF; padding:3px; font-size:12px; font-weight:600; }}
.cc-pill span {{ flex:1; text-align:center; padding:4px 8px; border-radius:999px; color:#4A525A; }}
.cc-pill span.on {{ background:{DARK_GREEN}; color:#fff; }}
.cc-pill span.on.badon {{ background:{RED}; }}
.cc-ttl {{ font-family:'Poppins',sans-serif; font-weight:700; font-size:21px; line-height:1.2; color:#14201A; }}

.stButton > button, .stDownloadButton > button {{
  width:100%; min-height:52px; border-radius:14px; font-weight:600; font-size:15px;
  border:1px solid #E3DED1; background:#fff; color:#14201A; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color:{DARK_GREEN}; color:{DARK_GREEN}; }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primary"] p {{
  background:{DARK_GREEN}; border-color:{DARK_GREEN}; color:#fff; }}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{
  background:#095830; color:#fff; border-color:#095830; }}
.stButton > button:disabled {{ background:#D9D6CC !important; color:#8A8F95 !important; border-color:#D9D6CC !important; }}
.block-container label, .block-container [data-testid="stCaptionContainer"],
.block-container [data-testid="stWidgetLabel"] p, .block-container [data-testid="stSliderThumbValue"],
.block-container [data-testid="stFileUploader"] small, .block-container [data-testid="stFileUploader"] span {{ color:#2B2F33 !important; }}
.block-container [data-testid="stFileUploader"] section {{ background:#fff; border-radius:14px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:#fff; border-radius:16px; border-color:#ECE7DC; }}
.cc-det {{ background:#fff; border:1px solid #ECE7DC; border-radius:14px; padding:14px 16px; margin:10px 0 14px; color:#2B2F33; }}
.cc-det summary {{ font-weight:600; cursor:pointer; color:#14201A; }}
.cc-det p, .cc-det ul {{ margin:10px 0 0; font-size:14px; }}
img {{ border-radius:12px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def _build_fallback_model(tf):
    """Bangun ulang arsitektur model yang identik dengan notebook agar tetap kompatibel lintas versi Keras."""
    layers, models = tf.keras.layers, tf.keras.models
    shape = (IMG_SIZE, IMG_SIZE, 3)

    if BACKBONE in ("resnet", "resnet50"):
        base = tf.keras.applications.ResNet50(weights=None, include_top=False, input_shape=shape)
        model_name = "chickcheck_resnet"
    elif BACKBONE in ("mobilenet", "mobilenetv2"):
        base = tf.keras.applications.MobileNetV2(weights=None, include_top=False, input_shape=shape)
        model_name = "chickcheck_mobilenet"
    else:
        inp_b = layers.Input(shape)
        x = inp_b
        for filters in [32, 64, 128, 256]:
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.MaxPooling2D()(x)
        base = models.Model(inp_b, x, name="cnn_base")
        model_name = "chickcheck_cnn"

    dropout_rate = float(META.get("hyperparams", {}).get("dropout", 0.3))
    inputs = layers.Input(shape, name="input_image")
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="out")(x)
    return models.Model(inputs, outputs, name=model_name)


def _strip_incompatible_keys(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_incompatible_keys(v)
            for k, v in obj.items()
            if k not in ("input_axes", "output_axes", "quantization_config")
        }
    if isinstance(obj, list):
        return [_strip_incompatible_keys(item) for item in obj]
    return obj


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        return None
    import tensorflow as tf

    # Batasi jumlah thread CPU agar alokasi virtual memory di Windows tetap rendah
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except Exception:
        pass

    # 1. Jalur paling hemat memori & aman lintas versi Keras: ekstrak bobot langsung dari .keras
    try:
        with zipfile.ZipFile(MODEL_PATH, "r") as zf:
            weights_bytes = zf.read("model.weights.h5")
        with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
            tmp.write(weights_bytes)
            tmp_path = Path(tmp.name)
        del weights_bytes
        try:
            model = _build_fallback_model(tf)
            model.load_weights(tmp_path)
            gc.collect()
            return model
        finally:
            tmp_path.unlink(missing_ok=True)
    except Exception as first_exc:
        tf.keras.backend.clear_session()
        gc.collect()

        # 2. Fallback: patch config.json & muat langsung lewat load_model
        try:
            with zipfile.ZipFile(MODEL_PATH, "r") as zin:
                cfg = json.loads(zin.read("config.json").decode("utf-8"))
                patched_cfg = json.dumps(_strip_incompatible_keys(cfg)).encode("utf-8")
                with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
                    tmp_keras = Path(tmp.name)
                try:
                    with zipfile.ZipFile(tmp_keras, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                        for item in zin.infolist():
                            if item.filename == "config.json":
                                zout.writestr(item, patched_cfg)
                            else:
                                zout.writestr(item, zin.read(item.filename))
                    model = tf.keras.models.load_model(tmp_keras, compile=False)
                    gc.collect()
                    return model
                finally:
                    tmp_keras.unlink(missing_ok=True)
        except Exception as final_exc:
            st.session_state["model_error"] = f"{first_exc}\n\nFallback error: {final_exc}"
            return None


@st.cache_resource(show_spinner=False)
def load_rembg_session():
    import onnxruntime as ort
    from rembg import new_session

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    sess_opts.enable_mem_pattern = False
    try:
        return new_session("u2net", sess_opts=sess_opts, providers=["CPUExecutionProvider"])
    except TypeError:
        return new_session("u2net")


def prepare_image(img: Image.Image) -> Image.Image:
    """Siapkan gambar 224x224 identik dengan pipeline training (termasuk rembg jika use_rembg=True)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if not USE_REMBG:
        return img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    from rembg import remove
    session = load_rembg_session()
    img_small = img.copy()
    img_small.thumbnail((1024, 1024))
    arr = np.asarray(remove(img_small, session=session).convert("RGBA"))
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 20)
    if len(xs):
        x1, x2 = max(0, xs.min() - 10), min(arr.shape[1], xs.max() + 11)
        y1, y2 = max(0, ys.min() - 10), min(arr.shape[0], ys.max() + 11)
        arr = arr[y1:y2, x1:x2]
    a = arr[:, :, 3:].astype(np.float32) / 255.0
    comp = (arr[:, :, :3] * a + 128.0 * (1.0 - a)).astype(np.uint8)
    out = ImageOps.pad(Image.fromarray(comp), (IMG_SIZE, IMG_SIZE), color=(128, 128, 128))
    del arr, alpha, a, comp
    gc.collect()
    return out


def preprocess_tensor(proc_img: Image.Image) -> np.ndarray:
    arr = np.asarray(proc_img.convert("RGB"), dtype=np.float32)
    if BACKBONE in ("resnet", "resnet50"):
        from tensorflow.keras.applications.resnet50 import preprocess_input
        return preprocess_input(arr[None, ...])
    if BACKBONE in ("mobilenet", "mobilenetv2"):
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        return preprocess_input(arr[None, ...])
    return (arr / 255.0)[None, ...]


def _find_backbone(model):
    for layer in model.layers:
        if hasattr(layer, "layers") and len(getattr(layer, "layers", [])) > 10:
            return layer
    return None


def _last_conv_name(m) -> str:
    import tensorflow as tf
    for layer in reversed(m.layers):
        if len(layer.output.shape) == 4 and not isinstance(layer, tf.keras.layers.InputLayer):
            return layer.name
    raise ValueError("Layer konvolusi terakhir tidak ditemukan")


def predict_and_gradcam(model, img: Image.Image):
    import tensorflow as tf
    proc_img = prepare_image(img)
    x = tf.convert_to_tensor(preprocess_tensor(proc_img))
    backbone = _find_backbone(model)

    if backbone is not None:
        idx = model.layers.index(backbone)
        head = model.layers[idx + 1:]
        dense = head[-1]
        with tf.GradientTape() as tape:
            conv_out = backbone(x, training=False)
            tape.watch(conv_out)
            h = conv_out
            for layer in head[:-1]:
                h = layer(h, training=False)
            z = tf.matmul(h, dense.kernel) + dense.bias
            score = z[:, 0]
            p_fresh_t = tf.sigmoid(score)
            target = tf.where(score >= 0.0, score, -score)
    else:
        conv_name = _last_conv_name(model)
        grad_model = tf.keras.Model(model.inputs, [model.get_layer(conv_name).output, model.output])
        with tf.GradientTape() as tape:
            conv_out, y = grad_model(x, training=False)
            p_fresh_t = y[:, 0]
            target = tf.where(p_fresh_t >= 0.5, p_fresh_t, 1.0 - p_fresh_t)

    p_fresh = float(p_fresh_t.numpy().ravel()[0])
    grads = tape.gradient(target, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(conv_out * weights, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    gc.collect()
    return p_fresh, cam, proc_img


def demo_prediction(img: Image.Image, p_fresh: float):
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    cam = np.exp(-(((xx - 112) / 55.0) ** 2 + ((yy - 118) / 50.0) ** 2))
    cam += 0.25 * np.exp(-(((xx - 70) / 30.0) ** 2 + ((yy - 80) / 28.0) ** 2))
    proc_img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return p_fresh, cam / cam.max(), proc_img


def overlay(base_img: Image.Image, cam: np.ndarray, alpha: float) -> Image.Image:
    base = np.asarray(base_img.convert("RGB").resize((IMG_SIZE * 2, IMG_SIZE * 2)))
    cam_big = cv2.resize(cam, (base.shape[1], base.shape[0]))
    color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_big), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return Image.fromarray(cv2.addWeighted(base, 1 - alpha, color, alpha, 0))


def validate_image(img: Image.Image):
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ok_res = min(h, w) >= MIN_RES
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    ok_sharp = sharp >= BLUR_MIN
    v_mean = float(hsv[..., 2].mean())
    ok_light = V_MIN <= v_mean <= V_MAX
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    meat = (((hue <= 25) | (hue >= 165)) & (sat >= 30) & (val >= 50)).mean()
    ok_meat = meat >= MEAT_MIN_RATIO
    checks = [
        (ok_res, "Resolusi cukup" if ok_res else "Resolusi terlalu kecil"),
        (ok_sharp, "Gambar tajam" if ok_sharp else "Gambar buram"),
        (ok_light, "Pencahayaan baik" if ok_light else ("Terlalu gelap" if v_mean < V_MIN else "Terlalu terang")),
        (ok_meat, "Terdeteksi daging" if ok_meat else "Bukan daging ayam?"),
    ]
    msg = None
    if not ok_res:
        msg = "Foto terlalu kecil. Ambil foto lebih dekat atau gunakan kamera dengan resolusi lebih tinggi."
    elif not ok_sharp:
        msg = "Foto terlalu buram. Coba foto ulang dengan kamera yang lebih stabil."
    elif not ok_light:
        msg = "Pencahayaan kurang pas. Foto ulang di tempat yang terang dan merata."
    elif not ok_meat:
        msg = "Gambar ini sepertinya bukan daging ayam. Pastikan potongan ayam memenuhi sebagian besar bingkai."
    return checks, msg


def go(screen: str):
    st.session_state.screen = screen


def reset_photo():
    for k in ("image", "result", "camera_open"):
        st.session_state.pop(k, None)
    go("home")


def header(title: str, back_to: str = "home", right=None):
    c1, c2, c3 = st.columns([1.1, 4, 3])
    with c1:
        st.button("←", key=f"back_{title}", on_click=go, args=(back_to,))
    with c2:
        st.markdown(f"<div class='cc-ttl'>{title}</div>", unsafe_allow_html=True)
    with c3:
        if right:
            right()

def get_icon_html(file_path: str, alt: str = "", size: int = 24) -> str:
    path = Path(file_path)
    if not path.exists():
        return ""

    b64_data = base64.b64encode(path.read_bytes()).decode("utf-8")
    mime = f"image/{path.suffix.lstrip('.').lower()}"
    if mime == "image/jpg":
        mime = "image/jpeg"
        
    return (
        f'<img src="data:{mime};base64,{b64_data}" alt="{alt}" '
        f'style="width:{size}px; height:{size}px; object-fit:contain; display:block;" />'
    )

st.session_state.setdefault("screen", "home")
st.session_state.setdefault("demo_state", "Segar")
st.session_state.setdefault("force_fail", False)
model = load_model()
DEMO = model is None


def screen_home():
    logo_icon = get_icon_html("assets/1.png", alt="Logo", size=32)
    step1_icon = get_icon_html("assets/2.png", alt="Foto", size=22)
    step2_icon = get_icon_html("assets/3.png", alt="Analisis", size=22)
    step3_icon = get_icon_html("assets/4.png", alt="Hasil", size=22)
    st.markdown(
        f"<div class='cc-logo'><div class='mark'>{logo_icon}</div><div class='name'>ChickCheck</div></div>"
        "<div class='cc-tag'>Cek kesegaran ayam mentah lewat foto</div>"
        "<div class='cc-card'><h4>Cara cepat memeriksa</h4><div class='cc-steps'>"
        f"<div><div class='ic'>{step1_icon}</div>1. Foto potongan ayam</div>"
        f"<div><div class='ic'>{step2_icon}</div>2. Analisis otomatis</div>"
        f"<div><div class='ic'>{step3_icon}</div>3. Lihat hasil dan penjelasannya</div></div></div>",
        unsafe_allow_html=True,
    )
    if DEMO and st.session_state.get("model_error"):
        st.warning(f"Model gagal dimuat (mode demo aktif): {st.session_state['model_error']}")

    if st.button("Ambil Foto", type="primary"):
        st.session_state.camera_open = True

    if st.session_state.get("camera_open"):
        shot = st.camera_input("Arahkan kamera ke potongan ayam", label_visibility="collapsed")
        if shot is not None:
            st.session_state.image = ImageOps.exif_transpose(Image.open(shot)).convert("RGB")
            st.session_state.camera_open = False
            go("preview")
            st.rerun()

    up = st.file_uploader("Unggah dari Galeri (JPG, JPEG, atau PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        st.session_state.image = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
        go("preview")
        st.rerun()

    st.markdown(
        "<details class='cc-det'><summary>Tips foto agar hasil akurat</summary><ul>"
        "<li>Pencahayaan terang dan merata</li><li>Ayam memenuhi sebagian besar bingkai</li>"
        "<li>Fokus tajam, jarak sekitar 20-30 cm</li><li>Gunakan alas polos</li></ul></details>",
        unsafe_allow_html=True)
    st.divider()
    f1, f2 = st.columns(2)
    f1.button("Tentang & Batasan Sistem", on_click=go, args=("about",), key="f_about")


def screen_preview():
    img = st.session_state.get("image")
    if img is None:
        return go("home") or st.rerun()

    def demo_toggle():
        if DEMO:
            label = "Simulasi Gagal ✓" if st.session_state.force_fail else "Simulasi Gagal"
            st.button(label, key="sim_fail", on_click=lambda: st.session_state.update(
                force_fail=not st.session_state.force_fail))

    header("Pratinjau & Validasi", right=demo_toggle)
    st.image(img, use_container_width=True)
    checks, msg = validate_image(img)
    if DEMO and st.session_state.force_fail:
        checks[1] = (False, "Gambar buram")
        msg = "Foto terlalu buram. Coba foto ulang dengan kamera yang lebih stabil."

    st.markdown("**Pemeriksaan kualitas foto**")
    chips = "".join(
        f"<span class='cc-chip {'' if ok else 'bad'}'>{'✔' if ok else '✖'} {label}</span>" for ok, label in checks
    )
    st.markdown(chips, unsafe_allow_html=True)
    if msg:
        st.markdown(f"<div class='cc-banner cc-warn'>⚠ {msg}</div>", unsafe_allow_html=True)

    if st.button("Analisis", type="primary", disabled=msg is not None):
        spinner_txt = "Menghapus latar & menganalisis foto..." if (not DEMO and USE_REMBG) else "Menganalisis foto..."
        with st.spinner(spinner_txt):
            t0 = time.perf_counter()
            if DEMO:
                p_map = {"Segar": 0.92, "68%": 0.68, "Busuk": 0.07}
                p, cam, proc_img = demo_prediction(img, p_map[st.session_state.demo_state])
                time.sleep(0.6)
            else:
                p, cam, proc_img = predict_and_gradcam(model, img)
            ms = (time.perf_counter() - t0) * 1000
        st.session_state.result = {"p_fresh": p, "cam": cam, "proc_img": proc_img, "ms": ms}
        go("result")
        st.rerun()
    st.button("↻  Ganti Foto", on_click=reset_photo)


def screen_result():
    res, img = st.session_state.get("result"), st.session_state.get("image")
    if res is None or img is None:
        return go("home") or st.rerun()
    p_fresh = res["p_fresh"]
    fresh = p_fresh >= THR_FRESH
    conf = max(p_fresh, 1 - p_fresh)
    base_vis = res.get("proc_img", img) if (not DEMO and USE_REMBG) else img

    header("Hasil Analisis", back_to="preview")
    if DEMO:
        st.caption("Mode demo: pilih hasil simulasi, lalu tekan ‘Analisis’ lagi di layar sebelumnya.")
        st.session_state.demo_state = st.radio(
            "Simulasi", ["Segar", "68%", "Busuk"], horizontal=True, label_visibility="collapsed",
            index=["Segar", "68%", "Busuk"].index(st.session_state.demo_state))

    if fresh:
        st.markdown(
            "<div class='cc-banner cc-fresh'><div class='t'>✔ AYAM SEGAR</div>"
            "<div class='d'>Warna dan permukaan daging tampak normal untuk diolah.</div></div>",
            unsafe_allow_html=True)
    else:
        st.markdown(
            "<div class='cc-banner cc-bad'><div class='t'>✖ TIDAK LAYAK KONSUMSI</div>"
            "<div class='d'>Warna atau permukaan daging menunjukkan tanda kerusakan. Jangan dikonsumsi.</div></div>",
            unsafe_allow_html=True)
    color = GREEN if fresh else RED
    st.markdown(
        f"<div class='cc-card'><div class='cc-meter-row'><span>Tingkat keyakinan</span>"
        f"<span class='v' style='color:{color}'>{conf:.0%}</span></div>"
        f"<div class='cc-bar'><span style='width:{conf*100:.0f}%;background:{color}'></span></div></div>",
        unsafe_allow_html=True)

    if conf < LOW_CONF:
        st.markdown(
            "<div class='cc-banner cc-warn'>⚠ Keyakinan rendah. Periksa juga bau, lendir pada permukaan, "
            "dan lama penyimpanan sebelum dikonsumsi.</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("<h4 style='font-family:Poppins;margin:0'>Area yang diperiksa sistem</h4>", unsafe_allow_html=True)
        alpha_pct = st.slider("Transparansi heatmap", 0, 100, 72, format="%d%%")
        heat = overlay(base_vis, res["cam"], alpha_pct / 100)
        c1, c2 = st.columns(2)
        c1.image(base_vis, use_container_width=True)
        c1.markdown(
            f"<div class='cc-cap'>{'Input model (tanpa latar)' if (not DEMO and USE_REMBG) else 'Foto asli'}</div>",
            unsafe_allow_html=True,
        )
        c2.image(heat, use_container_width=True)
        c2.markdown("<div class='cc-cap'>Heatmap Grad-CAM</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='cc-legend'></div><div class='cc-legend-lbl'><span>Pengaruh rendah</span>"
            "<span>Merah = area paling memengaruhi keputusan</span></div>", unsafe_allow_html=True)

    expl = ("Model memperhatikan warna dan kerataan permukaan daging pada area yang diberi warna merah di heatmap."
            if fresh else
            "Model memperhatikan area dengan perubahan warna atau permukaan yang tidak normal, "
            "ditandai warna merah di heatmap.")
    st.markdown(f"<div class='cc-card'><h4>Penjelasan singkat</h4>{expl}</div>", unsafe_allow_html=True)

    model_name = MODEL_LABEL if not DEMO else "Simulasi (belum ada model)"
    pre_mode = "rembg (U2-Net) + letterbox 224×224" if USE_REMBG else "resize 224×224"
    st.markdown(
        f"<details class='cc-det'><summary>Lihat detail</summary>"
        f"<p>Probabilitas segar: <b>{p_fresh:.1%}</b><br>Probabilitas busuk: <b>{1 - p_fresh:.1%}</b><br>"
        f"Model: {model_name}<br>Preprocessing: {pre_mode}<br>Waktu inferensi: {res['ms']:.0f} ms</p></details>",
        unsafe_allow_html=True)

    a, b = st.columns(2)
    a.button("Periksa Foto Lain", on_click=reset_photo)
    buf = io.BytesIO()
    heat.save(buf, format="PNG")
    b.download_button("Simpan Hasil", buf.getvalue(), file_name="hasil_chickcheck.png",
                      mime="image/png", type="primary")

    st.markdown("<div class='cc-disc'>ⓘ Hasil ini hanya alat bantu, bukan pengganti uji keamanan pangan resmi.</div>",
                unsafe_allow_html=True)


def screen_about():
    header("Tentang & Batasan")
    st.markdown(
        "<div class='cc-card'><h4>Cara kerja</h4>Foto diperiksa kualitasnya, lalu model deep learning "
        "(transfer learning) menilai warna dan tekstur permukaan daging. Heatmap Grad-CAM menunjukkan "
        "area yang paling memengaruhi keputusan.</div>"
        "<div class='cc-card'><h4>Cakupan</h4>Ayam mentah dalam bentuk potongan (dada, paha, sayap). "
        "Tidak untuk ayam masak, ayam utuh, produk olahan, atau ayam beku.</div>"
        "<div class='cc-card'><h4>Batasan</h4>Hanya menilai tampilan visual. Tidak mendeteksi bau atau bakteri. "
        "Hasil dapat kurang akurat pada foto gelap, buram, atau latar yang sangat berbeda dari data latih.</div>"
        "<div class='cc-card'><h4>Privasi</h4>Foto hanya diproses di sesi ini dan tidak disimpan di server.</div>"
        "<div class='cc-disc'>ⓘ Hasil ini hanya alat bantu, bukan pengganti uji keamanan pangan resmi.</div>",
        unsafe_allow_html=True)


{"home": screen_home, "preview": screen_preview, "result": screen_result, "about": screen_about}[
    st.session_state.screen]()