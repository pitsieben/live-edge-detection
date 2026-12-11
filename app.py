"""Slab Scanner: browser interface. Start with:  streamlit run app.py   (or the start_* launchers)."""
import io
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from slabscan import edges, export, rectify, viz
from slabscan.config import Config
from slabscan.models import MODELS, ensure_checkpoint, find_local, preferred_model

st.set_page_config(page_title="Slab Scanner", page_icon="🪵", layout="wide")


# ---------- helpers ----------
def read_upload(file):
    """Upload -> BGR array, honouring the phone's rotation flag (EXIF)."""
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


@st.cache_resource(show_spinner=False)
def load_segmenter(model):
    import os
    if os.environ.get("SLABSCAN_FAKE_SAM"):  # tests only: threshold instead of the AI model
        from slabscan.segment import clean_mask
        return lambda img, *a: clean_mask(cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255,
                                                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1])
    from slabscan.segment import SlabSegmenter
    path = find_local(model)
    if not path:
        bar = st.progress(0.0, text=f"Downloading AI model ({MODELS[model][1]}). Only happens once…")
        path = ensure_checkpoint(model, progress=lambda f: bar.progress(f, text=f"Downloading AI model… {f:.0%}"))
        bar.empty()
    return SlabSegmenter(model, str(path))


def make_zip(name, result, cfg):
    with tempfile.TemporaryDirectory() as d:
        export.write_outputs(d, name, result["warped"], result["mask"], result["sides"], cfg,
                             diagnostic=result["diagnostic"])
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for f in sorted(Path(d).iterdir()):
                z.write(f, f.name)
            meta = json.loads((Path(d) / f"{name}_meta.json").read_text())
    return buf.getvalue(), meta


# ---------- sidebar: guide + settings ----------
with st.sidebar:
    st.title("🪵 Slab Scanner")
    with st.expander("📷 How to photograph your slab", expanded=False):
        st.markdown(Path("docs/PHOTO_GUIDE.md").read_text().split("\n", 2)[2])

    st.header("Settings")
    model = st.selectbox(
        "AI model", list(MODELS), index=list(MODELS).index(preferred_model()),
        format_func=lambda m: f"{'✅' if find_local(m) else '⬇️'} {m}: {MODELS[m][1]}",
        help="The AI (Segment Anything) that separates the wood from the mat. ✅ = already on this "
             "computer, ⬇️ = will download the first time you use it. Start with the small one; switch "
             "to large only if the outline looks wrong. Already have a .pth file? Put it in the "
             "project's 'models' folder (or the project folder itself).")
    with st.expander("Mat size"):
        mat_w = st.number_input("Mat width (mm)", value=3750.0, step=10.0,
                                help="Real length of the long side of the calibration mat. Only change "
                                     "this if you use a different mat.")
        mat_h = st.number_input("Mat height (mm)", value=1220.0, step=10.0,
                                help="Real length of the short side of the calibration mat.")
    with st.expander("Mat detection (advanced)"):
        st.caption("Only touch these if step 2 can't find the mat.")
        v_min = st.slider("Minimum brightness of the mat", 0, 255, 85,
                          help="Pixels darker than this are NOT counted as mat. Lower it if your photo is "
                               "dark or the mat is in shadow; raise it if the floor gets mistaken for the mat.")
        s_max = st.slider("Maximum colour saturation of the mat", 0, 255, 235,
                          help="Pixels more colourful than this are NOT counted as mat. Lower it if a "
                               "colourful floor is being mistaken for the mat.")

cfg = Config(mat_width_mm=mat_w, mat_height_mm=mat_h,
             hsv_lower=[0, 0, v_min], hsv_upper=[200, s_max, 235], sam_model=model)

# ---------- main: 4 steps ----------
st.title("Turn a slab photo into Rhino curves")
st.caption("Work through the steps top to bottom. Hover over any ⓘ / ? icon for help.")

st.subheader("① Upload a photo")
up = st.file_uploader("Photo of your slab on the mat (JPG or PNG)", type=["jpg", "jpeg", "png"],
                      help="One photo at a time. Read 'How to photograph your slab' in the left panel "
                           "first: all 4 mat corners must be visible.")
if not up:
    st.info("👆 Start by uploading a photo. No photo yet? Open **📷 How to photograph your slab** on the left.")
    st.stop()

name = Path(up.name).stem
image = read_upload(up)

st.subheader("② Check the mat was found")
try:
    corners = rectify.find_mat_corners(image, cfg.hsv_lower, cfg.hsv_upper, cfg.detect_height)
except ValueError:
    st.image(rgb(image), caption="Your photo", use_container_width=True)
    st.error("❌ Couldn't find the 4 corners of the mat.\n\n"
             "**Try:** make sure all 4 corners are in the photo and not covered by the slab → "
             "or open **Mat detection (advanced)** on the left and lower *Minimum brightness* a bit → "
             "or retake the photo in more even light.")
    st.stop()

warped, _ = rectify.warp_to_mat(image, corners, cfg.out_size)
c1, c2 = st.columns(2)
c1.image(rgb(viz.draw_corners(image, corners)), caption="Detected mat (green outline, red corners)",
         use_container_width=True)
c2.image(rgb(warped), caption="Straightened top view", use_container_width=True)
st.success("✅ Mat found. Check that the green outline sits on the **mat's** edges, not on the slab or floor. "
           "If it's wrong, adjust *Mat detection* on the left.")

st.subheader("③ Find the slab")
key = (up.file_id if hasattr(up, "file_id") else up.name, model, mat_w, mat_h, v_min, s_max)
if st.session_state.get("points_key") != key:  # new photo/settings: forget old clicks
    st.session_state.update(points_key=key, pos=[], neg=[], last_click=None)


def segment(positive=None, negative=None):
    with st.spinner("The AI is looking for the slab…"):
        try:
            seg = load_segmenter(model)
            mask = seg(warped, positive, negative)
            sides = edges.split_sides(edges.outline(mask, cfg.simplify_ratio))
            st.session_state.result = {
                "key": key, "warped": warped, "mask": mask, "sides": sides,
                "diagnostic": viz.overlay(warped, mask, sides),
                "plausible": getattr(seg, "last_plausible", True), "manual": bool(positive)}
        except Exception as e:
            st.error(f"❌ Something went wrong while finding the slab: {e}")
            st.stop()


if st.button("🔍 Find slab edges", type="primary",
             help="Runs the AI to cut the slab out of the straightened image and splits its outline "
                  "into top, bottom, left and right edges. Takes 10 s to a few minutes depending on "
                  "your computer and model size."):
    st.session_state.update(pos=[], neg=[], last_click=None)
    segment()

res = st.session_state.get("result")
if not res or res["key"] != key:
    st.info("👆 Press **Find slab edges** to continue.")
    st.stop()

if not res["plausible"]:
    st.warning("⚠️ The AI wasn't sure it found the slab. Check the picture below and fix it by clicking if needed.")
st.image(rgb(res["diagnostic"]), use_container_width=True,
         caption="Green = slab. Edges: blue = top, red = bottom, yellow = left, magenta = right")
st.markdown("**Check:** does the green area cover the whole slab and nothing else?")

with st.expander("🖱️ Wrong area selected? Fix it by clicking", expanded=not res["plausible"]):
    st.markdown("1. Choose **Wood** and click a few times on the slab (ends, middle, light and dark parts).  \n"
                "2. If the green still spills onto the mat, choose **Background** and click there.  \n"
                "3. Press **Re-run with my clicks**.")
    kind = st.radio("What are you clicking on?", ["🟢 Wood", "🔴 Background"], horizontal=True,
                    help="Wood = 'this is part of the slab'. Background = 'this is NOT the slab' "
                         "(mat, floor, shadows). 2-4 wood clicks are usually enough.")
    from streamlit_image_coordinates import streamlit_image_coordinates
    DISPLAY_W = 1000
    scale = warped.shape[1] / DISPLAY_W
    preview = res["diagnostic"].copy()
    r = max(6, warped.shape[1] // 250)
    for pts, col in ((st.session_state.pos, (0, 200, 0)), (st.session_state.neg, (0, 0, 230))):
        for x, y in pts:
            cv2.circle(preview, (int(x), int(y)), r * 2, (255, 255, 255), -1)
            cv2.circle(preview, (int(x), int(y)), int(r * 1.5), col, -1)
    click = streamlit_image_coordinates(rgb(preview), width=DISPLAY_W, key="clicker", cursor="crosshair")
    if click and click != st.session_state.last_click:
        st.session_state.last_click = click
        pt = [click["x"] * scale, click["y"] * scale]
        st.session_state["pos" if kind.endswith("Wood") else "neg"].append(pt)
        st.rerun()
    st.caption(f"Clicks: {len(st.session_state.pos)} wood, {len(st.session_state.neg)} background")
    b1, b2 = st.columns(2)
    if b1.button("🔁 Re-run with my clicks", disabled=not st.session_state.pos,
                 help="Runs the AI again using only your clicks. Needs at least one Wood click. "
                      "Much faster than the first run because the photo is already analysed."):
        segment(st.session_state.pos, st.session_state.neg)
        st.rerun()
    if b2.button("🧹 Clear clicks", help="Remove all your clicks and start over."):
        st.session_state.update(pos=[], neg=[], last_click=None)
        st.rerun()
    st.caption("Still wrong? Try the larger AI model (left panel) or retake the photo. "
               "See 📷 How to photograph your slab.")

st.subheader("④ Download for Rhino / Grasshopper")
data, meta = make_zip(name, res, cfg)
m1, m2, m3 = st.columns(3)
m1.metric("Length", f"{meta['size_mm'][0]:.0f} mm", help="Bounding-box length of the slab.")
m2.metric("Width", f"{meta['size_mm'][1]:.0f} mm", help="Bounding-box width of the slab.")
m3.metric("Area", f"{meta['area_mm2'] / 1e6:.2f} m²", help="Actual wood surface (inside the outline).")
st.download_button("⬇️ Download files (.zip)", data, file_name=f"{name}_slab.zip", mime="application/zip",
                   type="primary",
                   help="Contains the cut-out texture (PNG), the edge curves for Grasshopper (vectors.json), "
                        "sizes in mm (meta.json) and the preview image.")
with st.expander("What's in the zip and how do I use it in Rhino?"):
    st.markdown(f"""
| File | What it is |
|---|---|
| `{name}_isolated.png` | Photo of just the slab with a transparent background. Use it as a texture. |
| `{name}_vectors.json` | The four edges as point lists. Load this with `grasshopper/slab_importer.gh`. |
| `{name}_meta.json` | Size, area, and the same curves in **millimetres, Y pointing up** |
| `{name}_diagnostic.jpg` | The preview above, for your records |

**In Grasshopper:** unzip, open `grasshopper/slab_importer.gh` from this project, point its file path to
`{name}_vectors.json`, then bake the curves. Map `{name}_isolated.png` onto a surface as a texture.
""")
st.success("🎉 Done. Upload the next photo at the top to scan another slab.")
