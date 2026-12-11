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


def export_files(name, warped, mask, sides, diagnostic, cfg):
    """Run the exporter into a temp folder. Returns ({filename: bytes}, meta dict)."""
    with tempfile.TemporaryDirectory() as d:
        export.write_outputs(d, name, warped, mask, sides, cfg, diagnostic=diagnostic)
        files = {f.name: f.read_bytes() for f in sorted(Path(d).iterdir())}
    return files, json.loads(files[f"{name}_meta.json"])


def zip_bytes(entries):
    """entries: {path_in_zip: bytes}"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, data in entries.items():
            z.writestr(path, data)
    return buf.getvalue()


def small(img, width=1000):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA) if w > width else img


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

# ---------- per-photo processing ----------
def rectified(file):
    """Photo -> (original, mat corners, straightened view). Raises ValueError if no mat."""
    image = read_upload(file)
    corners = rectify.find_mat_corners(image, cfg.hsv_lower, cfg.hsv_upper, cfg.detect_height)
    warped, _ = rectify.warp_to_mat(image, corners, cfg.out_size)
    return image, corners, warped


def process(file, positive=None, negative=None):
    """Full pipeline for one upload; stores a compact result (files + preview) in session state."""
    name = Path(file.name).stem
    try:
        _, _, warped = rectified(file)
    except ValueError:
        r = {"status": "❌ Mat not found", "ok": False}
    else:
        try:
            seg = load_segmenter(model)
            mask = seg(warped, positive, negative)
            sides = edges.split_sides(edges.outline(mask, cfg.simplify_ratio))
            diag = viz.overlay(warped, mask, sides)
            files, meta = export_files(name, warped, mask, sides, diag, cfg)
            plausible = bool(positive) or getattr(seg, "last_plausible", True)
            r = {"status": "✅ OK" if plausible else "⚠️ Check", "ok": True, "files": files,
                 "meta": meta, "preview": small(diag), "manual": bool(positive)}
        except Exception as e:
            r = {"status": f"❌ Error: {e}", "ok": False}
    r["name"] = name
    st.session_state.results[file_key(file)] = r
    return r


def file_key(file):
    return (getattr(file, "file_id", file.name), settings_key)


# ---------- main ----------
st.title("Turn slab photos into Rhino curves")
st.caption("Work through the steps top to bottom. Hover over any ⓘ / ? icon for help.")
settings_key = (model, mat_w, mat_h, v_min, s_max)
st.session_state.setdefault("results", {})
st.session_state.setdefault("clicks", {})

st.subheader("① Upload photos")
uploads = st.file_uploader(
    "Photos of your slabs on the mat (JPG or PNG). You can select several at once.",
    type=["jpg", "jpeg", "png"], accept_multiple_files=True,
    help="Drag in one or many photos (hold Shift or Cmd/Ctrl to select several). Name each photo after "
         "its slab, because that name is used for the exported files. Read 'How to photograph your slab' "
         "in the left panel first: all 4 mat corners must be visible.")
if not uploads:
    st.info("👆 Start by uploading photos. No photos yet? Open **📷 How to photograph your slab** on the left.")
    st.stop()

# Duplicate names would overwrite each other in the zip
names = [Path(u.name).stem for u in uploads]
if len(set(names)) < len(names):
    st.warning("⚠️ Some photos have the same name. Rename them so every slab gets its own files.")

st.subheader("② Process all photos")
todo = [u for u in uploads if file_key(u) not in st.session_state.results]
if st.button(f"🔍 Process {len(todo)} new photo{'s' if len(todo) != 1 else ''}" if todo else "✔️ All photos processed",
             type="primary", disabled=not todo,
             help="Straightens every photo using the mat, then lets the AI find each slab's outline. "
                  "Roughly 10 s to 2 min per photo depending on your computer and model size. Photos "
                  "already done are skipped. Changing settings on the left means they're processed again."):
    bar = st.progress(0.0)
    for i, u in enumerate(todo):
        bar.progress(i / len(todo), text=f"Photo {i + 1} of {len(todo)}: {u.name}…")
        process(u)
    bar.empty()
    st.rerun()  # refresh button label, table and messages

done = {file_key(u): st.session_state.results.get(file_key(u)) for u in uploads}
rows = [{"Photo": Path(u.name).stem,
         "Status": (r or {}).get("status", "⏳ Not processed yet"),
         "Length (mm)": round(r["meta"]["size_mm"][0]) if r and r["ok"] else None,
         "Width (mm)": round(r["meta"]["size_mm"][1]) if r and r["ok"] else None,
         "Area (m²)": round(r["meta"]["area_mm2"] / 1e6, 2) if r and r["ok"] else None}
        for u, r in zip(uploads, done.values())]
st.dataframe(rows, use_container_width=True, hide_index=True)
n_ok = sum(1 for r in done.values() if r and r["ok"])
n_check = sum(1 for r in done.values() if r and r["status"].startswith(("⚠️", "❌")))
if todo:
    st.info("👆 Press the button to process your photos.")
elif n_check:
    st.warning(f"{n_check} photo(s) need attention. Pick them in step ③ below to check and fix them.")
else:
    st.success("✅ All photos processed. Have a quick look in step ③, then download in step ④.")

st.subheader("③ Review and fix one photo")
labels = {f"{rows[i]['Status'].split()[0]}  {rows[i]['Photo']}": u for i, u in enumerate(uploads)}
first_problem = next((i for i, row in enumerate(rows) if row["Status"].startswith(("⚠️", "❌"))), 0)
pick = st.selectbox("Photo to review", list(labels), index=first_problem,
                    help="Choose a photo to see how the mat and slab were detected. Photos marked ⚠️ or ❌ "
                         "need your attention; ✅ ones are probably fine but worth a glance.")
up = labels[pick]
res = st.session_state.results.get(file_key(up))
ck = file_key(up)
clicks = st.session_state.clicks.setdefault(ck, {"pos": [], "neg": [], "last": None})

with st.expander("Mat detection", expanded=bool(res) and res["status"].startswith("❌ Mat")):
    try:
        image, corners, warped = rectified(up)
        c1, c2 = st.columns(2)
        c1.image(rgb(small(viz.draw_corners(image, corners))), caption="Detected mat (green outline, red corners)",
                 use_container_width=True)
        c2.image(rgb(small(warped)), caption="Straightened top view", use_container_width=True)
        st.caption("The green outline should sit on the **mat's** edges. If not, adjust *Mat detection* on the left.")
    except ValueError:
        warped = None
        st.image(rgb(small(read_upload(up))), caption="Your photo", use_container_width=True)
        st.error("❌ Couldn't find the 4 corners of the mat.\n\n"
                 "**Try:** make sure all 4 corners are in the photo and not covered by the slab → "
                 "or open **Mat detection (advanced)** on the left and lower *Minimum brightness* a bit → "
                 "or retake the photo in more even light.")

if not res:
    st.info("This photo hasn't been processed yet. Press the button in step ②.")
elif res["ok"]:
    if res["status"].startswith("⚠️"):
        st.warning("⚠️ The AI wasn't sure it found the slab. Check the picture and fix it by clicking if needed.")
    st.image(rgb(res["preview"]), use_container_width=True,
             caption="Green = slab. Edges: blue = top, red = bottom, yellow = left, magenta = right")
    st.markdown("**Check:** does the green area cover the whole slab and nothing else?")
elif not res["status"].startswith("❌ Mat"):
    st.error(res["status"])

if res and warped is not None:
    with st.expander("🖱️ Wrong area selected? Fix it by clicking", expanded=not res["status"].startswith("✅")):
        st.markdown("1. Choose **Wood** and click a few times on the slab (ends, middle, light and dark parts).  \n"
                    "2. If the green still spills onto the mat, choose **Background** and click there.  \n"
                    "3. Press **Re-run with my clicks**.")
        kind = st.radio("What are you clicking on?", ["🟢 Wood", "🔴 Background"], horizontal=True,
                        help="Wood = 'this is part of the slab'. Background = 'this is NOT the slab' "
                             "(mat, floor, shadows). 2-4 wood clicks are usually enough.")
        from streamlit_image_coordinates import streamlit_image_coordinates
        base = res["preview"] if res["ok"] else small(warped)
        scale = warped.shape[1] / base.shape[1]
        preview = base.copy()
        for pts, col in ((clicks["pos"], (0, 200, 0)), (clicks["neg"], (0, 0, 230))):
            for x, y in pts:
                p = (int(x / scale), int(y / scale))
                cv2.circle(preview, p, 9, (255, 255, 255), -1)
                cv2.circle(preview, p, 6, col, -1)
        click = streamlit_image_coordinates(rgb(preview), width=base.shape[1], key=f"clicker_{pick}",
                                            cursor="crosshair")
        if click and click != clicks["last"]:
            clicks["last"] = click
            clicks["pos" if kind.endswith("Wood") else "neg"].append([click["x"] * scale, click["y"] * scale])
            st.rerun()
        st.caption(f"Clicks: {len(clicks['pos'])} wood, {len(clicks['neg'])} background")
        b1, b2 = st.columns(2)
        if b1.button("🔁 Re-run with my clicks", disabled=not clicks["pos"],
                     help="Runs the AI again on this photo using only your clicks. Needs at least one "
                          "Wood click."):
            with st.spinner("The AI is looking for the slab…"):
                process(up, clicks["pos"], clicks["neg"])
            st.rerun()
        if b2.button("🧹 Clear clicks", help="Remove all your clicks on this photo and start over."):
            clicks.update(pos=[], neg=[], last=None)
            st.rerun()
        st.caption("Still wrong? Try the larger AI model (left panel) or retake the photo. "
                   "See 📷 How to photograph your slab.")

if res and res["ok"]:
    st.download_button("⬇️ Download just this slab", zip_bytes(res["files"]), file_name=f"{res['name']}_slab.zip",
                       mime="application/zip",
                       help="Only this photo's files. To get every slab at once, use step ④.")

st.subheader("④ Download for Rhino / Grasshopper")
good = [r for r in done.values() if r and r["ok"]]
if not good:
    st.info("Nothing to download yet. Process your photos in step ②.")
    st.stop()
summary = "name,status,length_mm,width_mm,area_m2\n" + "".join(
    f"{r['name']},{r['status'].split()[1] if len(r['status'].split()) > 1 else ''},"
    f"{r['meta']['size_mm'][0]:.0f},{r['meta']['size_mm'][1]:.0f},{r['meta']['area_mm2'] / 1e6:.3f}\n" for r in good)
entries = {f"{r['name']}/{fname}": data for r in good for fname, data in r["files"].items()}
entries["summary.csv"] = summary.encode()
st.download_button(f"⬇️ Download all {len(good)} slab{'s' if len(good) != 1 else ''} (.zip)", zip_bytes(entries),
                   file_name="slabs.zip", mime="application/zip", type="primary",
                   help="One folder per slab (texture PNG, Grasshopper vectors.json, meta.json in mm, preview), "
                        "plus summary.csv with every slab's size. Photos marked ❌ are left out.")
if n_check:
    st.caption(f"Note: {n_check} photo(s) marked ⚠️/❌. ⚠️ ones are included; check them first. ❌ ones are left out.")
with st.expander("What's in the zip and how do I use it in Rhino?"):
    st.markdown("""
| File | What it is |
|---|---|
| `summary.csv` | One line per slab: name, length, width, area. Opens in Excel. |
| `name/name_isolated.png` | Photo of just the slab with a transparent background. Use it as a texture. |
| `name/name_vectors.json` | The four edges as point lists. Load this with `grasshopper/slab_importer.gh`. |
| `name/name_meta.json` | Size, area, and the same curves in **millimetres, Y pointing up** |
| `name/name_diagnostic.jpg` | The preview image, for your records |

**In Grasshopper:** unzip, open `grasshopper/slab_importer.gh` from this project, point its file path to
a slab's `_vectors.json`, then bake the curves. Map the `_isolated.png` onto a surface as a texture.
""")
