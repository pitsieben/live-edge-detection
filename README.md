# 🪵 Slab Scanner: live-edge slabs to Rhino curves

Take a photo of a wooden slab lying on a calibration mat. Slab Scanner straightens the photo, uses AI to cut the slab out, and gives you its **outline as curves in millimetres**, plus a **texture image**, ready for Rhino / Grasshopper.

![steps](docs/steps.png)

---

## For students: quick start (no coding needed)

### 1. Install Python (once)
> **Already have Anaconda or Miniconda?** Skip this step. The start file finds it and creates its own `slabscan` environment, so nothing else on your computer is touched.

- Download **Python 3.11** from <https://www.python.org/downloads/>.
- **Windows:** on the first install screen, tick **"Add python.exe to PATH"**.
- **Mac:** run the installer normally.

### 2. Download this project (once)
On the GitHub page, click the green **Code** button, then **Download ZIP**. Unzip it somewhere easy, like your Desktop.

### 3. Start the app
- **Windows:** double-click **`start_windows.bat`**
- **Mac:** double-click **`start_mac.command`**. If macOS blocks it, right-click it, choose **Open**, then **Open** again.

The **first start takes 10–15 minutes**. It creates a separate environment just for this app (conda env `slabscan`, or a `.venv` folder if you don't use conda). Your other Python projects are not affected. It needs internet for this. Later starts take seconds.

Your web browser opens at the Slab Scanner page. **Keep the black terminal window open** while you work, and close it when you're done.

> If the browser doesn't open by itself, go to <http://localhost:8501>.

### 4. Use the app
Follow the numbered steps on screen. **Hover over any ⓘ or ? icon for help.**

1. **Upload a photo** of your slab on the mat.
2. **Check the mat was found.** A green outline should sit on the mat's edges.
3. **Find the slab.** Press the button and the AI outlines the wood. The first time, it downloads the AI model (≈375 MB).
4. **Download** the zip with your curves and texture.

---

## 📷 How to photograph your slab
**→ Read [docs/PHOTO_GUIDE.md](docs/PHOTO_GUIDE.md)** (it's also in the app's left panel). The short version:
- All **4 corners of the mat visible**, with the slab inside the mat.
- Shoot from **high up, looking straight down**, with the whole mat in the frame.
- Use **even light**: no harsh sun, no flash glare.
- Name the photo after the slab (`oak_07.jpg`).

---

## What you get (in the zip)
| File | Use |
|---|---|
| `name_isolated.png` | Slab photo with a transparent background. Use it as a texture. |
| `name_vectors.json` | Top / bottom / left / right edge points. Load it with `grasshopper/slab_importer.gh`. |
| `name_meta.json` | Size, area and the curves **in mm, Y up** |
| `name_diagnostic.jpg` | Preview for checking |

**In Grasshopper:** open `grasshopper/slab_importer.gh`, set its file path to your `name_vectors.json`, then bake.

---

## Troubleshooting
| Problem | Fix |
|---|---|
| "Python not found" | Reinstall Python and tick *Add to PATH* (Windows). Restart your computer. |
| "Couldn't find the 4 corners of the mat" | Make sure all corners are in the photo. In the app's left panel, open *Mat detection* and lower *Minimum brightness*. Or retake the photo in more even light. |
| The outline includes the mat or misses wood | Choose the **large** AI model in the left panel, or retake the photo with the slab centred. |
| Slow | Normal on laptops without a graphics card: 30 s to 2 min per photo with the small model. |
| Install failed halfway | **Conda:** run `conda env remove -n slabscan` in Terminal / Anaconda Prompt. **No conda:** delete the `.venv` folder. Then double-click the start file again. |
| It reinstalls everything even though I have conda | The start file looks for conda in the standard install folders. If yours is elsewhere, start it from a terminal where `conda` works: `./start_mac.command` |

---

## For developers
```bash
conda env create -f environment.yml
```
```bash
conda activate slabscan
```
(or `pip install -r requirements.txt` into any Python 3.10–3.12 environment)
```bash
streamlit run app.py                    # the student app
```
```bash
python -m slabscan                      # batch: every photo in data/raw_pictures
```
```bash
python -m slabscan --unwarp-only        # only straighten photos (former Colab notebook)
```
```bash
python -m pytest -q                     # tests (no AI model needed)
```
- Code layout, outputs and the improvement roadmap: [docs/PIPELINE.md](docs/PIPELINE.md)
- Status and change log: [docs/IMPLEMENTATION_LOG.md](docs/IMPLEMENTATION_LOG.md)
- Agent entry point: [AGENTS.md](AGENTS.md)

Uses Meta's [Segment Anything](https://github.com/facebookresearch/segment-anything).
