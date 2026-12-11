# Live-Edge Timber Digitization and Vectorization Pipeline

This pipeline automates the extraction of geometric and textural data from images of live-edge timber slabs. It is designed to take raw photographs of timber slabs on a calibration mat, orthorectify them, isolate the slab using AI-based semantic segmentation, and extract categorized boundary curves for architectural and manufacturing applications.

## Key Features

1. **Orthographic Projection (Homography):**
   Detects a predefined calibration mat in the raw image using HSV thresholding and applies a perspective transform to create an accurate orthographic projection of the slab.
2. **Semantic Segmentation (SAM):**
   Utilizes Meta's Segment Anything Model (SAM) to precisely isolate the timber slab from the background calibration mat.
3. **Topological Boundary Categorization:**
   Extracts boundary points from the segmented mask and categorizes them into local polylines (Top, Bottom, Left, and Right edges) by evaluating minimum area bounding boxes.
4. **Data Export:**
   - **Texture & Mask:** Outputs an isolated `.png` image of the slab with a transparent background.
   - **Geometry:** Outputs a `.json` file containing the categorized 3D coordinate arrays for each edge.
5. **Interactive Diagnostic Visualizer:**
   Previews the segmentation mask and categorized curves (Top: Blue, Bottom: Red, Left: Yellow, Right: Magenta) in an interactive window before processing the next image.

## Setup & Installation

We recommend using [Conda](https://docs.conda.io/en/latest/miniconda.html) to manage dependencies and create an isolated environment for this pipeline.

### 1. Create a Conda Environment

Open your terminal and run the following commands to create and activate a new environment (e.g., `timber-env`) using Python 3.10:

```bash
conda create -n timber-env python=3.10 -y
conda activate timber-env
```

### 2. Install Dependencies

With the environment activated, install the required packages:

```bash
pip install -r requirements.txt
```

*(Note: Depending on your hardware, you may want to install PyTorch with specific CUDA or MPS support. Refer to the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for details.)*

### 3. Download SAM Model Checkpoint

This script relies on Meta's **Segment Anything Model (SAM)**. Specifically, it uses the large `vit_h` model checkpoint.

You must download the model checkpoint before running the script and place it in the repo root (or set `sam_checkpoint` in your config).

**Download SAM Model Checkpoints here:**
- [sam_vit_h_4b8939.pth (Used in this script)](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)
- [Official SAM GitHub Repository](https://github.com/facebookresearch/segment-anything)

## Layout

```
slabscan/            pipeline package (rectify → segment → edges → export)
grasshopper/         slab_importer.gh
tests/               SAM-free tests
docs/                PIPELINE.md (stages, limits, improvements), IMPLEMENTATION_LOG.md
data/raw_pictures/   input photos (git-ignored)
data/processed_outputs/
AGENTS.md            entry point for coding agents
```

## Usage

```bash
pip install -r requirements.txt
```

```bash
python -m slabscan                      # all images in data/raw_pictures
```

```bash
python -m slabscan photo1.jpg --show    # open the diagnostic window per image
```

```bash
python -m slabscan --unwarp-only        # just rectify (the former Colab notebook)
```

```bash
python -m slabscan -c config.yaml       # override mat size, HSV range, SAM model…
```

Outputs per photo: `_isolated.png`, `_vectors.json` (Grasshopper), `_meta.json` (mm, Y-up), `_diagnostic.jpg`. See `docs/PIPELINE.md`.
