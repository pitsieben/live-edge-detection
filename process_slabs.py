"""
Live-Edge Timber Digitization and Vectorization Pipeline
Executes homographic correction and semantic segmentation (SAM) to generate
high-fidelity, categorized polylines (Top, Bottom, Left, Right) for architectural nesting.
"""

import os
import cv2
import json
import torch
import imutils
import numpy as np
import glob
from segment_anything import sam_model_registry, SamPredictor

# 1. Directory Initialization (Relative Local Paths)
DIR_IN = "./data/raw_pictures"
DIR_OUT = "./data/processed_outputs"
os.makedirs(DIR_OUT, exist_ok=True)

# 2. Hardware Acceleration & SAM Initialization
# Automatically utilizes CUDA (NVIDIA), MPS (Apple Silicon), or defaults to CPU
if torch.cuda.is_available():
    DEVICE = torch.device('cuda:0')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')

MODEL_TYPE = "vit_h"
CHECKPOINT_PATH = "sam_vit_h_4b8939.pth" # Must reside in the root directory

print(f"Initializing SAM on device: {DEVICE}")
sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
sam.to(device=DEVICE)
predictor = SamPredictor(sam)

def order_points(pts):
    """Sorts boundary coordinates for perspective transformation: TL, TR, BR, BL."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    """Executes the orthographic projection based on calibration mat corners."""
    rect = order_points(pts)
    goalWidth, goalHeight = 3750, 1220
    
    dst = np.array([
        [0, 0], [goalWidth - 1, 0],
        [goalWidth - 1, goalHeight - 1], [0, goalHeight - 1]
    ], dtype="float32")
    
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (goalWidth, goalHeight), flags=cv2.INTER_LINEAR)

def extract_mat_corners(image, lower_range, upper_range):
    """Isolates the calibration mat via HSV thresholding to establish homography."""
    ratio = image.shape[0] / 900.0
    resized = imutils.resize(image.copy(), height=900)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_range, upper_range)
    
    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx, ratio
            
    raise ValueError("Calibration mat contour not identified. Verify HSV thresholds.")

def segment_and_categorize(warped_image):
    """
    Executes zero-shot segmentation, isolates the bounding box, 
    and computes both global and local spatial coordinates.
    """
    predictor.set_image(warped_image)
    h, w = warped_image.shape[:2]
    input_point = np.array([[w // 2, h // 2]])
    input_label = np.array([1])
    
    masks, _, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=False,
    )
    
    mask_binary = (masks[0] * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    slab_cnt = max(cnts, key=cv2.contourArea)
    
    epsilon = 0.0005 * cv2.arcLength(slab_cnt, True)
    approx_cnt = cv2.approxPolyDP(slab_cnt, epsilon, True).reshape(-1, 2)
    
    # Bounding Box Extraction
    x, y, bw, bh = cv2.boundingRect(approx_cnt)
    
    # Matrix Masking and Cropping (RGBA Conversion)
    warped_bgra = cv2.cvtColor(warped_image, cv2.COLOR_BGR2BGRA)
    warped_bgra[:, :, 3] = mask_binary 
    cropped_slab_img = warped_bgra[y:y+bh, x:x+bw] 
    
    # Coordinate Translation Parameters
    center_y_local = bh / 2.0
    left_bound_local = bw * 0.05
    right_bound_local = bw * 0.95
    
    # Dual-Coordinate Tracking Dictionaries
    local_curves = {"top": [], "bottom": [], "left": [], "right": []}
    global_curves = {"top": [], "bottom": [], "left": [], "right": []}
    
    for pt in approx_cnt:
        gx, gy = float(pt[0]), float(pt[1]) # Global coordinates
        lx, ly = gx - x, gy - y             # Local translated coordinates
        
        global_coord = [gx, gy, 0.0]
        local_coord = [lx, ly, 0.0] 
        
        if lx < left_bound_local:
            local_curves["left"].append(local_coord)
            global_curves["left"].append(global_coord)
        elif lx > right_bound_local:
            local_curves["right"].append(local_coord)
            global_curves["right"].append(global_coord)
        elif ly < center_y_local:
            local_curves["top"].append(local_coord)
            global_curves["top"].append(global_coord)
        else:
            local_curves["bottom"].append(local_coord)
            global_curves["bottom"].append(global_coord)
            
    return local_curves, global_curves, mask_binary, cropped_slab_img

def visualize_segmentation(image, mask_binary, curves):
    """
    Generates a visual diagnostic overlay combining the SAM mask 
    and the geometrically categorized boundaries.
    """
    # Initialize the alpha-blended overlay for the semantic mask
    diagnostic_img = image.copy()
    mask_colored = np.zeros_like(image)
    mask_colored[mask_binary == 255] = [0, 255, 0] # Assign green to the segmented region
    
    # Blend the mask with the base image (30% opacity)
    cv2.addWeighted(mask_colored, 0.3, diagnostic_img, 0.7, 0, diagnostic_img)
    
    # Establish a color taxonomy for boundary categorization (BGR format)
    colors = {
        "top": (255, 0, 0),    # Blue
        "bottom": (0, 0, 255), # Red
        "left": (0, 255, 255), # Yellow
        "right": (255, 0, 255) # Magenta
    }
    
    # Project the computed polyline vertices onto the image matrix
    for category, points in curves.items():
        color = colors[category]
        for pt in points:
            # Cast floating-point coordinates to integers for pixel rendering
            cv2.circle(diagnostic_img, (int(pt[0]), int(pt[1])), 3, color, -1)
            
    # Execute the local UI rendering thread
    # The script will pause execution until a keyboard input is registered
    cv2.imshow("Diagnostic: SAM Mask & Boundary Categorization", diagnostic_img)
    print("Visual diagnostic active. Press any key on the image window to process the next slab...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def process_dataset():
    """Iterates through the raw image directory and executes the processing pipeline."""
    paths = glob.glob(os.path.join(DIR_IN, "*.jpg"))
    if not paths:
        print(f"Warning: No .jpg files found in {DIR_IN}")
        return

    # Standardized HSV thresholds for the background calibration mat
    lower_range = np.array([0, 0, 85])
    upper_range = np.array([200, 235, 235])
    
    for img_path in paths:
        f_name, _ = os.path.splitext(os.path.basename(img_path))
        print(f"Processing structural data: {f_name}")
        
        try:
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Failed to read image at {img_path}")
            
           # Phase 1: Perspective Correction
            pts, ratio = extract_mat_corners(image, lower_range, upper_range)
            warped = four_point_transform(image, pts.reshape(4, 2) * ratio)
            
            # Phase 2: Segmentation, Vectorization, and Masking
            local_curves, global_curves, mask_binary, isolated_img = segment_and_categorize(warped)
            
            # Phase 3: Visual Diagnostics (Utilizing Global Coordinate Space)
            visualize_segmentation(warped, mask_binary, global_curves)
            
            # Phase 4: Data Export (Utilizing Local Coordinate Space & RGBA matrix)
            img_out_path = os.path.join(DIR_OUT, f"{f_name}_isolated.png")
            json_out_path = os.path.join(DIR_OUT, f"{f_name}_vectors.json")
            
            cv2.imwrite(img_out_path, isolated_img)
            with open(json_out_path, 'w') as f:
                json.dump(local_curves, f, indent=4)
                
            print(f"Successfully exported geometry and texture for {f_name}.")
            
        except Exception as e:
            print(f"Error processing {f_name}: {str(e)}")

if __name__ == '__main__':
    process_dataset()