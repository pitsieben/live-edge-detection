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
if torch.cuda.is_available():
    DEVICE = torch.device('cuda:0')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')

MODEL_TYPE = "vit_h"
CHECKPOINT_PATH = "sam_vit_h_4b8939.pth" 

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
    Executes Minimum Area Rectangle evaluation. Extracts true geometric 
    vertices to eliminate topological bleed across non-orthogonal cross-cuts.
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
    approx_cnt = cv2.approxPolyDP(slab_cnt, epsilon, True)
    
    # 1. Image Masking and Cropping
    x, y, bw, bh = cv2.boundingRect(approx_cnt)
    warped_bgra = cv2.cvtColor(warped_image, cv2.COLOR_BGR2BGRA)
    warped_bgra[:, :, 3] = mask_binary 
    cropped_slab_img = warped_bgra[y:y+bh, x:x+bw] 
    
    # 2. Minimum Area Rectangle (OBB) Vertex Extraction
    pts = approx_cnt.reshape(-1, 2)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    
    corner_indices = []
    for corner in box:
        dist = np.linalg.norm(pts - corner, axis=1)
        corner_indices.append(int(np.argmin(dist)))
        
    corner_indices = sorted(list(set(corner_indices)))
    
    # Fallback mechanism if contour topography causes overlapping corner indices
    if len(corner_indices) != 4:
        i_left = int(np.argmin(pts[:, 0]))
        i_right = int(np.argmax(pts[:, 0]))
        i_top = int(np.argmin(pts[:, 1]))
        i_bot = int(np.argmax(pts[:, 1]))
        corner_indices = sorted(list(set([i_left, i_right, i_top, i_bot])))
        
    # 3. Topological Slicing
    segments = []
    for i in range(len(corner_indices)):
        start_idx = corner_indices[i]
        end_idx = corner_indices[(i + 1) % len(corner_indices)]
        
        if start_idx < end_idx:
            segments.append(pts[start_idx:end_idx+1])
        else:
            segments.append(np.concatenate((pts[start_idx:], pts[:end_idx+1])))
            
    # 4. Length-Based Classification
    segments_sorted = sorted(segments, key=lambda s: len(s))
    
    if len(segments_sorted) >= 4:
        left_right = segments_sorted[:2]
        top_bottom = segments_sorted[2:]
        
        left_seg = left_right[0] if np.mean(left_right[0][:, 0]) < np.mean(left_right[1][:, 0]) else left_right[1]
        right_seg = left_right[1] if np.mean(left_right[0][:, 0]) < np.mean(left_right[1][:, 0]) else left_right[0]
        
        top_seg = top_bottom[0] if np.mean(top_bottom[0][:, 1]) < np.mean(top_bottom[1][:, 1]) else top_bottom[1]
        bottom_seg = top_bottom[1] if np.mean(top_bottom[0][:, 1]) < np.mean(top_bottom[1][:, 1]) else top_bottom[0]
    else:
        top_seg, bottom_seg, left_seg, right_seg = [], [], [], []
        
    # 5. Dual-Coordinate Array Formatting
    def format_pts(pt_list, local_translation=False):
        if len(pt_list) == 0: return []
        if local_translation:
            return [[float(p[0] - x), float(p[1] - y), 0.0] for p in pt_list]
        return [[float(p[0]), float(p[1]), 0.0] for p in pt_list]

    local_curves = {
        "top": format_pts(top_seg, True),
        "bottom": format_pts(bottom_seg, True),
        "left": format_pts(left_seg, True),
        "right": format_pts(right_seg, True)
    }
    
    global_curves = {
        "top": format_pts(top_seg, False),
        "bottom": format_pts(bottom_seg, False),
        "left": format_pts(left_seg, False),
        "right": format_pts(right_seg, False)
    }
    
    return local_curves, global_curves, mask_binary, cropped_slab_img

def visualize_segmentation(image, mask_binary, curves):
    """
    Generates a visual diagnostic overlay combining the SAM mask 
    and the geometrically categorized boundaries.
    """
    diagnostic_img = image.copy()
    mask_colored = np.zeros_like(image)
    mask_colored[mask_binary == 255] = [0, 255, 0] 
    
    cv2.addWeighted(mask_colored, 0.3, diagnostic_img, 0.7, 0, diagnostic_img)
    
    colors = {
        "top": (255, 0, 0),    
        "bottom": (0, 0, 255), 
        "left": (0, 255, 255), 
        "right": (255, 0, 255) 
    }
    
    for category, points in curves.items():
        color = colors[category]
        for pt in points:
            cv2.circle(diagnostic_img, (int(pt[0]), int(pt[1])), 3, color, -1)
            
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

    lower_range = np.array([0, 0, 85])
    upper_range = np.array([200, 235, 235])
    
    for img_path in paths:
        f_name, _ = os.path.splitext(os.path.basename(img_path))
        print(f"Processing structural data: {f_name}")
        
        try:
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Failed to read image at {img_path}")
            
            pts, ratio = extract_mat_corners(image, lower_range, upper_range)
            warped = four_point_transform(image, pts.reshape(4, 2) * ratio)
            
            local_curves, global_curves, mask_binary, isolated_img = segment_and_categorize(warped)
            
            visualize_segmentation(warped, mask_binary, global_curves)
            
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