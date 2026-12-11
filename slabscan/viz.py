"""Diagnostic overlay: green mask, edges coloured top=blue, bottom=red, left=yellow, right=magenta."""
import cv2
import numpy as np

COLORS = {"top": (255, 0, 0), "bottom": (0, 0, 255), "left": (0, 255, 255), "right": (255, 0, 255)}


def overlay(image, mask, sides):
    img = image.copy()
    tint = np.zeros_like(img)
    tint[mask > 0] = (0, 255, 0)
    cv2.addWeighted(tint, 0.3, img, 0.7, 0, img)
    for side, seg in sides.items():
        if len(seg) > 1:
            cv2.polylines(img, [seg.astype(np.int32).reshape(-1, 1, 2)], False, COLORS[side], 4)
    return img


def show(img, title="slabscan diagnostic"):
    cv2.imshow(title, img)
    print("Press any key in the window to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def draw_corners(image, corners):
    """Outline the detected mat on the original photo (for step 1 feedback)."""
    img = image.copy()
    t = max(4, img.shape[1] // 300)
    cv2.polylines(img, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), t)
    for c in corners:
        cv2.circle(img, tuple(int(v) for v in c), t * 4, (0, 0, 255), -1)
    return img
