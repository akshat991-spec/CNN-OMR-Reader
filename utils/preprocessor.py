import cv2
import numpy as np
import sheets.part1_config as p1_cfg
import sheets.part3_config as p3_cfg

def detect_anchor_squares(image, min_area=150, max_area=600):
    """
    Finds square contours that are solid dark.
    Returns list of (cx, cy) coordinate tuples.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    # Invert image (adaptive or simple threshold to find solid black regions)
    _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h
        area = cv2.contourArea(cnt)
        
        # 20x20 squares filter
        if 0.8 <= aspect_ratio <= 1.2 and min_area <= area <= max_area:
            crop = gray[y+2:y+h-2, x+2:x+w-2]
            if crop.size > 0 and np.mean(crop) < 85: # Relaxed threshold to be robust to lighter scans
                cx = x + w // 2
                cy = y + h // 2
                candidates.append((cx, cy))
                
    return candidates

def align_sheet_part1(image):
    """
    Finds anchors on Part-I sheet and aligns to standard canvas (1000x584)
    using Affine Transform based on 3 reference anchors (TR, BL, BR).
    Uses dynamic y-sorting within left/right column bounds.
    """
    h, w = image.shape[:2]
    if w != 1024:
        scale = 1024.0 / w
        new_h = int(h * scale)
        image = cv2.resize(image, (1024, new_h), interpolation=cv2.INTER_AREA)
        
    candidates = detect_anchor_squares(image)
    
    # Filter candidates by expected columns
    left_cands = [p for p in candidates if p[0] < 600]
    right_cands = [p for p in candidates if p[0] > 800]
    
    if len(left_cands) < 1 or len(right_cands) < 2:
        raise ValueError(f"Could not locate all 3 anchors for Part-I. Left cands: {left_cands}, Right cands: {right_cands}")
        
    # Classify dynamically by sorting y coordinates
    bl = sorted(left_cands, key=lambda p: p[1])[-1] # Largest y
    sorted_right = sorted(right_cands, key=lambda p: p[1])
    tr = sorted_right[0] # Smallest y
    br = sorted_right[-1] # Largest y
    
    pts_src = np.float32([tr, bl, br])
    pts_dst = np.float32([p1_cfg.ANCHOR_REF_TR, p1_cfg.ANCHOR_REF_BL, p1_cfg.ANCHOR_REF_BR])
    
    matrix = cv2.getAffineTransform(pts_src, pts_dst)
    warped = cv2.warpAffine(image, matrix, (1000, 584))
    return warped

def align_sheet_part3(image):
    """
    Finds anchors on Part-III sheet and aligns to standard canvas (1000x420)
    using Perspective Transform based on 4 reference anchors (TL, TR, BL, BR).
    Uses dynamic y-sorting within left/right column bounds.
    """
    h, w = image.shape[:2]
    if w != 1024:
        scale = 1024.0 / w
        new_h = int(h * scale)
        image = cv2.resize(image, (1024, new_h), interpolation=cv2.INTER_AREA)
        
    candidates = detect_anchor_squares(image)
    
    # Filter candidates by expected columns
    left_cands = [p for p in candidates if p[0] < 650]
    right_cands = [p for p in candidates if p[0] > 800]
    
    if len(left_cands) < 2 or len(right_cands) < 2:
        raise ValueError(f"Could not locate all 4 anchors for Part-III. Left cands: {left_cands}, Right cands: {right_cands}")
        
    # Classify dynamically by sorting y coordinates
    sorted_left = sorted(left_cands, key=lambda p: p[1])
    tl = sorted_left[0] # Smallest y
    bl = sorted_left[-1] # Largest y
    
    sorted_right = sorted(right_cands, key=lambda p: p[1])
    tr = sorted_right[0] # Smallest y
    br = sorted_right[-1] # Largest y
    
    pts_src = np.float32([tl, tr, bl, br])
    pts_dst = np.float32([p3_cfg.ANCHOR_REF_TL, p3_cfg.ANCHOR_REF_TR, p3_cfg.ANCHOR_REF_BL, p3_cfg.ANCHOR_REF_BR])
    
    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(image, matrix, (1000, 420))
    return warped


def split_combined_sheet(image):
    """
    Splits a single full combined sheet (containing both Part-I at the top 
    and Part-III at the bottom) into its respective Part-I and Part-III crops
    based on relative height percentages, then aligns each segment perfectly
    to their respective standard canvas dimensions.

    Returns:
        (aligned_part1, aligned_part3): A tuple of aligned Part-I and Part-III images (numpy ndarrays).
    """
    h, w = image.shape[:2]
    
    # Part-I: top region (0 to 46% height)
    # Part-III: bottom region (54% to 100% height)
    part1_crop = image[0:int(h * 0.46), :]
    part3_crop = image[int(h * 0.54):, :]
    
    # Align each using the existing alignment functions
    aligned_part1 = align_sheet_part1(part1_crop)
    aligned_part3 = align_sheet_part3(part3_crop)
    
    return aligned_part1, aligned_part3

