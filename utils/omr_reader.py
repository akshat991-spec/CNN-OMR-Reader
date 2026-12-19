import cv2
import numpy as np
from config import FILL_THRESHOLD, ALPHA_CHARS

def check_bubble_mean(image, cx, cy, radius=5):
    """
    Measures the average grayscale intensity of a circular region representing a bubble.
    Performs a local search within a small window to align with sub-pixel shift.
    Darker values mean the bubble is filled.
    """
    h, w = image.shape[:2]
    
    # Local search to find the darkest sub-pixel center (accounts for scan shift/warp tolerance)
    best_mean = 255.0
    
    for dx in range(-6, 7):
        for dy in range(-6, 7):
            test_cx = cx + dx
            test_cy = cy + dy
            
            x1 = max(0, int(test_cx - radius))
            x2 = min(w, int(test_cx + radius + 1))
            y1 = max(0, int(test_cy - radius))
            y2 = min(h, int(test_cy + radius + 1))
            
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            # Use Red channel (index 2 in BGR) to perform color dropout on pink/red OMR template lines
            gray = crop[:, :, 2] if len(crop.shape) == 3 else crop
            
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, (crop.shape[1] // 2, crop.shape[0] // 2), radius - 1, 255, -1)
            
            mean_val = cv2.mean(gray, mask=mask)[0]
            if mean_val < best_mean:
                best_mean = mean_val
                
    return float(best_mean)


def read_omr_grid(image, grid_config):
    """
    Decodes an OMR grid by evaluating mean pixel intensities column-by-column.
    Detects conflicts (multiple marks) and blanks (no marks).
    """
    columns = grid_config["columns"]
    start_y = grid_config["start_y"]
    dy = grid_config["dy"]
    column_types = grid_config["column_types"]
    
    decoded_chars = []
    
    for c_idx, cx in enumerate(columns):
        col_type = column_types[c_idx]
        num_rows = grid_config["rows_alpha"] if col_type == "alpha" else grid_config["rows_numeric"]
        
        means = []
        for r in range(num_rows):
            cy = start_y + r * dy
            means.append(check_bubble_mean(image, cx, cy))
            
        # The filled bubble will have the LOWEST mean value (darkest)
        sorted_indices = sorted(range(len(means)), key=lambda i: means[i])
        darkest_idx = sorted_indices[0]
        second_darkest_idx = sorted_indices[1]
        
        # Threshold: if the darkest bubble is sufficiently dark
        if means[darkest_idx] < FILL_THRESHOLD:
            # Check for conflict: is second darkest bubble also filled?
            if means[second_darkest_idx] < FILL_THRESHOLD and (means[second_darkest_idx] - means[darkest_idx] < 35):
                decoded_chars.append("X") # Conflict/Multiple Marks
            else:
                val = ALPHA_CHARS[darkest_idx] if col_type == "alpha" else str(darkest_idx)
                decoded_chars.append(val)
        else:
            decoded_chars.append("?") # Blank/No Mark
            
    return "".join(decoded_chars)

def read_regular_ex(image, reg_coord, ex_coord):
    """
    Decodes the Regular / Ex OMR options.
    """
    reg_mean = check_bubble_mean(image, reg_coord[0], reg_coord[1], radius=6)
    ex_mean = check_bubble_mean(image, ex_coord[0], ex_coord[1], radius=6)
    
    if reg_mean < FILL_THRESHOLD and ex_mean < FILL_THRESHOLD:
        if abs(reg_mean - ex_mean) < 35:
            return "CONFLICT"
        return "Regular" if reg_mean < ex_mean else "Ex"
    elif reg_mean < FILL_THRESHOLD:
        return "Regular"
    elif ex_mean < FILL_THRESHOLD:
        return "Ex"
    else:
        return "BLANK"
    return "BLANK"
