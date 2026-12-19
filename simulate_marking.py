import cv2
import numpy as np
import os
import config
import utils.preprocessor as prep
import utils.barcode as bc

def simulate_filled_sheets():
    """
    Takes the raw blank templates, aligns them using the preprocessor,
    and programmatically overlays realistic bubble markings and handwritten text box values.
    Saves the resulting 'filled' sheets as high-fidelity debug targets.
    """
    input_dir = os.path.join(config.PROJECT_DIR, "input")
    raw_p1_path = os.path.join(input_dir, "media__1779819099814.jpg")
    raw_p3_path = os.path.join(input_dir, "media__1779819109464.png")
    
    print("--- Simulating Student Markings on Templates ---")
    
    # 1. Load raw images
    raw_p1 = cv2.imread(raw_p1_path)
    raw_p3 = cv2.imread(raw_p3_path)
    
    if raw_p1 is None or raw_p3 is None:
        raise FileNotFoundError("Raw blank scans were not found in the input directory.")
        
    # 2. Decode barcodes (just to verify)
    print(f"Template 1 Barcode decoded: {bc.decode_barcode(raw_p1)}")
    print(f"Template 2 Barcode decoded: {bc.decode_barcode(raw_p3)}")
    
    # 3. Align raw templates using anchor squares
    print("Aligning templates using anchor perspective/affine warp...")
    aligned_p1 = prep.align_sheet_part1(raw_p1)
    aligned_p3 = prep.align_sheet_part3(raw_p3)
    
    # Helper to draw solid realistic marks
    def fill_bubble(img, cx, cy, radius=5):
        cv2.circle(img, (int(cx), int(cy)), radius, (38, 28, 28), -1)
        cv2.circle(img, (int(cx), int(cy)), radius - 1, (18, 8, 8), -1)
        
    # Helper to draw mock handwriting
    def write_hw(img, text, start_x, start_y, spacing, box_w=20, box_h=25):
        for i, char in enumerate(text):
            x = int(start_x + i * spacing + (box_w - 12) // 2)
            y = int(start_y + box_h - (box_h - 18) // 2)
            cv2.putText(img, char, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)
            
    alpha_mapping = config.ALPHA_CHARS
    
    # --- Mark Part-I ---
    filled_p1 = aligned_p1.copy()
    
    # Branch: 'C12'
    fill_bubble(filled_p1, 527, 116.5 + 2 * 21.4)
    fill_bubble(filled_p1, 548, 116.5 + 1 * 21.4)
    fill_bubble(filled_p1, 568, 116.5 + 2 * 21.4)
    write_hw(filled_p1, "C12", 516, 75, 20)
    
    # Paper Code: '8196'
    fill_bubble(filled_p1, 609, 117.5 + 8 * 21.5)
    fill_bubble(filled_p1, 629, 117.5 + 1 * 21.5)
    fill_bubble(filled_p1, 649, 117.5 + 9 * 21.5)
    fill_bubble(filled_p1, 669, 117.5 + 6 * 21.5)
    write_hw(filled_p1, "8196", 598, 75, 20)
    
    # Enrollment Number: '12345C67890'
    enroll_val = "12345C67890"
    enroll_cols = [710, 730, 751, 771, 791, 811, 831, 852, 873, 893, 913]
    for idx, char in enumerate(enroll_val):
        cx = enroll_cols[idx]
        if char.isalpha():
            r_idx = alpha_mapping.index(char)
            fill_bubble(filled_p1, cx, 119.5 + r_idx * 21.5)
        else:
            r_idx = int(char)
            fill_bubble(filled_p1, cx, 119.5 + r_idx * 21.5)
    write_hw(filled_p1, enroll_val, 700, 75, 20.3)
    
    # Type: Regular
    fill_bubble(filled_p1, 364, 181, radius=6)
    
    # --- Mark Part-III ---
    filled_p3 = aligned_p3.copy()
    
    # Head Valuer Marks: '085'
    fill_bubble(filled_p3, 605, 184 + 0 * 20.9)
    fill_bubble(filled_p3, 624, 184 + 8 * 20.9)
    fill_bubble(filled_p3, 644, 184 + 5 * 20.9)
    write_hw(filled_p3, "085", 595, 130, 20, box_w=20, box_h=20)
    
    # Valuer Marks: '085'
    fill_bubble(filled_p3, 742, 184 + 0 * 20.7)
    fill_bubble(filled_p3, 761, 184 + 8 * 20.7)
    fill_bubble(filled_p3, 780, 184 + 5 * 20.7)
    write_hw(filled_p3, "085", 732, 130, 20, box_w=20, box_h=20)
    
    # Answer Book Sr No: '42'
    fill_bubble(filled_p3, 859, 183 + 4 * 20.7)
    fill_bubble(filled_p3, 878, 183 + 2 * 20.7)
    write_hw(filled_p3, "42", 849, 130, 20, box_w=20, box_h=20)
    
    # Save the output images inside debug directory
    filled_p1_path = os.path.join(config.DEBUG_DIR, "filled_part1.png")
    filled_p3_path = os.path.join(config.DEBUG_DIR, "filled_part3.png")
    cv2.imwrite(filled_p1_path, filled_p1)
    cv2.imwrite(filled_p3_path, filled_p3)
    
    print(f"Saved filled templates:\n- {filled_p1_path}\n- {filled_p3_path}")
    print("Markings simulation completed successfully!\n")

if __name__ == "__main__":
    simulate_filled_sheets()
