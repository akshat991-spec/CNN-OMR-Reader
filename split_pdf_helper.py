import cv2
import numpy as np
import os
import sys
import fitz  # PyMuPDF

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

import config
import utils.preprocessor as prep

def split_and_save_pdf(pdf_path, output_dir=None, zoom=2.5):
    """
    Reads a combined PDF, splits each page into its Part-I (top) and Part-III (bottom)
    segments, aligns both segments perfectly, and saves them as high-quality PNGs.
    """
    if output_dir is None:
        output_dir = config.OUTPUT_DIR
        
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Opening combined PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    print(f"Total pages found: {len(doc)}")
    
    for page_num in range(len(doc)):
        print(f"\n--- Processing Page {page_num + 1} ---")
        page = doc.load_page(page_num)
        
        # Render PDF page to image representation
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        
        if pix.n == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
        print(f"  Rendered page shape: {img_bgr.shape[1]}x{img_bgr.shape[0]}")
        
        try:
            print("  Splitting combined page and aligning segments...")
            aligned_p1, aligned_p3 = prep.split_combined_sheet(img_bgr)
            
            p1_filename = f"OMR_Sample_page{page_num+1}_Part1_aligned.png"
            p3_filename = f"OMR_Sample_page{page_num+1}_Part3_aligned.png"
            
            p1_path = os.path.join(output_dir, p1_filename)
            p3_path = os.path.join(output_dir, p3_filename)
            
            cv2.imwrite(p1_path, aligned_p1)
            cv2.imwrite(p3_path, aligned_p3)
            
            print(f"  [SUCCESS] Saved aligned Part-I   -> {p1_path}")
            print(f"  [SUCCESS] Saved aligned Part-III -> {p3_path}")
            
        except Exception as e:
            print(f"  [ERROR] Failed to split/align page {page_num+1}: {e}")

if __name__ == "__main__":
    # Default path to the combined OMR_Sample.pdf
    pdf_file = os.path.join(config.PROJECT_DIR, "input", "OMR_Sample.pdf")
    
    if not os.path.exists(pdf_file):
        # Fallback to local input dir if scratch project path differs
        pdf_file = os.path.join(os.path.dirname(__file__), "input", "OMR_Sample.pdf")
        
    if os.path.exists(pdf_file):
        split_and_save_pdf(pdf_file)
    else:
        print(f"[Error] Combined PDF file not found at: {pdf_file}")
