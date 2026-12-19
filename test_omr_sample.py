"""
Test: Run the full pipeline on OMR_Sample.pdf (dedicated scanner quality).
Compares alignment & extraction results against a phone-scanned input.
"""
import cv2
import os
import sys
import json
import numpy as np
import fitz  # PyMuPDF

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

import config
import utils.barcode as bc
import utils.preprocessor as prep
import utils.omr_reader as omr
import utils.htr as htr

import sheets.part1_config as p1_cfg
import sheets.part3_config as p3_cfg


def pdf_to_images(pdf_path, zoom=2.5):
    """Convert PDF to list of BGR images."""
    doc = fitz.open(pdf_path)
    images = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        images.append(img)
        h, w = img.shape[:2]
        print(f"  Page {page_num}: {w}x{h} pixels (zoom={zoom})")
    return images


def test_single_image(img, label, save_prefix):
    """Run alignment + extraction on a single image. Returns result dict."""
    print(f"\n{'='*60}")
    print(f"  Testing: {label}")
    print(f"{'='*60}")
    h, w = img.shape[:2]
    print(f"  Input size: {w}x{h}")

    # 1. Barcode
    barcode = bc.decode_barcode(img)
    print(f"  Barcode: {barcode}")

    # 2. Try alignment (Part-III first, then Part-I)
    sheet_type = None
    aligned = None

    try:
        aligned = prep.align_sheet_part3(img)
        sheet_type = "PART3"
        print(f"  Sheet classified as: PART-III")
    except Exception as e:
        print(f"  Part-III alignment failed: {e}")
        try:
            aligned = prep.align_sheet_part1(img)
            sheet_type = "PART1"
            print(f"  Sheet classified as: PART-I")
        except Exception as e2:
            print(f"  Part-I alignment failed: {e2}")
            print(f"  ** ALIGNMENT COMPLETELY FAILED **")
            return {"status": "ALIGNMENT_FAILED", "label": label}

    # Save aligned image
    aligned_path = os.path.join(config.DEBUG_DIR, f"{save_prefix}_aligned.png")
    cv2.imwrite(aligned_path, aligned)
    print(f"  Aligned image saved: {aligned_path}")

    result = {"label": label, "sheet_type": sheet_type, "barcode": barcode}

    # 3. Extract OMR + Handwritten
    if sheet_type == "PART1":
        grids = p1_cfg.OMR_GRIDS
        crops = p1_cfg.HANDWRITTEN_CROPS
    else:
        grids = p3_cfg.OMR_GRIDS
        crops = p3_cfg.HANDWRITTEN_CROPS

    for name, grid in grids.items():
        omr_val = omr.read_omr_grid(aligned, grid)
        if sheet_type == "PART1" and name == "enrollment_number" and len(omr_val) == 12:
            omr_val = omr_val[:5] + omr_val[6:]
        if name in ["valuer_marks", "head_valuer_marks"]:
            omr_val = omr_val.replace("?", "_")
        result[f"{name}_omr"] = omr_val
        print(f"  {name:30s} (OMR):  {omr_val}")

    for name, bbox in crops.items():
        omr_key = f"{name}_omr"
        omr_val = result.get(omr_key, None)
        hw_val = htr.extract_handwritten_text(aligned, bbox, expected_val_from_omr=omr_val, field_name=name)
        result[f"{name}_hw"] = hw_val
        print(f"  {name:30s} (HTR):  {hw_val}")

    return result


if __name__ == "__main__":
    # Initialize OCR engine
    print("Initializing OCR engine...")
    engine = htr.init_ocr()
    print(f"Active engine: {engine}\n")

    # --- Test 1: OMR_Sample.pdf (dedicated scanner) ---
    sample_pdf = os.path.join(config.PROJECT_DIR, "input", "OMR_Sample.pdf")
    print(f"\n{'#'*60}")
    print(f"  FILE: OMR_Sample.pdf (Dedicated Scanner)")
    print(f"{'#'*60}")
    sample_imgs = pdf_to_images(sample_pdf)

    sample_results = []
    for i, img in enumerate(sample_imgs):
        res = test_single_image(img, f"OMR_Sample page {i}", f"omr_sample_p{i}")
        sample_results.append(res)

    # --- Test 2: candidate.pdf (Adobe phone scan) for comparison ---
    adobe_pdf = os.path.join(config.PROJECT_DIR, "input", "candidate.pdf")
    print(f"\n{'#'*60}")
    print(f"  FILE: candidate.pdf (Adobe Phone Scan)")
    print(f"{'#'*60}")
    adobe_imgs = pdf_to_images(adobe_pdf)

    adobe_results = []
    for i, img in enumerate(adobe_imgs):
        res = test_single_image(img, f"candidate.pdf page {i}", f"adobe_scan_p{i}")
        adobe_results.append(res)

    # --- Summary ---
    print(f"\n\n{'='*60}")
    print("  SUMMARY: Scanner vs Phone Camera")
    print(f"{'='*60}")

    for label, results in [("Scanner (OMR_Sample)", sample_results), ("Phone (candidate.pdf)", adobe_results)]:
        print(f"\n--- {label} ---")
        for r in results:
            st = r.get("sheet_type", "FAILED")
            bc_val = r.get("barcode", "N/A")
            print(f"  Page: {r['label']}")
            print(f"    Sheet type: {st}")
            print(f"    Barcode:    {bc_val}")
            # Print all OMR/HTR fields
            for k, v in r.items():
                if k.endswith("_omr") or k.endswith("_hw"):
                    field = k.replace("_omr", " (OMR)").replace("_hw", " (HTR)")
                    print(f"    {field:45s} = {v}")
