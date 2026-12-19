import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime

import config
import utils.barcode as bc
import utils.preprocessor as prep
import utils.omr_reader as omr
import utils.htr as htr
import utils.validator as val

import sheets.part1_config as p1_cfg
import sheets.part3_config as p3_cfg

def process_sheet_image(img, filename):
    """
    Core extraction function for a single OpenCV sheet image.
    """
    # 1. Barcode Decoding
    barcode = bc.decode_barcode(img)
    print(f"Decoded Barcode: {barcode}")
    
    # 2. Sheet Classification & Alignment
    sheet_type = None
    aligned = None
    
    # Try Part-III first (requires 4 anchors)
    try:
        aligned = prep.align_sheet_part3(img)
        sheet_type = "PART3"
        print("Classified sheet as PART-III (Evaluation Sheet)")
    except Exception as e_p3:
        # If Part-III fails, try Part-I (requires 3 anchors)
        try:
            aligned = prep.align_sheet_part1(img)
            sheet_type = "PART1"
            print("Classified sheet as PART-I (Candidate Data Sheet)")
        except Exception as e_p1:
            print(f"Classification failed: {e_p1}")
            
    if not sheet_type:
        return {
            "Barcode": barcode,
            "Sheet Type": "Unknown",
            "Validation Status": "FAIL",
            "Validation Warnings": "Could not align sheet anchors",
            "File": filename
        }
        
    # Save the aligned image in debug directory
    debug_aligned_path = os.path.join(config.DEBUG_DIR, f"aligned_{filename}")
    cv2.imwrite(debug_aligned_path, aligned)
    
    data = {
        "Barcode": barcode,
        "Sheet Type": sheet_type,
        "File": filename,
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # 3. Extraction based on sheet type
    if sheet_type == "PART1":
        # Extract OMR grids
        for name, grid in p1_cfg.OMR_GRIDS.items():
            omr_val = omr.read_omr_grid(aligned, grid)
            if name == "enrollment_number" and len(omr_val) == 12:
                # OMR enrollment number has a blank column at index 5 by design.
                # Let's remove the blank column from the final value so it has 11 characters.
                omr_val = omr_val[:5] + omr_val[6:]
            data[f"{name.replace('_', ' ').title()} (OMR)"] = omr_val
            
        # Extract Regular/Ex bubble
        reg_ex = omr.read_regular_ex(aligned, p1_cfg.REGULAR_BUBBLE, p1_cfg.EX_BUBBLE)
        data["Regular/Ex (OMR)"] = reg_ex
        
        # Extract Handwritten boxes
        for name, bbox in p1_cfg.HANDWRITTEN_CROPS.items():
            omr_val = data[f"{name.replace('_', ' ').title()} (OMR)"]
            hw_val = htr.extract_handwritten_text(aligned, bbox, expected_val_from_omr=omr_val, field_name=name)
            data[f"{name.replace('_', ' ').title()} (Handwritten)"] = hw_val
            
        # Run validations
        v_status, v_warnings = val.validate_part1(data)
        data["Part-I Validation Status"] = v_status
        data["Part-I Validation Warnings"] = v_warnings
        
    elif sheet_type == "PART3":
        # Extract OMR grids
        for name, grid in p3_cfg.OMR_GRIDS.items():
            omr_val = omr.read_omr_grid(aligned, grid)
            if name in ["valuer_marks", "head_valuer_marks"]:
                omr_val = omr_val.replace("?", "_")
            data[f"{name.replace('_', ' ').title()} (OMR)"] = omr_val
            
        # Extract Handwritten boxes
        for name, bbox in p3_cfg.HANDWRITTEN_CROPS.items():
            omr_val = data[f"{name.replace('_', ' ').title()} (OMR)"]
            hw_val = htr.extract_handwritten_text(aligned, bbox, expected_val_from_omr=omr_val, field_name=name)
            data[f"{name.replace('_', ' ').title()} (Handwritten)"] = hw_val
            
        # Run validations
        v_status, v_warnings = val.validate_part3(data)
        data["Part-III Validation Status"] = v_status
        data["Part-III Validation Warnings"] = v_warnings
        
    return data

def classify_and_process_sheet(img_path):
    """
    Processes a single path. If PDF, converts each page to image.
    Returns a list of result dictionaries.
    """
    filename = os.path.basename(img_path)
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == ".pdf":
        print(f"\nProcessing PDF file {filename}...")
        results = []
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(img_path)
            for page_num in range(len(doc)):
                print(f"Rendering PDF page {page_num + 1}/{len(doc)}...")
                page = doc.load_page(page_num)
                # 2.0x zoom renders at ~144 DPI, 3.0x renders at ~216 DPI (highly crisp OMR)
                zoom = 2.5
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat)
                
                # Convert pixmap to numpy array
                img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                # Convert color formats for OpenCV
                if pix.n == 4:
                    img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGBA2BGR)
                else:
                    img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
                    
                res = process_sheet_image(img_bgr, f"{os.path.splitext(filename)[0]}_page_{page_num+1}.png")
                results.append(res)
        except Exception as e:
            print(f"Error processing PDF {filename}: {e}")
            results.append({
                "Barcode": None,
                "Sheet Type": "Unknown",
                "Validation Status": "FAIL",
                "Validation Warnings": f"PDF rendering error: {str(e)}",
                "File": filename
            })
        return results
    else:
        print(f"\nProcessing image file {filename}...")
        img = cv2.imread(img_path)
        if img is None:
            return [{"error": f"Failed to read image {filename}", "file": filename}]
        res = process_sheet_image(img, filename)
        return [res]

def process_batch(image_paths):
    """
    Processes a batch of images/PDFs and merges Part-I and Part-III sheets
    sharing the same barcode into consolidated candidate records.
    """
    # Initialize HTR/OCR Engine
    htr.init_ocr()
    
    raw_results = []
    for path in image_paths:
        try:
            res_list = classify_and_process_sheet(path)
            raw_results.extend(res_list)
        except Exception as e:
            print(f"Error processing path {path}: {e}")
            raw_results.append({
                "Barcode": None,
                "Sheet Type": "Unknown",
                "Validation Status": "FAIL",
                "Validation Warnings": f"Pipeline crash: {str(e)}",
                "File": os.path.basename(path)
            })
            
    # Combine Part-I and Part-III data sharing the same Barcode
    # To prevent overwriting when multiple sheets share the same barcode, we find/create
    # records dynamically based on whether the slot for the sheet type is already filled.
    records = {} # Keyed by unique ID
    import uuid
    
    for res in raw_results:
        barcode = res.get("Barcode")
        if not barcode:
            barcode = f"UNKNOWN_{res.get('File')}"
            
        sheet_type = res.get("Sheet Type")
        
        found_key = None
        for r_id, rec in records.items():
            if rec["Barcode"] == barcode:
                if sheet_type == "PART1" and rec["Part-I File"] is None:
                    found_key = r_id
                    break
                elif sheet_type == "PART3" and rec["Part-III File"] is None:
                    found_key = r_id
                    break
                    
        if found_key is None:
            new_id = str(uuid.uuid4())[:8]
            records[new_id] = {
                "Barcode": barcode,
                "Extraction Timestamp": res.get("Timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                # Part-I fields placeholder
                "Branch Code (OMR)": None,
                "Branch Code (Handwritten)": None,
                "Paper Code (OMR)": None,
                "Paper Code (Handwritten)": None,
                "Candidate Enrollment Number (OMR)": None,
                "Candidate Enrollment Number (Handwritten)": None,
                "Regular/Ex (OMR)": None,
                "Part-I Validation Status": "MISSING",
                "Part-I Validation Warnings": "Candidate sheet not scanned",
                "Part-I File": None,
                # Part-III fields placeholder
                "Head Valuer Marks (OMR)": None,
                "Head Valuer Marks (Handwritten)": None,
                "Valuer Marks (OMR)": None,
                "Valuer Marks (Handwritten)": None,
                "Answer Book Sr No (OMR)": None,
                "Answer Book Sr No (Handwritten)": None,
                "Part-III Validation Status": "MISSING",
                "Part-III Validation Warnings": "Evaluation sheet not scanned",
                "Part-III File": None
            }
            found_key = new_id
            
        rec = records[found_key]
        
        if sheet_type == "PART1":
            rec["Part-I File"] = res.get("File")
            rec["Branch Code (OMR)"] = res.get("Branch Code (OMR)")
            rec["Branch Code (Handwritten)"] = res.get("Branch Code (Handwritten)")
            rec["Paper Code (OMR)"] = res.get("Paper Code (OMR)")
            rec["Paper Code (Handwritten)"] = res.get("Paper Code (Handwritten)")
            rec["Candidate Enrollment Number (OMR)"] = res.get("Enrollment Number (OMR)")
            rec["Candidate Enrollment Number (Handwritten)"] = res.get("Enrollment Number (Handwritten)")
            rec["Regular/Ex (OMR)"] = res.get("Regular/Ex (OMR)")
            rec["Part-I Validation Status"] = res.get("Part-I Validation Status")
            rec["Part-I Validation Warnings"] = res.get("Part-I Validation Warnings")
            
        elif sheet_type == "PART3":
            rec["Part-III File"] = res.get("File")
            rec["Head Valuer Marks (OMR)"] = res.get("Head Valuer Marks (OMR)")
            rec["Head Valuer Marks (Handwritten)"] = res.get("Head Valuer Marks (Handwritten)")
            rec["Valuer Marks (OMR)"] = res.get("Valuer Marks (OMR)")
            rec["Valuer Marks (Handwritten)"] = res.get("Valuer Marks (Handwritten)")
            rec["Answer Book Sr No (OMR)"] = res.get("Answer Book Sr No (OMR)")
            rec["Answer Book Sr No (Handwritten)"] = res.get("Answer Book Sr No (Handwritten)")
            rec["Part-III Validation Status"] = res.get("Part-III Validation Status")
            rec["Part-III Validation Warnings"] = res.get("Part-III Validation Warnings")
            
    # Save aggregated student records into a single daily consolidated CSV
    aggregated_records = []
    for r_id, record in records.items():
        # Format OMR, Handwritten, and Barcode fields as Excel-friendly string expressions (e.g. ="018")
        # to ensure Excel does not auto-convert them to numbers and strip leading zeros
        excel_record = {}
        for k, v in record.items():
            if v is not None and (k.endswith(" (OMR)") or k.endswith(" (Handwritten)") or k == "Barcode"):
                excel_record[k] = f'="{v}"'
            else:
                excel_record[k] = v
        aggregated_records.append(excel_record)

    if not aggregated_records:
        return config.OUTPUT_DIR

    df_all = pd.DataFrame(aggregated_records)
    run_date_str = datetime.now().strftime("%d_%m_%Y")
    csv_path = os.path.join(config.OUTPUT_DIR, f"{run_date_str}.csv")
    try:
        df_all.to_csv(csv_path, index=False)
        print(f"Successfully wrote aggregated candidate records to: {csv_path}")
    except PermissionError:
        print(f"\n[ERROR] Permission Denied: Could not write to '{csv_path}'.")
        print(f"Please CLOSE the '{run_date_str}.csv' file if it is open in Excel, then run the script again.")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = os.path.join(config.OUTPUT_DIR, f"{run_date_str}_{timestamp}.csv")
        df_all.to_csv(backup_path, index=False)
        print(f"Backup saved successfully to: {backup_path}")
        csv_path = backup_path

    return csv_path

if __name__ == "__main__":
    import glob
    
    print("=" * 60)
    print("      OMR + HANDWRITTEN OCR EXTRACTION Master Pipeline")
    print("=" * 60)
    
    candidate_images = []
    evaluator_images = []
    
    # Try importing tkinter for native Windows GUI File Picker
    gui_available = False
    try:
        import tkinter as tk
        from tkinter import filedialog
        gui_available = True
    except ImportError:
        pass
        
    use_gui = False
    if gui_available:
        response = input("\nUse native Windows file dialog to select sheets? (Y/n): ").strip().lower()
        if response in ["", "y", "yes"]:
            use_gui = True
            
    file_types = [
        ("All Supported Formats", "*.pdf;*.png;*.jpg;*.jpeg;*.tiff;*.bmp;*.PDF;*.PNG;*.JPG;*.JPEG;*.TIFF;*.BMP"),
        ("PDF Documents (*.pdf)", "*.pdf;*.PDF"),
        ("Image Files (*.png;*.jpg;*.jpeg)", "*.png;*.jpg;*.jpeg;*.PNG;*.JPG;*.JPEG"),
        ("All Files", "*.*")
    ]
    
    if use_gui:
        # Hide the root tkinter window
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        
        # 1. Ask for Candidate Pics/PDFs (Part-I)
        print("\n[PROMPT] Opening Native Dialog: Please select Candidate Sheets (Part-I) [Multi-select supported]...")
        candidates = filedialog.askopenfilenames(
            title="Select Candidate Sheets (Part-I) - Multi-Select",
            filetypes=file_types
        )
        candidate_images = list(candidates)
        print(f"-> Selected {len(candidate_images)} Candidate files.")
        
        # 2. Ask for Evaluator Pics/PDFs (Part-III)
        print("\n[PROMPT] Opening Native Dialog: Please select Evaluator Sheets (Part-III) [Multi-select supported]...")
        evaluators = filedialog.askopenfilenames(
            title="Select Evaluator Sheets (Part-III) - Multi-Select",
            filetypes=file_types
        )
        evaluator_images = list(evaluators)
        print(f"-> Selected {len(evaluator_images)} Evaluator files.")
        
        root.destroy()
        
    else:
        # Command-Line Fallback
        print("\n--- CLI Manual Entry Fallback ---")
        print("Please enter absolute file paths separated by commas, or drag-and-drop files here.")
        
        # 1. Ask for Candidate Sheets (Part-I)
        candidates_input = input("\nEnter Candidate Sheets (Part-I) paths (comma-separated): ").strip()
        if candidates_input:
            candidate_images = [p.strip().replace('"', '').replace("'", "") for p in candidates_input.split(",") if p.strip()]
            
        # 2. Ask for Evaluator Sheets (Part-III)
        evaluators_input = input("Enter Evaluator Sheets (Part-III) paths (comma-separated): ").strip()
        if evaluators_input:
            evaluator_images = [p.strip().replace('"', '').replace("'", "") for p in evaluators_input.split(",") if p.strip()]
            
    # Combine selected files for processing
    all_selected = candidate_images + evaluator_images
    
    if all_selected:
        print("\n" + "=" * 50)
        print(f"Starting Batch Processing of {len(all_selected)} Selected Files...")
        print("=" * 50)
        process_batch(all_selected)
    else:
        print("\nNo files selected. Running pipeline on simulated mock sheets in 'debug/'...")
        mock_images = [
            os.path.join(config.DEBUG_DIR, "filled_part1.png"),
            os.path.join(config.DEBUG_DIR, "filled_part3.png")
        ]
        if not os.path.exists(mock_images[0]) or not os.path.exists(mock_images[1]):
            from simulate_marking import simulate_filled_sheets
            simulate_filled_sheets()
        process_batch(mock_images)
