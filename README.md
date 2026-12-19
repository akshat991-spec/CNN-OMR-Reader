# Alphanumeric OMR & HTR Consolidated Extraction Pipeline

A production-grade, anchor-aligned processing system for scanning and validating educational sheets. It reads both optical mark recognition (OMR) bubble grids and handwritten character boxes (HTR) from scanned candidate and evaluator pages, decodes barcode keys, performs cross-validation, and logs audit warnings.

---

## 🛠️ System Architecture

The pipeline processes documents in five main stages:

```mermaid
graph TD
    A[Input Scans: PDF/Images] --> B[Barcode Decoder]
    A --> C[Anchor Finder & Perspective Alignment]
    C --> D[Sheet Classifier: Part-I or Part-III]
    D --> E[OMR Grid Digit Evaluator]
    D --> F[HTR Handwritten Box Segmenter]
    F --> G[Keras CNN / Tesseract Alphanumeric Predictor]
    E --> H[Cross Validation & Audit Engine]
    G --> H
    H --> I[Consolidated CSV Aggregator]
    I --> J[Daily CSV Report output/DD_MM_YYYY.csv]
```

1. **Barcode Decoding:** Decodes the unique identifier (e.g. Code-128 or PDF-417 barcodes) to index candidate records.
2. **Perspective Alignment:** Locates visual square anchors to correct scan distortions, skew, and rotation using Homography/Affine transforms.
3. **OMR Grid Reading:** Evaluates grid bubble shading column-by-column. It resolves double-shading conflicts by choosing the darkest marks and marks unshaded bubbles as unresolved (`?`).
4. **HTR Character Extraction:** Slices the handwritten text fields into single character segments, preprocesses them to eliminate gridlines (red-channel dropout), and runs character classification.
5. **Cross-Validation & Audit:** Cross-checks OMR vs. HTR readings. It applies alphanumeric systematic handwriting corrections (e.g., correcting letter `S` to digit `5` on mark fields), flags mismatches, and outputs audit warnings.

---

## 📂 Project Directory Structure

Here is a breakdown of the key files in this project:

- 📑 **Core Configuration & Entrypoints**
  - [config.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/config.py): Base layout options, bubble dimensions, threshold coefficients, and directories.
  - [main.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/main.py): Master execution script offering a GUI file picker (Tkinter) and a command-line fallback.
  - [unified_pipeline.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/unified_pipeline.py): Standalone, self-contained batch PDF orchestration script.

- ⚙️ **Modular Utilities ([utils/](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/utils))**
  - [preprocessor.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/utils/preprocessor.py): Computes homography matrices, warp perspectives, and aligns/splits combined sheets.
  - [barcode.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/utils/barcode.py): Wrapper for barcode detection using `pyzbar`.
  - [omr_reader.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/utils/omr_reader.py): Bubble intensity metrics extraction.
  - [htr.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/utils/htr.py): Lazy-loaded multi-backend character classifier (tf.keras CNN / Tesseract Fallback / PaddleOCR / EasyOCR).
  - [validator.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/utils/validator.py): Business rule validations for enrollment numbers and marks.

- 📐 **Sheet Templates ([sheets/](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/sheets))**
  - [part1_config.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/sheets/part1_config.py): OMR and HTR layout coordinates for Candidate Data Sheets (Part-I).
  - [part3_config.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/sheets/part3_config.py): OMR and HTR layout coordinates for Evaluator Marks Sheets (Part-III).

- 🧪 **Testing & Simulation Tools**
  - [simulate_marking.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/simulate_marking.py): Draws mock student markings and handwriting onto templates for test runs.
  - [split_pdf_helper.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/split_pdf_helper.py): Splits combined scanner pages into aligned top/bottom parts.
  - [test_omr_sample.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/test_omr_sample.py): Detailed accuracy test comparing dedicated scanning vs phone-scanned PDF images.

---

## ⚡ Setup & Installation

### 1. Prerequisites
- **Python 3.8+**
- **Tesseract OCR Engine:** If using Tesseract as a fallback HTR backend:
  - Windows: Download and install the binary from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki).
  - Ensure the installation path matches `C:\Program Files\Tesseract-OCR\tesseract.exe` or update it in [utils/htr.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/utils/htr.py#L12).

### 2. Python Packages
Install the required packages using the requirements file:
```bash
pip install -r requirements.txt
```

---

## 🚀 Execution & Usage

### Running the Interactive Pipeline
Run the main entrypoint:
```bash
python main.py
```
- **GUI Mode:** If Tkinter is available, a native file dialog will prompt you to select the Candidate Sheets (Part-I) followed by the Evaluator Sheets (Part-III).
- **CLI Mode:** If GUI is disabled or rejected, provide paths via comma-separated CLI inputs.
- **Simulation Fallback:** If no files are selected, the pipeline automatically calls [simulate_marking.py](file:///c:/Users/aksha/OneDrive/Desktop/Project-2/simulate_marking.py) to generate mock sheets and runs processing against them.

### Running the Non-Interactive Unified Pipeline
To process all PDF files in the `input/` folder in a single batch command:
```bash
python unified_pipeline.py
```

### Running split & comparison helpers
- To split combined scanned PDFs:
  ```bash
  python split_pdf_helper.py
  ```
- To test the OCR classification accuracy:
  ```bash
  python test_omr_sample.py
  ```

---

## 📊 Consolidated Output format

Instead of creating a file per student, all results from a run are consolidated into a daily CSV file named after the execution date:
`output/DD_MM_YYYY.csv` (e.g., `output/03_06_2026.csv`).

### File Locking Fail-Safe
If the consolidated CSV file is currently open in Excel (causing a write lock), the system will output a warning and write to a backup timestamped filename:
`output/DD_MM_YYYY_YYYYMMDD_HHMMSS.csv` (e.g., `output/03_06_2026_20260603_140000.csv`).
