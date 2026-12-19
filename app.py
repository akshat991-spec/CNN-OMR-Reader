"""
OMR-CNN Reader — OMR + HTR Extraction Web Interface
Flask backend wrapping the existing pipeline.

Endpoints
─────────
POST /api/process/sheet1       → run pipeline on Sheet Set 1 files only
POST /api/process/sheet2       → run pipeline on Sheet Set 2 files only
POST /api/merge                → merge two job CSVs by Barcode into one
GET  /api/status/<job_id>      → poll job progress
GET  /api/download/<job_id>    → download the job's CSV output
"""
import os
import sys
import uuid
import shutil
import threading
import traceback
from datetime import datetime

import pandas as pd
from flask import Flask, request, jsonify, send_from_directory, send_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from main import process_batch

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder="static", static_url_path="/static")

UPLOAD_DIR = os.path.join(config.PROJECT_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(config.OUTPUT_DIR, exist_ok=True)

# In-memory job store  {job_id: {...}}
jobs: dict = {}

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


def _allowed(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS


def _make_job(job_type: str, total_files: int) -> tuple[str, dict]:
    job_id = str(uuid.uuid4())[:8]
    job = {
        "status": "queued",
        "progress": 0,
        "message": "Job queued — waiting to start…",
        "type": job_type,
        "total_files": total_files,
        "csv_path": None,
        "error": None,
        "started_at": datetime.now().isoformat(),
    }
    jobs[job_id] = job
    return job_id, job


def _save_uploads(files, job_dir: str) -> list[str]:
    saved = []
    for f in files:
        if f and f.filename and _allowed(f.filename):
            safe = f"{uuid.uuid4().hex[:6]}_{f.filename}"
            path = os.path.join(job_dir, safe)
            f.save(path)
            saved.append(path)
    return saved


# ---------------------------------------------------------------------------
# Routes — Pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ---------------------------------------------------------------------------
# Routes — Individual Processing
# ---------------------------------------------------------------------------
@app.route("/api/process/sheet1", methods=["POST"])
def process_sheet1():
    files = request.files.getlist("sheet1[]")
    if not files:
        return jsonify({"error": "No Sheet Set 1 files uploaded"}), 400

    job_id, _ = _make_job("sheet1", len(files))
    job_dir = os.path.join(UPLOAD_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    saved = _save_uploads(files, job_dir)

    if not saved:
        shutil.rmtree(job_dir, ignore_errors=True)
        del jobs[job_id]
        return jsonify({"error": "No valid files received"}), 400

    t = threading.Thread(
        target=_run_pipeline,
        args=(job_id, saved, job_dir, "sheet1"),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job_id}), 202


@app.route("/api/process/sheet2", methods=["POST"])
def process_sheet2():
    files = request.files.getlist("sheet2[]")
    if not files:
        return jsonify({"error": "No Sheet Set 2 files uploaded"}), 400

    job_id, _ = _make_job("sheet2", len(files))
    job_dir = os.path.join(UPLOAD_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    saved = _save_uploads(files, job_dir)

    if not saved:
        shutil.rmtree(job_dir, ignore_errors=True)
        del jobs[job_id]
        return jsonify({"error": "No valid files received"}), 400

    t = threading.Thread(
        target=_run_pipeline,
        args=(job_id, saved, job_dir, "sheet2"),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job_id}), 202


# ---------------------------------------------------------------------------
# Routes — Merge
# ---------------------------------------------------------------------------
@app.route("/api/merge", methods=["POST"])
def merge():
    body = request.get_json(silent=True) or {}
    cand_id = body.get("sheet1_job_id")
    eval_id = body.get("sheet2_job_id")

    if not cand_id or not eval_id:
        return jsonify({"error": "sheet1_job_id and sheet2_job_id required"}), 400

    cand_job = jobs.get(cand_id)
    eval_job = jobs.get(eval_id)

    if not cand_job or not eval_job:
        return jsonify({"error": "One or both jobs not found"}), 404

    if cand_job["status"] != "completed" or eval_job["status"] != "completed":
        return jsonify({"error": "Both jobs must be completed before merging"}), 400

    job_id, _ = _make_job("merged", 0)

    t = threading.Thread(
        target=_merge_worker,
        args=(job_id, cand_id, eval_id),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job_id}), 202


# ---------------------------------------------------------------------------
# Routes — Status & Download
# ---------------------------------------------------------------------------
@app.route("/api/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/download/<job_id>")
def download(job_id):
    job = jobs.get(job_id)
    if not job or not job.get("csv_path"):
        return jsonify({"error": "Results not available"}), 404

    csv_path = job["csv_path"]
    if not os.path.isfile(csv_path):
        return jsonify({"error": "CSV file missing on disk"}), 404

    base = os.path.basename(csv_path)
    if not base.lower().endswith(".csv"):
        base += ".csv"

    return send_file(
        csv_path,
        as_attachment=True,
        download_name=base,
        mimetype="text/csv",
    )


# ---------------------------------------------------------------------------
# Background Workers
# ---------------------------------------------------------------------------
def _run_pipeline(job_id: str, file_paths: list, job_dir: str, job_type: str):
    """Runs the extraction pipeline for a set of files (sheet1 or sheet2)."""
    job = jobs[job_id]
    try:
        job["status"] = "processing"
        job["progress"] = 10
        job["message"] = "Initialising OCR engine…"

        csv_path = process_batch(file_paths)

        # Column sets for each sheet type
        COMMON_COLS = ["Barcode", "Extraction Timestamp"]

        PART1_COLS = [
            "Branch Code (OMR)", "Branch Code (Handwritten)",
            "Paper Code (OMR)", "Paper Code (Handwritten)",
            "Candidate Enrollment Number (OMR)", "Candidate Enrollment Number (Handwritten)",
            "Regular/Ex (OMR)",
            "Part-I Validation Status", "Part-I Validation Warnings", "Part-I File",
        ]

        PART3_COLS = [
            "Head Valuer Marks (OMR)", "Head Valuer Marks (Handwritten)",
            "Valuer Marks (OMR)", "Valuer Marks (Handwritten)",
            "Answer Book Sr No (OMR)", "Answer Book Sr No (Handwritten)",
            "Part-III Validation Status", "Part-III Validation Warnings", "Part-III File",
        ]

        # Load the full CSV and keep only the relevant columns
        df = pd.read_csv(csv_path, dtype=str)

        if job_type == "sheet1":
            keep = COMMON_COLS + PART1_COLS
        elif job_type == "sheet2":
            keep = COMMON_COLS + PART3_COLS
        else:
            keep = list(df.columns)   # "all" — keep everything

        # Only select columns that actually exist in the output
        keep = [c for c in keep if c in df.columns]
        df = df[keep]

        # Save to a unique filename so runs don't overwrite each other
        ts = datetime.now().strftime("%H%M%S")
        date_str = datetime.now().strftime("%d_%m_%Y")
        unique_name = f"{date_str}_{job_type}_{ts}.csv"
        unique_path = os.path.join(config.OUTPUT_DIR, unique_name)
        df.to_csv(unique_path, index=False)

        job["status"] = "completed"
        job["progress"] = 100
        job["message"] = f"{job_type.title()} CSV ready for download."
        job["csv_path"] = unique_path

    except Exception as exc:
        job["status"] = "failed"
        job["progress"] = 0
        job["message"] = f"Pipeline error: {str(exc)}"
        job["error"] = traceback.format_exc()
        print(f"[Pipeline Error] {traceback.format_exc()}", file=sys.stderr)
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


def _merge_worker(job_id: str, cand_job_id: str, eval_job_id: str):
    """Reads two completed CSVs and merges them by Barcode."""
    job = jobs[job_id]
    try:
        job["status"] = "processing"
        job["progress"] = 20
        job["message"] = "Loading individual CSVs…"

        cand_csv = jobs[cand_job_id]["csv_path"]
        eval_csv = jobs[eval_job_id]["csv_path"]

        df_c = pd.read_csv(cand_csv, dtype=str).fillna("")
        df_e = pd.read_csv(eval_csv, dtype=str).fillna("")

        job["progress"] = 50
        job["message"] = "Merging by Barcode…"

        # Part-I columns come from the candidate CSV
        PART1_KEYS = ("Branch Code", "Paper Code", "Candidate Enrollment",
                      "Regular/Ex", "Part-I")
        # Part-III columns come from the evaluator CSV
        PART3_KEYS = ("Head Valuer", "Valuer Marks", "Answer Book", "Part-III")

        cand_cols = ["Barcode", "Extraction Timestamp"] + [
            c for c in df_c.columns
            if any(k in c for k in PART1_KEYS)
        ]
        eval_cols = ["Barcode"] + [
            c for c in df_e.columns
            if any(k in c for k in PART3_KEYS)
        ]

        df_c_slim = df_c[[c for c in cand_cols if c in df_c.columns]]
        df_e_slim = df_e[[c for c in eval_cols if c in df_e.columns]]

        merged = pd.merge(df_c_slim, df_e_slim, on="Barcode", how="outer")
        merged = merged.sort_values("Barcode").reset_index(drop=True)

        date_str = datetime.now().strftime("%d_%m_%Y")
        ts = datetime.now().strftime("%H%M%S")
        out_path = os.path.join(config.OUTPUT_DIR, f"{date_str}_merged_{ts}.csv")
        merged.to_csv(out_path, index=False)

        job["status"] = "completed"
        job["progress"] = 100
        job["message"] = f"Merged {len(merged)} record(s) across {len(merged.columns)} columns."
        job["csv_path"] = out_path
        job["total_records"] = len(merged)

    except Exception as exc:
        job["status"] = "failed"
        job["progress"] = 0
        job["message"] = f"Merge failed: {str(exc)}"
        job["error"] = traceback.format_exc()
        print(f"[Merge Error] {traceback.format_exc()}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("   OMR-CNN Reader — OMR + HTR Extraction Web Interface")
    print("   http://localhost:5001")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5001, debug=True)
