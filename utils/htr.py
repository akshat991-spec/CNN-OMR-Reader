import cv2
import numpy as np
import os

# ── Lazy-loaded OCR backend globals ──────────────────────────────────────────
_keras_model = None         # Primary: Keras CNN
_easyocr_reader = None
_paddle_ocr = None
_tesseract_available = False

# Path to Tesseract executable on Windows (standard install location)
_TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Keras model path (relative to this file)
_KERAS_MODEL_PATH = os.path.join(os.path.dirname(__file__), "htr_char_classifier.keras")

# 36 output classes: 0–9 then A–Z
_KERAS_CLASSES = [str(i) for i in range(10)] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

_DIGIT_CORRECTIONS = {
    'O': '0', 'Q': '0', 'U': '0', 'D': '0',
    'I': '1', 'L': '1', 'H': '1',
    'Z': '2', 'T': '2',
    'S': '5',
    'G': '6',
    'B': '8', 'W': '8',
}

_DIGIT_ONLY_FIELDS = {
    "paper_code", "valuer_marks", "head_valuer_marks",
    "answer_book_sr_no", "semester", "year"
}


def _apply_field_rules(text: str, field_name) -> str:
    """For digit-only fields, correct confusable letter predictions."""
    if field_name and field_name.lower() in _DIGIT_ONLY_FIELDS:
        return "".join(_DIGIT_CORRECTIONS.get(c, c) for c in text)
    return text


# ── Keras CNN preprocessing ──────────────────────────────────────────────────

def _preprocess_cell_for_keras(cell_bgr_or_gray) -> np.ndarray:
    """
    Prepares a single character cell image for the Keras CNN:
      1. Convert to grayscale if needed.
      2. Red-channel dropout (removes pink gridlines) — uses blue channel
         which is least affected by the red/pink grid tint.
      3. Otsu binarize → white background, black text.
      4. Resize to 32×32 (model's expected input).
      5. Invert so text is white on black (standard CNN convention).
      6. Normalize to [0, 1] and expand dims to (1, 32, 32, 1).
    """
    # Grayscale extraction: use blue channel (index 0) to suppress pink grid
    if len(cell_bgr_or_gray.shape) == 3:
        gray = cell_bgr_or_gray[:, :, 0]  # Blue channel
    else:
        gray = cell_bgr_or_gray

    # Binarize
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure white background (text should be dark)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)

    # Resize to model input size
    resized = cv2.resize(binary, (32, 32), interpolation=cv2.INTER_AREA)

    # Invert: CNN expects white strokes on black background
    inverted = cv2.bitwise_not(resized)

    # Normalize and reshape to (1, 32, 32, 1)
    normalized = inverted.astype(np.float32) / 255.0
    return normalized.reshape(1, 32, 32, 1)


def _preprocess_full_crop(crop_bgr, scale: int = 4):
    """
    Preprocesses the FULL field crop globally for cell slicing:
      1. Red-channel dropout (removes pink gridlines).
      2. Upscale by `scale` (default 4x) with INTER_CUBIC.
      3. Otsu binarization on the full crop — global threshold preserves
         thin digits like '1' that would be lost in per-cell binarization.
      4. Ensure white background / black text.
    Returns the full binarized upscaled image.
    """
    gray = crop_bgr[:, :, 2] if len(crop_bgr.shape) == 3 else crop_bgr
    h, w = gray.shape
    big = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ensure white background (most pixels should be white = background)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)
    return binary


def _preprocess_single_cell(cell_gray, scale: int = 8):
    """
    Preprocesses a single character cell for Tesseract (psm 10):
      1. Upscale 8x with INTER_CUBIC.
      2. Otsu binarization → white bg, black text.
      3. Add generous padding for Tesseract context.
    """
    h, w = cell_gray.shape
    big = cv2.resize(cell_gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    # Otsu binarization
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure white background (Tesseract psm 10 expects black text on white)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)

    # Generous padding — Tesseract needs context around isolated characters
    padded = cv2.copyMakeBorder(binary, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    return padded


# ── Keras CNN field readers ───────────────────────────────────────────────────

def _keras_read_char_by_char(aligned_image, bbox, num_chars: int, is_digit_field: bool) -> str:
    """
    Splits the field crop into `num_chars` cells and classifies each with the
    Keras CNN.  Returns the concatenated predictions (e.g. "018").

    For digit-only fields, restricts the argmax search to class indices 0–9.
    bbox may be a 4-tuple (x, y, w, h) or a 5-tuple (x, y, w, h, num_chars);
    only the first 4 elements are used here.
    """
    global _keras_model
    x, y, w, h = bbox[:4]
    crop = aligned_image[y:y+h, x:x+w]

    # Global binarization at 4x scale (preserves thin strokes like '1')
    binary_full = _preprocess_full_crop(crop, scale=4)
    bh, bw = binary_full.shape
    scaled_cell_w = bw // num_chars

    # Indices for digit-only restriction (classes 0–9 are indices 0–9)
    digit_indices = list(range(10))

    digits = []
    for i in range(num_chars):
        x1 = i * scaled_cell_w + 3        # Shave 3px to remove grid line remnants
        x2 = (i + 1) * scaled_cell_w - 3
        cell_binary = binary_full[:, x1:x2]

        tensor = _preprocess_cell_for_keras(cell_binary)
        probs = _keras_model.predict(tensor, verbose=0)[0]  # shape: (36,)

        if is_digit_field:
            # Restrict to digit classes only
            best_idx = max(digit_indices, key=lambda idx: probs[idx])
        else:
            best_idx = int(np.argmax(probs))

        char = _KERAS_CLASSES[best_idx]
        digits.append(char)

    return "".join(digits)


def _keras_read_word(aligned_image, bbox, is_digit_field: bool) -> str:
    """
    Reads the full field crop as a single character (for short single-char
    fields) or falls back to word-level heuristics by reading all cols.

    For fields without a known char count, reads the whole crop as one unit
    and returns the top-1 prediction.
    bbox may be a 4-tuple (x, y, w, h) or a 5-tuple (x, y, w, h, num_chars);
    only the first 4 elements are used here.
    """
    global _keras_model
    x, y, w, h = bbox[:4]
    crop = aligned_image[y:y+h, x:x+w]

    tensor = _preprocess_cell_for_keras(crop)
    probs = _keras_model.predict(tensor, verbose=0)[0]

    digit_indices = list(range(10))
    if is_digit_field:
        best_idx = max(digit_indices, key=lambda idx: probs[idx])
    else:
        best_idx = int(np.argmax(probs))

    return _KERAS_CLASSES[best_idx]


# ── Tesseract field readers (fallback) ────────────────────────────────────────

def _read_field_char_by_char(aligned_image, bbox, num_chars: int):
    """
    Splits the field crop into individual character cells (one per column)
    and reads each cell independently, trying multiple Tesseract PSM modes.

    Key: binarizes the FULL crop globally first (global Otsu preserves thin
    digits like '1'), then splits cells from the binary image.
    This avoids grid separator lines being misread as extra digits.
    bbox may be a 4-tuple (x, y, w, h) or a 5-tuple (x, y, w, h, num_chars);
    only the first 4 elements are used here.
    """
    import pytesseract  # type: ignore

    x, y, w, h = bbox[:4]
    crop = aligned_image[y:y+h, x:x+w]

    # Step 1: Global binarization on the full crop (scale=4 for good resolution)
    binary_full = _preprocess_full_crop(crop, scale=4)
    bh, bw = binary_full.shape
    scaled_cell_w = bw // num_chars

    digits = []
    psm_configs = [
        "--psm 10 --oem 3 -c tessedit_char_whitelist=0123456789",
        "--psm 8  --oem 3 -c tessedit_char_whitelist=0123456789",
        "--psm 13 --oem 3 -c tessedit_char_whitelist=0123456789",
        "--psm 6  --oem 3 -c tessedit_char_whitelist=0123456789",
    ]

    for i in range(num_chars):
        # Shave 3px each side at scaled resolution (removes grid line remnants)
        x1 = i * scaled_cell_w + 3
        x2 = (i + 1) * scaled_cell_w - 3
        cell_binary = binary_full[:, x1:x2]

        # Further upscale the already-binary cell for Tesseract
        ch, cw = cell_binary.shape
        cell_big = cv2.resize(cell_binary, (cw * 2, ch * 2), interpolation=cv2.INTER_NEAREST)

        # Pad generously
        padded = cv2.copyMakeBorder(cell_big, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)

        digit = ""
        for cfg in psm_configs:
            raw = pytesseract.image_to_string(padded, config=cfg).strip()
            candidate = "".join(c for c in raw if c.isalnum())
            if candidate:
                digit = candidate[0]  # Take only first char (single-cell crop)
                break

        digits.append(digit if digit else "?")

    return "".join(digits)


def _read_field_word(aligned_image, bbox, is_digit_field: bool):
    """
    Reads the entire field crop as a single word (psm 7) — used for
    alphanumeric fields like enrollment number, branch code.
    Uses 4x upscale + Otsu binarization.
    bbox may be a 4-tuple (x, y, w, h) or a 5-tuple (x, y, w, h, num_chars);
    only the first 4 elements are used here.
    """
    import pytesseract  # type: ignore

    x, y, w, h = bbox[:4]
    crop = aligned_image[y:y+h, x:x+w]
    gray = crop[:, :, 2] if len(crop.shape) == 3 else crop

    big = cv2.resize(gray, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)
    padded = cv2.copyMakeBorder(binary, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

    if is_digit_field:
        cfg = "--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789"
    else:
        cfg = "--psm 7 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    raw = pytesseract.image_to_string(padded, config=cfg).strip()
    return "".join(c for c in raw if c.isalnum()).upper()


# ── Initialization ────────────────────────────────────────────────────────────

def init_ocr():
    """
    Initializes the OCR backend in priority order:
      1. Keras CNN  — primary (self-contained, trained on OMR character cells)
      2. Tesseract  — fallback (good for clean digit crops)
      3. PaddleOCR  — fallback
      4. EasyOCR    — fallback
      5. OMR-assisted fallback (returns OMR bubble value when no ML available)
    """
    global _keras_model, _easyocr_reader, _paddle_ocr, _tesseract_available

    # 1. Try Keras CNN (Primary)
    try:
        import tensorflow as tf  # type: ignore
        if os.path.exists(_KERAS_MODEL_PATH):
            _keras_model = tf.keras.models.load_model(_KERAS_MODEL_PATH)
            # Warm-up inference to avoid first-call latency
            dummy = np.zeros((1, 32, 32, 1), dtype=np.float32)
            _keras_model.predict(dummy, verbose=0)
            print(f"[htr] Initialized Keras CNN (primary). Model: {os.path.basename(_KERAS_MODEL_PATH)}")
            return "keras"
        else:
            print(f"[htr] Keras model not found at: {_KERAS_MODEL_PATH}")
    except Exception as e:
        print(f"[htr] Keras CNN not available: {e}")

    # 2. Try Tesseract (Fallback)
    try:
        import pytesseract  # type: ignore

        # Point to the Windows install path
        if os.path.exists(_TESSERACT_CMD):
            pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD

        # Quick smoke-test
        test_img = np.full((50, 100), 255, dtype=np.uint8)
        pytesseract.image_to_string(test_img, config="--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789")
        _tesseract_available = True
        print("[htr] Keras unavailable — falling back to Tesseract OCR.")
        return "tesseract"
    except Exception as e:
        print(f"[htr] Tesseract not available: {e}")

    # 3. Try PaddleOCR
    try:
        from paddleocr import PaddleOCR  # type: ignore
        _paddle_ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        print("[htr] Keras/Tesseract unavailable — falling back to PaddleOCR.")
        return "paddleocr"
    except ImportError:
        pass

    # 4. Try EasyOCR
    try:
        import easyocr  # type: ignore
        _easyocr_reader = easyocr.Reader(['en'], gpu=False)
        print("[htr] Keras/Tesseract/Paddle unavailable — falling back to EasyOCR.")
        return "easyocr"
    except ImportError:
        pass

    print("[htr] Warning: No ML engine available. OMR-assisted fallback mode enabled.")
    return "fallback"


# ── Public API ────────────────────────────────────────────────────────────────

def extract_handwritten_text(aligned_image, bbox, expected_val_from_omr=None, field_name=None):
    """
    Crops the Region of Interest and extracts handwritten characters.

    bbox can be a 4-tuple (x, y, w, h) or a 5-tuple (x, y, w, h, num_chars).
    When a 5-tuple is supplied, the embedded num_chars takes priority over the
    length derived from expected_val_from_omr — this is the case for Part-I
    fields defined in part1_config.py.

    Backend priority:
      1. Keras CNN  — char-by-char classification (primary).
      2. Tesseract  — char-by-char (psm 10) for digit fields,
                      word mode (psm 7) for alphanumeric fields.
      3. PaddleOCR  — 2x upscale + red-channel dropout.
      4. EasyOCR    — same preprocessing as PaddleOCR.
      5. OMR-assisted fallback — returns OMR bubble value unchanged.
    """
    global _keras_model, _easyocr_reader, _paddle_ocr, _tesseract_available

    is_digit_field = field_name and field_name.lower() in _DIGIT_ONLY_FIELDS

    # Extract num_chars from bbox 5-tuple if present; otherwise derive from OMR
    if len(bbox) == 5:
        explicit_num_chars = bbox[4]
    else:
        explicit_num_chars = None

    # ── 1. Keras CNN (Primary) ───────────────────────────────────────────────
    if _keras_model is not None:
        try:
            # Prefer explicit num_chars from config, then OMR-derived length
            if explicit_num_chars is not None:
                num_chars = explicit_num_chars
                result = _keras_read_char_by_char(aligned_image, bbox, num_chars, is_digit_field)
            elif expected_val_from_omr:
                num_chars = len(expected_val_from_omr.replace("?", "0"))
                result = _keras_read_char_by_char(aligned_image, bbox, num_chars, is_digit_field)
            else:
                # No known length: read whole crop as a single unit
                result = _keras_read_word(aligned_image, bbox, is_digit_field)

            clean = _apply_field_rules(result, field_name)
            if clean:
                return clean

        except Exception as e:
            print(f"[htr] Keras CNN inference error: {e}")

    # ── 2. Tesseract (Fallback) ──────────────────────────────────────────────
    if _tesseract_available:
        try:
            if is_digit_field and expected_val_from_omr:
                num_chars = len(expected_val_from_omr.replace("?", "0"))
                result = _read_field_char_by_char(aligned_image, bbox, num_chars)
            elif is_digit_field:
                result = _read_field_word(aligned_image, bbox, is_digit_field=True)
            else:
                result = _read_field_word(aligned_image, bbox, is_digit_field=False)

            clean = _apply_field_rules(result, field_name)

            # For digit fields: return char-by-char result directly even with '?'
            # (separator lines always pollute full-crop reads, e.g. 018 → 0118)
            if clean:
                return clean

        except Exception as e:
            print(f"[htr] Tesseract inference error: {e}")

    # ── 3. PaddleOCR fallback ────────────────────────────────────────────────
    if _paddle_ocr is not None:
        try:
            x, y, w, h = bbox[:4]
            crop = aligned_image[y:y+h, x:x+w]
            gray = crop[:, :, 2] if len(crop.shape) == 3 else crop
            gray_3ch = cv2.merge([gray, gray, gray])
            resized = cv2.resize(gray_3ch, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

            result = _paddle_ocr.ocr(resized, cls=True)
            if result and result[0]:
                text = "".join([line[1][0] for line in result[0]]).strip()
                clean_text = "".join([c for c in text if c.isalnum()]).upper()
                if clean_text:
                    return _apply_field_rules(clean_text, field_name)
        except Exception as e:
            print(f"[htr] PaddleOCR inference error: {e}")

    # ── 4. EasyOCR fallback ──────────────────────────────────────────────────
    if _easyocr_reader is not None:
        try:
            x, y, w, h = bbox[:4]
            crop = aligned_image[y:y+h, x:x+w]
            gray = crop[:, :, 2] if len(crop.shape) == 3 else crop
            gray_3ch = cv2.merge([gray, gray, gray])
            resized = cv2.resize(gray_3ch, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

            result = _easyocr_reader.readtext(resized)
            if result:
                text = "".join([res[1] for res in result]).strip()
                clean_text = "".join([c for c in text if c.isalnum()]).upper()
                if clean_text:
                    return _apply_field_rules(clean_text, field_name)
        except Exception as e:
            print(f"[htr] EasyOCR inference error: {e}")

    # ── 5. OMR-Assisted Fallback (No ML Engine) ──────────────────────────────
    if expected_val_from_omr is not None:
        simulated = expected_val_from_omr.replace("?", "").replace("X", "").replace("_", "")

        if field_name in ["valuer_marks", "head_valuer_marks"]:
            simulated = simulated.rjust(3, "_")

        return simulated

    return "OCR_FALLBACK"