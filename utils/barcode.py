import cv2
try:
    from pyzbar import pyzbar
except ImportError:
    pyzbar = None

def decode_barcode(image):
    """
    Decodes 1D/2D barcodes in the given OpenCV image using pyzbar.
    Attempts multiple image preprocessing strategies on failure.
    """
    if pyzbar is None:
        print("Warning: pyzbar library is not available. Skipping barcode decoding.")
        return None

    if image is None:
        return None

    # Strategy 1: Grayscale direct decode
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    barcodes = pyzbar.decode(gray)
    if barcodes:
        return barcodes[0].data.decode('utf-8').strip()

    # Strategy 2: Upsample image (2x) to make small barcodes more readable
    h, w = gray.shape
    resized = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    barcodes = pyzbar.decode(resized)
    if barcodes:
        return barcodes[0].data.decode('utf-8').strip()

    # Strategy 3: Apply thresholding (Otsu binarization)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    barcodes = pyzbar.decode(thresh)
    if barcodes:
        return barcodes[0].data.decode('utf-8').strip()

    # Strategy 4: Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    barcodes = pyzbar.decode(enhanced)
    if barcodes:
        return barcodes[0].data.decode('utf-8').strip()

    return None
