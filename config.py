import os

# Base paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
DEBUG_DIR = os.path.join(PROJECT_DIR, "debug")

# Standard Canvas Sizes (warped templates)
PART1_CANVAS_SIZE = (1000, 584)  # Width, Height
PART3_CANVAS_SIZE = (1000, 420)  # Width, Height

# Target directories creation
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR, exist_ok=True)

# OMR Configurations
BUBBLE_RADIUS = 5
FILL_THRESHOLD = 140  # Mean grayscale value below this is classified as marked

# Character sets
ALPHA_CHARS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 'V']
NUMERIC_CHARS = [str(i) for i in range(10)]
