from config import ALPHA_CHARS

# Reference Anchor points for alignment (TR, BL, BR)
ANCHOR_REF_TR = [977, 101]
ANCHOR_REF_BL = [423, 457]
ANCHOR_REF_BR = [972, 465]

# OMR Bubble Grid Configurations
OMR_GRIDS = {
    "branch_code": {
        "columns": [527, 548, 568],
        "start_y": 116.5,
        "dy": 21.4,
        "column_types": ["alpha", "numeric", "numeric"],
        "rows_alpha": 20,
        "rows_numeric": 10
    },
    "paper_code": {
        "columns": [609, 629, 649, 669],
        "start_y": 117.5,
        "dy": 21.5,
        "column_types": ["numeric", "numeric", "numeric", "numeric"],
        "rows_numeric": 10
    },
    "enrollment_number": {
        "columns": [710, 730, 751, 771, 791, 811, 831, 852, 873, 893, 913, 933],
        "start_y": 119.5,
        "dy": 21.5,
        "column_types": ["numeric", "numeric", "numeric", "numeric", "numeric", "numeric", "alpha", 
                         "numeric", "numeric", "numeric", "numeric", "numeric"],
        "rows_alpha": 20,
        "rows_numeric": 10
    }
}

# Regular / Ex bubble coordinates
REGULAR_BUBBLE = (364, 181)
EX_BUBBLE = (446, 182)

# Handwritten box crops (x, y, w, h, num_chars) on aligned sheet
HANDWRITTEN_CROPS = {
    "branch_code": (516, 75, 60, 25, 3),
    "paper_code": (598, 75, 80, 25, 4),
    "enrollment_number": (700, 75, 260, 25, 11)
}

