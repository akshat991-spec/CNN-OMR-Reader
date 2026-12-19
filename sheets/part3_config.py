# Reference Anchor points for alignment (TL, TR, BL, BR)
ANCHOR_REF_TL = [547, 99]
ANCHOR_REF_TR = [953, 105]
ANCHOR_REF_BL = [544, 280]
ANCHOR_REF_BR = [951, 289]

# OMR Bubble Grid Configurations
OMR_GRIDS = {
    "head_valuer_marks": {
        "columns": [605, 624, 644],
        "start_y": 184.0,
        "dy": 20.9,
        "column_types": ["numeric", "numeric", "numeric"],
        "rows_numeric": 10
    },
    "valuer_marks": {
        "columns": [742, 761, 780],
        "start_y": 184.0,
        "dy": 20.7,
        "column_types": ["numeric", "numeric", "numeric"],
        "rows_numeric": 10
    },
    "answer_book_sr_no": {
        "columns": [859, 878],
        "start_y": 183.0,
        "dy": 20.7,
        "column_types": ["numeric", "numeric"],
        "rows_numeric": 10
    }
}

# Handwritten box crops (x, y, w, h) on aligned sheet
HANDWRITTEN_CROPS = {
    "head_valuer_marks": (595, 150, 60, 22),
    "valuer_marks": (732, 150, 60, 22),
    "answer_book_sr_no": (849, 150, 40, 22)
}

