from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import supervision as sv
# Configuration
ID2LABELS = {
    0: "asking",
    1: "boring",
    2: "bowing",
    3: "looking"
}

CONNECTIONS = [
    # (1, 2),   # Nose - Left Eye
    # (1, 3),   # Nose - Right Eye
    # (2, 4),   # Left Eye - Left Ear
    # (3, 5),   # Right Eye - Right Ear
    (4, 6),   # Left Ear - Left Shoulder
    (5, 7),   # Right Ear - Right Shoulder
    (6, 7),   # Left Shoulder - Right Shoulder
    (6, 8),   # Left Shoulder - Left Elbow
    (7, 9),   # Right Shoulder - Right Elbow
    (8, 10),  # Left Elbow - Left Wrist
    (9, 11),  # Right Elbow - Right Wrist,
    (6, 12), # Left Shoulder - Left Hip
    (7, 13) # Right Shoulder - Right Hip
]

# Circle configuration
RADIUS=3
CIRCLE_COLOR = sv.Color.RED.as_bgr()
CIRCLE_THINKNESS = -1

# Line configuration
LINE_COLOR = sv.Color.GREEN.as_bgr()
LINE_THINKNESS = 2

# bbox and text configuration
BOXANNOTATOR_THINKNESS=3
LABELANNOTATOR_TEXT_SCALE=1