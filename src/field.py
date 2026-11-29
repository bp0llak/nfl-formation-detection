"""NFL field geometry in yards. Local per-image frame used for hand labels:
    x: yards from midfield (50-yard line = 0), increasing to the RIGHT of the image
    y: yards from the NEAR sideline (bottom of a sideline-camera image), increasing away from the camera
"""
FIELD_W = 160.0 / 3.0                 # 53.333 yd
HASH_NEAR = 70.75 / 3.0               # 70 ft 9 in from the sideline = 23.583 yd
HASH_FAR = FIELD_W - HASH_NEAR        # 29.75 yd
ROW_Y = {"n": HASH_NEAR, "f": HASH_FAR, "ns": 0.0, "fs": FIELD_W}
