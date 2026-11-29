import re
from .field import ROW_Y

_PAT = re.compile(r"^\s*(\d{1,2})\s*([LRlr])?\s+(ns|fs|n|f)\s*$", re.I)


def parse_landmark(text: str):
    """'40R n' -> (10.0, 23.58): the 40-yard line in the RIGHT half of the field, on the NEAR hash row.
    Rows: n/f = near/far hash row, ns/fs = near/far sideline. Side L/R is relative to the 50-yard line as
    seen in the image; omit it for the 50. Integer 1-yard hash ticks work too ('43R f').
    Returns (x, y) in yards or None if the text is invalid."""
    m = _PAT.match(text)
    if not m:
        return None
    n, side, row = int(m[1]), m[2], m[3].lower()
    if n > 50 or (n != 50 and side is None):
        return None
    sign = 0 if n == 50 else (1 if side.upper() == "R" else -1)
    return float(sign * (50 - n)), float(ROW_Y[row])
