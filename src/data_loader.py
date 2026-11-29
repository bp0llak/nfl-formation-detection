"""M0: load an extracted frame (PNG) or a video frame plus whatever ground truth exists.

Works with the 'NFL-ID: Extracted Frames' images, named
    {gameKey}_{playID}_{Sideline|Endzone}_{frame:03d}.png   e.g. 57584_000336_Sideline_001.png
Ground truth is OPTIONAL: if the competition CSVs are not available, helmets/tracking
come back as None and the image still loads (detection experiments still work).

Column names below come from my memory of the NFL competitions, so every lookup is
defensive; run scripts/inspect_dataset.py to see what is really in your files.
Expected (any subset) under DATA_DIR:
    train_labels.csv                 helmet GT boxes: video, frame, label, left, top, width, height
    train_player_tracking.csv        gameKey, playID, player, time, x, y, ..., event
    train_video_metadata.csv         video, view, start_time, snap_time   (or train_baseline_video_metadata.csv)
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

FRAME_RE = re.compile(r"^(?P<game>\d+)_(?P<play>\d+)_(?P<view>Sideline|Endzone)_(?P<frame>\d+)", re.I)
VIDEO_FPS = 59.94      # competition videos
TRACK_HZ = 10.0        # tracking sample rate


@dataclass
class PlaySample:
    name: str
    game: Optional[int]
    play: Optional[int]
    view: Optional[str]
    frame_no: Optional[int]               # 1-indexed, as in the filename
    image: np.ndarray                     # BGR
    helmets: Optional[pd.DataFrame] = None    # GT helmet boxes in this frame (image px)
    tracking: Optional[pd.DataFrame] = None   # one row per player nearest this frame's time (field yards)


def parse_frame_name(path) -> Optional[dict]:
    """Accepts '57584_000336_Sideline_001.png' or '<folder 57584_000336_Sideline>/001.png'."""
    path = Path(path)
    m = FRAME_RE.match(path.stem)
    if m:
        return dict(game=int(m["game"]), play=int(m["play"]), view=m["view"].capitalize(), frame=int(m["frame"]))
    f = re.search(r"(\d+)$", path.stem)
    pm = re.match(r"^(\d+)_(\d+)_(Sideline|Endzone)$", path.parent.name, re.I)
    if f and pm:
        return dict(game=int(pm[1]), play=int(pm[2]), view=pm[3].capitalize(), frame=int(f[1]))
    return None


class NFLData:
    def __init__(self, data_dir: str = "data"):
        self.dir = Path(data_dir)
        self.labels = self._read("train_labels.csv")
        self.tracking = self._read("train_player_tracking.csv")
        self.meta = self._read("train_video_metadata.csv")
        if self.meta is None:
            self.meta = self._read("train_baseline_video_metadata.csv")
        if self.tracking is not None and "time" in self.tracking:
            self.tracking["time"] = pd.to_datetime(self.tracking["time"])
        if self.meta is not None:
            for c in ("start_time", "end_time", "snap_time"):
                if c in self.meta:
                    self.meta[c] = pd.to_datetime(self.meta[c])
        if self.tracking is not None and "team" not in self.tracking and "player" in self.tracking:
            # Player ids like 'H93' / 'V11' -> home / visitor (to be verified with inspect_dataset.py)
            pre = self.tracking["player"].astype(str).str.extract(r"^([A-Za-z])\d+$")[0].str.upper()
            if pre.isin(["H", "V"]).any():
                self.tracking["team"] = pre.map({"H": "home", "V": "visitor"})

    def _read(self, name: str) -> Optional[pd.DataFrame]:
        p = self.dir / name
        return pd.read_csv(p) if p.exists() else None

    # ------------------------------------------------------------------
    def load_frame(self, image_path: str, video_fps: float = VIDEO_FPS) -> PlaySample:
        """Load an extracted PNG/JPG and join ground truth if the CSVs exist."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise IOError(f"Could not read {image_path}")
        info = parse_frame_name(image_path)
        if info is None:
            return PlaySample(Path(image_path).name, None, None, None, None, img)

        video = f"{info['game']}_{info['play']:06d}_{info['view']}.mp4"
        s = PlaySample(Path(image_path).name, info["game"], info["play"], info["view"], info["frame"], img)
        s.helmets = self._helmets(video, info["frame"])
        s.tracking = self._tracking_at(video, info, video_fps)
        return s

    def _helmets(self, video: str, frame_no: int) -> Optional[pd.DataFrame]:
        if self.labels is None or "video" not in self.labels:
            return None
        fcol = "frame" if "frame" in self.labels else None
        if fcol is None:
            return None
        h = self.labels[(self.labels["video"] == video) & (self.labels[fcol] == frame_no)]
        return h.copy()

    def _tracking_at(self, video: str, info: dict, fps: float) -> Optional[pd.DataFrame]:
        if self.tracking is None:
            return None
        t = self.tracking[(self.tracking["gameKey"] == info["game"]) & (self.tracking["playID"] == info["play"])]
        if t.empty:
            return None
        # Time of this frame = video start + (frame-1)/fps; fall back to the ball_snap event time.
        t0 = None
        if self.meta is not None and "video" in self.meta and "start_time" in self.meta:
            r = self.meta[self.meta["video"] == video]
            if not r.empty:
                t0 = r.iloc[0]["start_time"] + pd.Timedelta(seconds=(info["frame"] - 1) / fps)
        if t0 is None and "event" in t:
            snap = t[t["event"] == "ball_snap"]
            if not snap.empty:
                t0 = snap["time"].iloc[0]
        if t0 is None:
            t0 = t["time"].iloc[0]
        t = t.assign(_dt=(t["time"] - t0).abs())
        idx = t.groupby("player")["_dt"].idxmin()
        out = t.loc[idx].drop(columns="_dt")
        out.attrs["time_offset_s"] = float(t.loc[idx, "_dt"].dt.total_seconds().max())
        return out
