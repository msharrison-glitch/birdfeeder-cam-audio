#!/usr/bin/env python3
"""Identify birds by song in a recording, with BirdNET 2.4 (offline).

    .venv/bin/python birdsong.py audio/20261225-1512.wav [--min 0.5]

The camera's audio is 16 kHz, so nothing above 8 kHz was recorded: high-pitched
species (goldcrest, long-tailed tit) will be missed or under-scored.
The location filter uses BIRDNET_LAT / BIRDNET_LON from .env (default: central
England); it only drops species that are not expected here at this time of year.

Model: BirdNET 2.4 TFLite from Zenodo record 15050749 (birdnet-team), in model/birdnet/.
Licence CC BY-NC-SA 4.0: personal, non-commercial use.
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model", "birdnet")
RATE, CLIP = 48000, 3


def load_env():
    cfg = {}
    path = os.path.join(HERE, ".env")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


def birdnet_week(day):
    """BirdNET's year has 48 weeks, four to a month."""
    return (day.month - 1) * 4 + min(4, (day.day - 1) // 7 + 1)


def ffmpeg():
    """ffmpeg from PATH, else Homebrew's (a cron or nohup shell may lack it on PATH)."""
    import shutil
    for c in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if c and os.path.exists(c):
            return c
    sys.exit("ffmpeg not found")


def read_audio(path):
    """Mono float32 at 48 kHz, via ffmpeg (copes with a file still being written)."""
    out = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-ac", "1",
                          "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(out.stdout, np.float32)


def clips(audio, step=CLIP):
    n = RATE * CLIP
    for start in range(0, max(len(audio) - n, 0) + 1, RATE * step):
        yield start / RATE, audio[start:start + n]


class BirdNET:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        self.audio = Interpreter(model_path=os.path.join(MODEL, "audio-model.tflite"))
        self.audio.allocate_tensors()
        self.meta = Interpreter(model_path=os.path.join(MODEL, "meta-model.tflite"))
        self.meta.allocate_tensors()
        self.labels = [l.strip() for l in open(os.path.join(MODEL, "labels", "en_uk.txt"))]

    def expected(self, lat, lon, week, threshold=0.03):
        """Indices of species the location model expects here this week."""
        self.meta.set_tensor(self.meta.get_input_details()[0]["index"],
                             np.array([[lat, lon, week]], np.float32))
        self.meta.invoke()
        p = self.meta.get_tensor(self.meta.get_output_details()[0]["index"])[0]
        return set(np.nonzero(p >= threshold)[0])

    def __call__(self, clip):
        """Confidence 0-1 for every species, for one 3-second clip."""
        x = np.zeros(RATE * CLIP, np.float32)
        x[:len(clip)] = clip
        self.audio.set_tensor(self.audio.get_input_details()[0]["index"], x[None])
        self.audio.invoke()
        logits = self.audio.get_tensor(self.audio.get_output_details()[0]["index"])[0]
        return 1 / (1 + np.exp(-np.clip(logits, -15, 15)))


def summarise(hits):
    """hits: [(seconds, name, conf)] -> {name: (clips, best, first, last)}."""
    out = {}
    for t, name, conf in hits:
        n, best, first, last = out.get(name, (0, 0.0, t, t))
        out[name] = (n + 1, max(best, conf), min(first, t), max(last, t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--min", type=float, default=0.5, help="confidence to count a detection")
    args = ap.parse_args()
    cfg = load_env()
    lat = float(cfg.get("BIRDNET_LAT", "52.5"))
    lon = float(cfg.get("BIRDNET_LON", "-1.5"))
    name = os.path.basename(args.wav)
    try:
        t0 = datetime.strptime(name[:13], "%Y%m%d-%H%M")
    except ValueError:
        t0 = datetime.now()
    net = BirdNET()
    keep = net.expected(lat, lon, birdnet_week(t0))
    audio = read_audio(args.wav)
    if len(audio) < RATE:
        sys.exit("less than a second of audio")
    hits = []
    for t, clip in clips(audio):
        p = net(clip)
        for k in np.nonzero(p >= args.min)[0]:
            if k in keep:
                hits.append((t, net.labels[k].split("_", 1)[-1], float(p[k])))
    mins = len(audio) / RATE / 60
    print(f"{name}: {mins:.1f} min, {len(keep)} species expected here in week "
          f"{birdnet_week(t0)}, confidence >= {args.min:.0%}")
    rows = sorted(summarise(hits).items(), key=lambda kv: -kv[1][0])
    for sp, (n, best, first, last) in rows:
        at = lambda s: (t0 + timedelta(seconds=s)).strftime("%H:%M")
        print(f"  {sp:28s} {n:4d} clips  best {best:.0%}  {at(first)}-{at(last)}")
    if not rows:
        print("  nothing")


if __name__ == "__main__":
    main()
