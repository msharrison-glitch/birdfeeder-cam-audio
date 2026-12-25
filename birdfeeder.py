#!/usr/bin/env python3
"""Log birds visiting the feeder, from the eufy camera's RTSP stream.

    .venv/bin/python birdfeeder.py              # watch and log (Ctrl+C to stop)
    .venv/bin/python birdfeeder.py --zone-check # save one frame with the watch box drawn

Pipeline: ffmpeg decodes the stream at a few frames a second -> motion inside
the feeder box -> the moving area is cut out square and given to Google's
AIY birds model -> one row per visit in birds.db, with the best close-up.
A web page at http://127.0.0.1:8100 lists the visits.

Night frames (the camera's infrared mode is pure grey) are skipped.
"""
import argparse
import csv
import http.server
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime
from html import escape

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1920, 1080

# Tunables; each can be overridden in .env.
DEFAULTS = {
    "ZONE": "860,440,1260,750",   # x1,y1,x2,y2 of the watch box, in 1920x1080 pixels
    "FPS": "3",                   # frames analysed per second
    "DIFF": "28",                 # change in any colour channel that counts as "moved"
    "MIN_PIXELS": "150",          # changed pixels needed to call it motion (a small bird ~600)
    "MAX_FRACTION": "0.35",       # more of the box than this changed at once = light/wind, not a bird
    "END_AFTER": "6",             # seconds without motion that end a visit
    "MIN_SCORE": "40",            # % below which a visit is logged as "unknown bird"
    "MIN_FRAMES": "3",            # frames with motion needed to log a visit (fewer = flicker)
    "PORT": "8100",
}

# The model's labels are scientific names; these are the UK garden regulars, and the
# ONLY species it may answer with (it is worldwide and otherwise happily says
# "mourning dove" or "ring-billed gull"). Names must match labels.csv exactly.
COMMON = {
    "Columba palumbus": "Woodpigeon", "Streptopelia decaocto": "Collared dove",
    "Columba livia": "Feral pigeon",
    "Erithacus rubecula": "Robin", "Turdus merula": "Blackbird",
    "Turdus philomelos": "Song thrush", "Turdus viscivorus": "Mistle thrush",
    "Cyanistes caeruleus": "Blue tit", "Parus major": "Great tit",
    "Periparus ater": "Coal tit", "Aegithalos caudatus": "Long-tailed tit",
    "Carduelis carduelis": "Goldfinch",
    "Chloris chloris": "Greenfinch", "Fringilla coelebs": "Chaffinch",
    "Fringilla montifringilla": "Brambling", "Pyrrhula pyrrhula": "Bullfinch",
    "Spinus spinus": "Siskin", "Passer domesticus": "House sparrow",
    "Passer montanus": "Tree sparrow", "Prunella modularis": "Dunnock",
    "Troglodytes troglodytes": "Wren", "Sitta europaea": "Nuthatch",
    "Dendrocopos major": "Great spotted woodpecker", "Picus viridis": "Green woodpecker",
    "Sturnus vulgaris": "Starling", "Pica pica": "Magpie",
    "Garrulus glandarius": "Jay", "Corvus monedula": "Jackdaw",
    "Corvus corone": "Carrion crow", "Corvus frugilegus": "Rook",
    "Motacilla alba": "Pied wagtail", "Sylvia atricapilla": "Blackcap",
    "Regulus regulus": "Goldcrest", "Accipiter nisus": "Sparrowhawk",
    "Psittacula krameri": "Ring-necked parakeet", "Emberiza citrinella": "Yellowhammer",
    "Carduelis cannabina": "Linnet", "Phylloscopus collybita": "Chiffchaff",
}


def load_env():
    cfg = dict(DEFAULTS)
    path = os.path.join(HERE, ".env")
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


def log(msg):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def redact(text):
    """Never let the RTSP password reach a log line."""
    import re
    return re.sub(r"rtsp://[^@\s]*@", "rtsp://***@", text)


# ---------------------------------------------------------------- frames

def frames(url, fps):
    """Yield RGB frames (H, W, 3) from the stream; reconnects forever."""
    size = W * H * 3
    while True:
        cmd = ["ffmpeg", "-v", "error", "-rtsp_transport", "tcp", "-i", url,
               "-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            sys.exit("ffmpeg not found: brew install ffmpeg")
        log("stream connected")
        try:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        finally:
            proc.kill()
            err = proc.stderr.read().decode(errors="replace").strip()
            proc.wait()
        log("stream ended" + (f": {redact(err)[-300:]}" if err else "") + "; retrying in 10 s")
        time.sleep(10)


def is_night(frame):
    """Infrared mode is pure grey: no difference between colour channels."""
    s = frame[::8, ::8].astype(np.int16)
    return float(np.abs(s[..., 0] - s[..., 1]).mean() + np.abs(s[..., 1] - s[..., 2]).mean()) < 3


# ---------------------------------------------------------------- motion

class Motion:
    """Changed pixels in the zone against a slowly adapting background."""

    def __init__(self, zone, diff, min_pixels, max_fraction):
        self.zone, self.diff = zone, diff
        self.min_pixels, self.max_fraction = min_pixels, max_fraction
        self.bg = None

    def __call__(self, frame):
        """Return the bounding box (full-frame coords) of motion, or None."""
        x1, y1, x2, y2 = self.zone
        # Colour, not just brightness: a red-brown bird on green can match it in grey.
        z = frame[y1:y2, x1:x2].astype(np.float32)
        if self.bg is None or self.bg.shape != z.shape:
            self.bg = z
            return None
        mask = np.abs(z - self.bg).max(axis=2) > self.diff
        # Learn slowly where something moved, so a perched bird is not absorbed at once.
        rate = np.where(mask, 0.02, 0.15)[..., None]
        self.bg += (z - self.bg) * rate
        # Drop isolated speckle: keep pixels whose right and lower neighbours also changed.
        mask = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:]
        if mask.sum() > self.max_fraction * mask.size:
            return None
        # Only the biggest patch of movement: swaying twigs elsewhere in the box
        # must not stretch the crop until the bird is a speck in it.
        blob = largest_blob(mask)
        if blob is None or blob.sum() < self.min_pixels:
            return None
        ys, xs = np.nonzero(blob)
        return (x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1)


def largest_blob(mask, cell=8):
    """The changed pixels of the largest connected patch, judged on a coarse grid
    of cell x cell squares (8-connected) so a bird's broken outline stays one patch."""
    h, w = mask.shape
    gh, gw = -(-h // cell), -(-w // cell)
    grid = np.zeros((gh * cell, gw * cell), bool)
    grid[:h, :w] = mask
    counts = grid.reshape(gh, cell, gw, cell).sum(axis=(1, 3))
    occupied = counts >= 3
    seen = np.zeros_like(occupied)
    best, best_n = None, 0
    for r, c in zip(*np.nonzero(occupied)):
        if seen[r, c]:
            continue
        seen[r, c] = True
        stack, cells, n = [(r, c)], [], 0
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            n += counts[y, x]
            for yy in (y - 1, y, y + 1):
                for xx in (x - 1, x, x + 1):
                    if 0 <= yy < gh and 0 <= xx < gw and occupied[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        if n > best_n:
            best, best_n = cells, n
    if best is None:
        return None
    keep = np.zeros_like(occupied)
    for y, x in best:
        keep[y, x] = True
    return mask & np.repeat(np.repeat(keep, cell, 0), cell, 1)[:h, :w]


def square_crop(frame, box, pad=1.6, minimum=72):
    """A square around the box, padded, clipped to the frame."""
    bx1, by1, bx2, by2 = box
    side = int(max(bx2 - bx1, by2 - by1, minimum / pad) * pad)
    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
    x1 = min(max(cx - side // 2, 0), W - side)
    y1 = min(max(cy - side // 2, 0), H - side)
    return Image.fromarray(frame[y1:y1 + side, x1:x1 + side])


# ---------------------------------------------------------------- species

class Classifier:
    def __init__(self, allowed=COMMON):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=os.path.join(HERE, "model", "aiy_birds_v1.tflite"))
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.names = {int(r["id"]): r["name"]
                      for r in csv.DictReader(open(os.path.join(HERE, "model", "labels.csv")))}
        missing = sorted(set(allowed) - set(self.names.values()))
        if missing:
            log(f"not in the model, ignored: {', '.join(missing)}")
        self.allowed = set(allowed)

    def __call__(self, image):
        """Return (scientific name, score 0-100) of the best non-background label,
        and the background score."""
        h, w = self.inp["shape"][1:3]
        x = np.asarray(image.convert("RGB").resize((w, h)), dtype=np.uint8)[None]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        s = self.it.get_tensor(self.out["index"])[0].astype(float) / 255 * 100
        return best_label(s, self.names, self.allowed)


def best_label(scores, names, allowed):
    """(name, score, background score): the best label among the allowed species.
    Scores are NOT renormalised, so a frame the model thinks is a gull stays low."""
    background = next((float(scores[k]) for k, v in names.items() if v == "background"), 0.0)
    best = max((k for k, v in names.items() if v in allowed and k < len(scores)),
               key=lambda k: scores[k], default=None)
    if best is None:
        return "none", 0.0, round(background, 1)
    return names[best], round(float(scores[best]), 1), round(background, 1)


# ---------------------------------------------------------------- visits

class Visits:
    """Turns per-frame motion into one record per visit."""

    def __init__(self, db, classify, end_after, min_score, snapdir, clock=time.time, min_frames=3):
        self.db, self.classify = db, classify
        self.min_frames = min_frames
        self.end_after, self.min_score = end_after, min_score
        self.snapdir, self.clock = snapdir, clock
        self.cur = None

    def feed(self, frame, box):
        now = self.clock()
        if box is not None:
            crop = square_crop(frame, box)
            name, score, background = self.classify(crop)
            if self.cur is None:
                self.cur = {"start": now, "frames": 0, "votes": {}, "peak": {}}
            v = self.cur
            v["last"] = now
            v["frames"] += 1
            v["votes"][name] = v["votes"].get(name, 0) + score
            if name not in v["peak"] or score > v["peak"][name][0]:
                v["peak"][name] = (score, background, crop, frame.copy(), box)
        elif self.cur is not None and now - self.cur["last"] >= self.end_after:
            self.close()

    def close(self):
        v, self.cur = self.cur, None
        if v is None or v["frames"] < self.min_frames:
            return None              # nothing, or a flicker: not a visit
        # The species is the one with most total confidence across the visit,
        # so one lucky frame cannot decide it; its best frame supplies the pictures.
        species = max(v["votes"], key=v["votes"].get)
        best_score, background, crop, frame, box = v["peak"][species]
        label = COMMON.get(species, species) if best_score >= self.min_score else "Unknown bird"
        stamp = datetime.fromtimestamp(v["start"]).strftime("%Y%m%d-%H%M%S")
        day = stamp[:8]
        os.makedirs(os.path.join(self.snapdir, day), exist_ok=True)
        crop_rel = f"{day}/{stamp}-crop.jpg"
        full_rel = f"{day}/{stamp}-full.jpg"
        crop.save(os.path.join(self.snapdir, crop_rel), quality=90)
        full = Image.fromarray(frame)
        ImageDraw.Draw(full).rectangle(box, outline=(255, 64, 64), width=3)
        full.save(os.path.join(self.snapdir, full_rel), quality=85)
        row = (datetime.fromtimestamp(v["start"]).isoformat(timespec="seconds"),
               round(v["last"] - v["start"], 1), v["frames"], label, species,
               best_score, background, crop_rel, full_rel)
        self.db.execute("INSERT INTO visits (start, seconds, frames, label, species, score,"
                        " background, crop, full) VALUES (?,?,?,?,?,?,?,?,?)", row)
        self.db.commit()
        log(f"visit {row[0]} {row[1]:.0f}s {label} ({species} {best_score:.0f}%,"
            f" background {background:.0f}%)")
        return row


def open_db(path):
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("""CREATE TABLE IF NOT EXISTS visits (
        id INTEGER PRIMARY KEY, start TEXT, seconds REAL, frames INTEGER,
        label TEXT, species TEXT, score REAL, background REAL, crop TEXT, full TEXT)""")
    return db


# ---------------------------------------------------------------- web page

PAGE_CSS = """body{font:15px system-ui;margin:20px;background:#f6f6f4;color:#222}
h1{font-size:22px}.counts span{display:inline-block;margin:0 14px 6px 0}
.grid{display:flex;flex-wrap:wrap;gap:12px}.v{background:#fff;border-radius:8px;
padding:8px;width:190px;box-shadow:0 1px 3px #0002}.v img{width:190px;height:190px;
object-fit:cover;border-radius:4px}.v b{display:block;margin-top:4px}.v small{color:#666}
nav a{margin-right:12px}"""


def render_page(db, day):
    rows = db.execute("SELECT start, seconds, label, species, score, background, crop, full"
                      " FROM visits WHERE start LIKE ? ORDER BY start DESC",
                      (f"{day}%",)).fetchall()
    days = [d for (d,) in db.execute(
        "SELECT DISTINCT substr(start,1,10) FROM visits ORDER BY 1 DESC LIMIT 14")]
    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    out = [f"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=60>"
           f"<title>Feeder {day}</title><style>{PAGE_CSS}</style>",
           f"<h1>Feeder visits, {escape(day)}: {len(rows)}</h1>",
           "<nav>" + "".join(f'<a href="/?day={d}">{d}</a>' for d in days) + "</nav>",
           '<p class=counts>' + "".join(
               f"<span><b>{n}</b> {escape(k)}</span>"
               for k, n in sorted(counts.items(), key=lambda kv: -kv[1])) + "</p>",
           "<div class=grid>"]
    for start, secs, label, species, score, bg, crop, full in rows:
        out.append(f'<div class=v><a href="/snap/{escape(full)}"><img src="/snap/{escape(crop)}"></a>'
                   f"<b>{escape(label)}</b><small>{start[11:]} · {secs:.0f}s · "
                   f"{escape(species)} {score:.0f}% · bg {bg:.0f}%</small></div>")
    out.append("</div>")
    return "".join(out)


def serve(db, snapdir, port):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            if url.path.startswith("/snap/"):
                rel = urllib.parse.unquote(url.path[6:])
                path = os.path.realpath(os.path.join(snapdir, rel))
                if not path.startswith(os.path.realpath(snapdir) + os.sep) or not os.path.isfile(path):
                    return self.send_error(404)
                body, ctype = open(path, "rb").read(), "image/jpeg"
            elif url.path == "/":
                q = urllib.parse.parse_qs(url.query)
                day = q.get("day", [datetime.now().strftime("%Y-%m-%d")])[0][:10]
                body, ctype = render_page(db, day).encode(), "text/html; charset=utf-8"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"page at http://127.0.0.1:{port}")


# ---------------------------------------------------------------- main

def parse_zone(text):
    x1, y1, x2, y2 = (int(v) for v in text.split(","))
    return (x1, y1, x2, y2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zone-check", action="store_true",
                    help="save snapshots/zone.jpg with the watch box drawn, then exit")
    args = ap.parse_args()
    cfg = load_env()
    url = cfg.get("RTSP_URL")
    if not url:
        sys.exit("RTSP_URL missing from .env")
    zone = parse_zone(cfg["ZONE"])
    snapdir = os.path.join(HERE, "snapshots")
    os.makedirs(snapdir, exist_ok=True)

    if args.zone_check:
        frame = next(frames(url, 1))
        img = Image.fromarray(frame)
        ImageDraw.Draw(img).rectangle(zone, outline=(255, 64, 64), width=3)
        img.save(os.path.join(snapdir, "zone.jpg"), quality=90)
        print(os.path.join(snapdir, "zone.jpg"))
        return

    db = open_db(os.path.join(HERE, "birds.db"))
    serve(db, snapdir, int(cfg["PORT"]))
    motion = Motion(zone, float(cfg["DIFF"]), int(cfg["MIN_PIXELS"]), float(cfg["MAX_FRACTION"]))
    visits = Visits(db, Classifier(), float(cfg["END_AFTER"]), float(cfg["MIN_SCORE"]), snapdir,
                    min_frames=int(cfg["MIN_FRAMES"]))
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    night = None
    try:
        for frame in frames(url, float(cfg["FPS"])):
            n = is_night(frame)
            if n != night:
                log("night (infrared): not watching" if n else "daylight: watching the feeder")
                night = n
                motion.bg = None
            if n:
                visits.close()
                continue
            visits.feed(frame, motion(frame))
    finally:
        visits.close()


if __name__ == "__main__":
    main()
