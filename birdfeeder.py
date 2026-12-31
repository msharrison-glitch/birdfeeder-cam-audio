#!/usr/bin/env python3
"""Log birds visiting the feeder, from the eufy camera's RTSP stream.

    .venv/bin/python birdfeeder.py              # watch and log (Ctrl+C to stop)
    .venv/bin/python birdfeeder.py --zone-check # save one frame with the watch box drawn

Pipeline: ffmpeg decodes the stream at a few frames a second -> motion inside
the feeder box -> the moving area is cut out square and given to Google's
AIY birds model -> one row per visit in birds.db, with the best close-up.
review.py serves a page for reviewing and correcting them.

A second box watches the patio for animals (not the lawn: birds there are too small to name).
At night (the camera's infrared mode is pure grey) nothing can be named, so
both boxes log motion only, with a picture, as "Night movement".
"""
import argparse
import csv
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import math
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1920, 1080

# Tunables; each can be overridden in .env.
DEFAULTS = {
    "ZONE": "860,440,1260,750",   # x1,y1,x2,y2 of the feeder box, in 1920x1080 pixels
    "GROUND_ZONE": "840,940,1919,1079",  # the patio (lawn dropped: birds there are too small to name); empty = off
    "GROUND_MIN_PIXELS": "300",   # grass moves in wind, so the ground needs a bigger patch
    "NIGHT": "1",                 # log motion (no names) in the infrared picture
    # The two feeders: the seed tube glows in infrared and sways in daylight (107 of 123
    # night alerts, 210 of 231 daytime "Unknown"s on 26 Dec). Movement wholly inside one
    # is ignored at night, and a daytime "Unknown" there is not logged. ";" between boxes.
    "FEEDER_BOXES": "1085,535,1195,705;935,520,995,610",
    "SWITCH_SETTLE_S": "60",      # ignore movement this long after day/night switches
    "FPS": "3",                   # frames analysed per second
    "DIFF": "28",                 # change in any colour channel that counts as "moved"
    "MIN_PIXELS": "150",          # changed pixels needed to call it motion (a small bird ~600)
    "MAX_FRACTION": "0.35",       # more of the box than this changed at once = light/wind, not a bird
    "END_AFTER": "6",             # seconds without motion that end a visit
    "MIN_SCORE": "40",            # % below which a visit is logged as "unknown bird"
    "ANIMAL_SURE": "50",          # % the general model needs to name a mammal (and beat the bird answer)
    "MIN_FRAMES": "3",            # frames with motion needed to log a visit (fewer = flicker)
    "NOTIFY_SPECIES": "Erithacus rubecula",  # comma-separated; a phone push via ntfy when seen
    "NOTIFY_COOLDOWN_MIN": "30",  # at most one push per species in this many minutes
    "NOTIFY_NEW": "1",            # also push the first named sighting of anything each day
    "NOTIFY_NIGHT": "1",          # a quiet push for movement at night...
    "NIGHT_COOLDOWN_MIN": "30",   # ...at most once in this many minutes
    "NOTIFY_HOURS": "08:00-sunset",  # pushes only in these hours (blank = any time);
                                     # "sunrise"/"sunset" need SUN_LAT and SUN_LON in .env
    "SUN_LAT": "", "SUN_LON": "",    # rough location for sunrise/sunset (city level is plenty)
}

# The model's labels are scientific names; these are the UK garden regulars, and the
# ONLY species it may answer with (it is worldwide and otherwise happily says
# "mourning dove" or "ring-billed gull"). Names must match labels.csv exactly.
# No collared dove or feral pigeon: none visit this garden, and the owner's
# corrections (25-28 Dec) showed every one of 17 checked was a woodpigeon (or the rat).
COMMON = {
    "Columba palumbus": "Woodpigeon",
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

# Non-bird animals in THIS garden (owner, 25 Dec: vermin, cats, squirrels, birds),
# from MobileNet V2's ImageNet classes. Indices are into its 1001 outputs
# (0 = background, so ImageNet class N is N+1). Several classes pool into one name.
# Not listed: dogs (118 pooled breeds made every blur a "dog"), foxes, badgers...
# ImageNet has NO rat or (animal) mouse class; the nearest small rodents stand in.
# Rats mostly come at night, when only "Night movement" can be logged.
ANIMAL_CLASSES = {
    282: "Cat", 283: "Cat", 284: "Cat", 285: "Cat", 286: "Cat",  # tabby, tiger, Persian, Siamese, Egyptian
    # No rabbits here, and at this distance the model calls the squirrel "rabbit"
    # (25 Dec 10:06: rabbit 56%), so rabbit and hare count as squirrel.
    336: "Squirrel", 331: "Squirrel", 332: "Squirrel", 333: "Squirrel",
    334: "Rat or mouse", 339: "Rat or mouse",                     # hamster, guinea pig
    # A brown rat on the lawn reads as the weasel family (25 Dec 15:06: mink 44%,
    # fox squirrel 30%), and no weasel, mink, polecat, ferret or otter visits here.
    357: "Rat or mouse", 358: "Rat or mouse", 359: "Rat or mouse",
    360: "Rat or mouse", 361: "Rat or mouse",
}


def sun_location(cfg):
    """(lat, lon) from SUN_LAT/SUN_LON, else BIRDNET_LAT/LON; None if neither is set."""
    for a, b in (("SUN_LAT", "SUN_LON"), ("BIRDNET_LAT", "BIRDNET_LON")):
        try:
            return float(cfg[a]), float(cfg[b])
        except (KeyError, ValueError):
            pass
    return None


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

STALL = 30  # seconds without a frame before ffmpeg is killed and the stream reopened


def frames(url, fps, stall=STALL, retry=10):
    """Yield RGB frames (H, W, 3) from the stream; reconnects forever.

    A camera that drops off Wi-Fi can leave ffmpeg waiting on a dead connection
    for hours, ignoring SIGTERM, so a watchdog kills it once no frame has
    arrived for `stall` seconds.
    """
    size = W * H * 3
    while True:
        cmd = ["ffmpeg", "-v", "error", "-rtsp_transport", "tcp", "-i", url,
               "-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            sys.exit("ffmpeg not found: brew install ffmpeg")
        log("stream connected")
        last, stalled = [time.time()], threading.Event()

        def watchdog():
            while proc.poll() is None:
                if time.time() - last[0] > stall:
                    stalled.set()
                    proc.kill()
                    return
                time.sleep(1)

        threading.Thread(target=watchdog, daemon=True).start()
        try:
            while True:
                last[0] = time.time()  # time spent by the caller between frames does not count
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                last[0] = time.time()
                yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        finally:
            proc.kill()
            err = proc.stderr.read().decode(errors="replace").strip()
            proc.wait()
        if stalled.is_set():
            err = f"no picture for {stall} s"
        log("stream ended" + (f": {redact(err)[-300:]}" if err else "") + f"; retrying in {retry} s")
        time.sleep(retry)


def is_night(frame):
    """Infrared mode is pure grey: no difference between colour channels."""
    s = frame[::8, ::8].astype(np.int16)
    return float(np.abs(s[..., 0] - s[..., 1]).mean() + np.abs(s[..., 1] - s[..., 2]).mean()) < 3


# ---------------------------------------------------------------- motion

class Motion:
    """Changed pixels in the zone against a slowly adapting background."""

    def __init__(self, zone, diff, min_pixels, max_fraction, exclude=None):
        self.zone, self.diff, self.exclude = zone, diff, exclude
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
        if self.exclude:   # another box's area: that box reports it
            ex1, ey1, ex2, ey2 = self.exclude
            mask[max(ey1 - y1, 0):max(ey2 - y1, 0), max(ex1 - x1, 0):max(ex2 - x1, 0)] = False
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


class AnimalClassifier:
    """Google's MobileNet V2 (ImageNet), used only to name non-bird animals."""

    def __init__(self, path=os.path.join(HERE, "model", "mobilenet_v2_1.0_224_quant.tflite")):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]

    def __call__(self, image):
        h, w = self.inp["shape"][1:3]
        x = np.asarray(image.convert("RGB").resize((w, h)), dtype=np.uint8)[None]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        scale, zero = self.out["quantization"]
        logits = (self.it.get_tensor(self.out["index"])[0].astype(float) - zero) * scale
        return best_animal(logits)


def best_animal(logits):
    """(animal, % summed over its classes) for the likeliest garden animal."""
    p = np.exp(logits - logits.max())
    p /= p.sum()
    totals = {}
    for k, name in ANIMAL_CLASSES.items():
        if k < len(p):
            totals[name] = totals.get(name, 0.0) + float(p[k])
    name = max(totals, key=totals.get)
    return name, round(totals[name] * 100, 1)


# ---------------------------------------------------------------- phone

_HM = r"(\d\d:\d\d|sunrise|sunset)"


def parse_hours(text):
    """"07:00-23:00" -> ("07:00", "23:00"); either end may be "sunrise" or "sunset",
    resolved each day by resolve_hours. Blank or malformed -> None (any time)."""
    m = re.fullmatch(r"\s*" + _HM + r"\s*-\s*" + _HM + r"\s*", (text or "").lower())
    return (m.group(1), m.group(2)) if m else None


def sun_time(day, lat, lon, rising):
    """Local "HH:MM" of sunrise or sunset on date `day` (the standard almanac
    method, good to a minute or two). None if the sun does not rise or set."""
    n = day.timetuple().tm_yday
    lng_hour = lon / 15
    t = n + ((6 if rising else 18) - lng_hour) / 24
    m = 0.9856 * t - 3.289
    sin, cos, rad, deg = math.sin, math.cos, math.radians, math.degrees
    lon_sun = (m + 1.916 * sin(rad(m)) + 0.020 * sin(rad(2 * m)) + 282.634) % 360
    ra = deg(math.atan(0.91764 * math.tan(rad(lon_sun)))) % 360
    ra = (ra + (math.floor(lon_sun / 90) - math.floor(ra / 90)) * 90) / 15
    sin_dec = 0.39782 * sin(rad(lon_sun))
    cos_dec = cos(math.asin(sin_dec))
    cos_h = (cos(rad(90.833)) - sin_dec * sin(rad(lat))) / (cos_dec * cos(rad(lat)))
    if not -1 <= cos_h <= 1:
        return None
    h = (360 - deg(math.acos(cos_h)) if rising else deg(math.acos(cos_h))) / 15
    ut = (h + ra - 0.06571 * t - 6.622 - lng_hour) % 24
    utc = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(hours=ut)
    return utc.astimezone().strftime("%H:%M")


def resolve_hours(hours, day, loc):
    """Turn "sunrise"/"sunset" in parsed hours into that day's "HH:MM".
    With no location (or no sunset), fall back to 07:00 / 18:00."""
    if not hours:
        return hours
    out = []
    for v in hours:
        if v in ("sunrise", "sunset"):
            t = sun_time(day, *loc, rising=v == "sunrise") if loc else None
            v = t or ("07:00" if v == "sunrise" else "18:00")
        out.append(v)
    return tuple(out)


def in_hours(hm, hours):
    """Is "HH:MM" inside (start, end)? Start inclusive, end exclusive; wraps midnight."""
    if not hours:
        return True
    start, end = hours
    return start <= hm < end if start <= end else (hm >= start or hm < end)


class Notifier:
    """ntfy push (NTFY_TOPIC in .env; unset = off) when a wanted species is logged
    (once per cooldown), and for the first named sighting of anything each day.
    Never for "Unknown". Text only: no picture leaves the Mac. Sent on a thread so
    the stream never waits."""

    def __init__(self, topic, server, species, cooldown_s, clock=time.time, post=None,
                 new_today=False, night_cooldown_s=None, hours=None, loc=None):
        self.topic, self.server = topic, server.rstrip("/")
        self.species, self.cooldown_s, self.clock = set(species), cooldown_s, clock
        self.new_today = new_today
        self.night_cooldown_s = night_cooldown_s     # None = no night pushes
        self.hours = hours         # ("07:00", "23:00"): nothing outside; None = any time
        self.loc = loc             # (lat, lon) for "sunrise"/"sunset" in hours
        self.last = {}
        self.seen = set()          # (day, label) already announced; resets on restart
        self.post = post or self._post

    def __call__(self, row):
        start, seconds, frames, label, species, score = row[:6]
        zone = row[9] if len(row) > 9 else "feeder"
        where = "at the feeder" if zone == "feeder" else "on the ground"
        if not self.topic or label == "Unknown":
            return False
        # Outside the push hours: say nothing, and do not count it as seen or
        # start a cooldown, so the first sighting after the hours open still pushes.
        day = datetime.strptime(start[:10], "%Y-%m-%d").date()
        if not in_hours(start[11:16], resolve_hours(self.hours, day, self.loc)):
            return False
        if label == NIGHT_LABEL:
            if self.night_cooldown_s is None:
                return False
            now = self.clock()
            if now - self.last.get(NIGHT_LABEL, -1e18) < self.night_cooldown_s:
                return False
            self.last[NIGHT_LABEL] = now
            body = f"Movement {where} at {start[11:16]}, {seconds:.0f}s. Picture on the feeder page."
            threading.Thread(target=self.post, args=("Movement at night", body, True),
                             daemon=True).start()
            return True
        body = f"{label} {where}, {start[11:16]}, {seconds:.0f}s, {score:.0f}% sure"
        first = (start[:10], label) not in self.seen
        self.seen.add((start[:10], label))
        if species in self.species:
            now = self.clock()
            if now - self.last.get(species, -1e18) < self.cooldown_s:
                return False
            self.last[species] = now
            title = f"{label} spotted"
        elif self.new_today and first:
            title = f"New today: {label}"
        else:
            return False
        threading.Thread(target=self.post, args=(title, body), daemon=True).start()
        return True

    def _post(self, title, body, quiet=False):
        try:
            headers = {"Title": title, "Tags": "rat" if quiet else "bird",
                       "User-Agent": "birdfeeder/1.0"}
            if quiet:
                headers["Priority"] = "2"     # low: no sound at 3 a.m.
            req = urllib.request.Request(f"{self.server}/{self.topic}", data=body.encode(),
                                         headers=headers)
            urllib.request.urlopen(req, timeout=15).close()
            log(f"pushed: {title}")
        except Exception as e:
            log(f"push failed: {type(e).__name__}")   # never the URL: it holds the topic


# ---------------------------------------------------------------- visits

NIGHT_LABEL = "Night movement"


class Visits:
    """Turns per-frame motion into one record per visit, for one box.
    classify=None is night mode: nothing is named, the biggest sighting is kept."""

    def __init__(self, db, classify, end_after, min_score, snapdir, clock=time.time, min_frames=3,
                 animal=None, animal_sure=50, on_visit=None, zone="feeder", quiet=()):
        self.db, self.classify = db, classify
        self.zone = zone
        self.quiet = quiet   # an "Unknown" that never moved outside these boxes is not logged
        self.on_visit = on_visit
        self.min_frames = min_frames
        self.animal, self.animal_sure = animal, animal_sure
        self.end_after, self.min_score = end_after, min_score
        self.snapdir, self.clock = snapdir, clock
        self.cur = None

    def feed(self, frame, box):
        now = self.clock()
        if box is not None and self.classify is None:
            if self.cur is None:
                self.cur = {"start": now, "frames": 0, "area": -1}
            v = self.cur
            v["last"] = now
            v["frames"] += 1
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > v["area"]:
                v.update(area=area, crop=square_crop(frame, box), frame=frame.copy(), box=box)
        elif box is not None:
            crop = square_crop(frame, box)
            name, score, background = self.classify(crop)
            if self.cur is None:
                self.cur = {"start": now, "frames": 0, "votes": {}, "peak": {},
                            "avotes": {}, "apeak": {}}
            v = self.cur
            v["last"] = now
            v["frames"] += 1
            if not inside_any(box, self.quiet):
                v["outside"] = True
            v["votes"][name] = v["votes"].get(name, 0) + score
            if name not in v["peak"] or score > v["peak"][name][0]:
                v["peak"][name] = (score, background, crop, frame.copy(), box)
            if self.animal is not None:
                aname, ascore = self.animal(crop)
                v["avotes"][aname] = v["avotes"].get(aname, 0) + ascore
                if aname not in v["apeak"] or ascore > v["apeak"][aname][0]:
                    v["apeak"][aname] = (ascore, background, crop, frame.copy(), box)
        elif self.cur is not None and now - self.cur["last"] >= self.end_after:
            self.close()

    def close(self):
        v, self.cur = self.cur, None
        if v is None or v["frames"] < self.min_frames:
            return None              # nothing, or a flicker: not a visit
        if self.classify is None:
            return self._save(v, NIGHT_LABEL, "", 0.0, 0.0, v["crop"], v["frame"], v["box"])
        # The species is the one with most total confidence across the visit,
        # so one lucky frame cannot decide it; its best frame supplies the pictures.
        species = max(v["votes"], key=v["votes"].get)
        best_score, background, crop, frame, box = v["peak"][species]
        animal, ascore = None, 0.0
        if v["avotes"]:
            animal = max(v["avotes"], key=v["avotes"].get)
            ascore = v["apeak"][animal][0]
        # Only a SURE mammal is named, and it wins over a less confident bird: the bird
        # model only knows birds, so it named the squirrel "feral pigeon 48%" while the
        # general model said mammal at 56%. Anything weaker stays a bird or "Unknown".
        if animal and ascore >= self.animal_sure and ascore > best_score:
            label = species = animal
            best_score, background, crop, frame, box = v["apeak"][animal]
        else:
            label = COMMON.get(species, species) if best_score >= self.min_score else "Unknown"
        # The seed tube sways and catches the light all day: 210 of 231 "Unknown"
        # feeder visits on 26 Dec never left a feeder's box. A named bird there is kept.
        if label == "Unknown" and self.quiet and not v.get("outside"):
            return None
        return self._save(v, label, species, best_score, background, crop, frame, box)

    def _save(self, v, label, species, best_score, background, crop, frame, box):
        stamp = datetime.fromtimestamp(v["start"]).strftime("%Y%m%d-%H%M%S")
        day = stamp[:8]
        os.makedirs(os.path.join(self.snapdir, day), exist_ok=True)
        tag = "" if self.zone == "feeder" else f"-{self.zone}"   # two boxes can start in one second
        crop_rel = f"{day}/{stamp}{tag}-crop.jpg"
        full_rel = f"{day}/{stamp}{tag}-full.jpg"
        crop.save(os.path.join(self.snapdir, crop_rel), quality=90)
        full = Image.fromarray(frame)
        ImageDraw.Draw(full).rectangle(box, outline=(255, 64, 64), width=3)
        full.save(os.path.join(self.snapdir, full_rel), quality=85)
        row = (datetime.fromtimestamp(v["start"]).isoformat(timespec="seconds"),
               round(v["last"] - v["start"], 1), v["frames"], label, species,
               best_score, background, crop_rel, full_rel, self.zone)
        self.db.execute("INSERT INTO visits (start, seconds, frames, label, species, score,"
                        " background, crop, full, zone) VALUES (?,?,?,?,?,?,?,?,?,?)", row)
        self.db.commit()
        log(f"visit {row[0]} {row[1]:.0f}s {self.zone}: {label}"
            + (f" ({species} {best_score:.0f}%, background {background:.0f}%)" if species else ""))
        if self.on_visit is not None:
            self.on_visit(row)
        return row


def open_db(path):
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("""CREATE TABLE IF NOT EXISTS visits (
        id INTEGER PRIMARY KEY, start TEXT, seconds REAL, frames INTEGER,
        label TEXT, species TEXT, score REAL, background REAL, crop TEXT, full TEXT)""")
    cols = [r[1] for r in db.execute("PRAGMA table_info(visits)")]
    if "zone" not in cols:   # added 25 Dec; every earlier visit was at the feeder
        db.execute("ALTER TABLE visits ADD COLUMN zone TEXT NOT NULL DEFAULT 'feeder'")
        db.commit()
    return db


# ---------------------------------------------------------------- main

def parse_zone(text):
    x1, y1, x2, y2 = (int(v) for v in text.split(","))
    return (x1, y1, x2, y2)


def parse_zones(text):
    """Boxes separated by ";" (blank = none)."""
    return [parse_zone(t) for t in text.split(";") if t.strip()]


def inside_any(box, rects):
    """True if the box lies wholly within one of the rects."""
    return any(box[0] >= r[0] and box[1] >= r[1] and box[2] <= r[2] and box[3] <= r[3]
               for r in rects)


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
    ground = parse_zone(cfg["GROUND_ZONE"]) if cfg["GROUND_ZONE"].strip() else None
    snapdir = os.path.join(HERE, "snapshots")
    os.makedirs(snapdir, exist_ok=True)

    if args.zone_check:
        frame = next(frames(url, 1))
        img = Image.fromarray(frame)
        ImageDraw.Draw(img).rectangle(zone, outline=(255, 64, 64), width=3)
        if ground:
            ImageDraw.Draw(img).rectangle(ground, outline=(255, 200, 0), width=3)
            ImageDraw.Draw(img).rectangle(zone, outline=(255, 64, 64), width=3)
        img.save(os.path.join(snapdir, "zone.jpg"), quality=90)
        print(os.path.join(snapdir, "zone.jpg"))
        return

    db = open_db(os.path.join(HERE, "birds.db"))
    diff, max_frac = float(cfg["DIFF"]), float(cfg["MAX_FRACTION"])
    boxes = {"feeder": Motion(zone, diff, int(cfg["MIN_PIXELS"]), max_frac)}
    if ground:
        boxes["ground"] = Motion(ground, diff, int(cfg["GROUND_MIN_PIXELS"]), max_frac,
                                  exclude=zone)
    notify = Notifier(cfg.get("NTFY_TOPIC", ""), cfg.get("NTFY_SERVER") or "https://ntfy.sh",
                      [x.strip() for x in cfg["NOTIFY_SPECIES"].split(",") if x.strip()],
                      float(cfg["NOTIFY_COOLDOWN_MIN"]) * 60,
                      new_today=cfg["NOTIFY_NEW"] == "1",
                      night_cooldown_s=(float(cfg["NIGHT_COOLDOWN_MIN"]) * 60
                                        if cfg["NOTIFY_NIGHT"] == "1" else None),
                      hours=parse_hours(cfg["NOTIFY_HOURS"]), loc=sun_location(cfg))
    common = dict(end_after=float(cfg["END_AFTER"]), min_score=float(cfg["MIN_SCORE"]),
                  snapdir=snapdir, min_frames=int(cfg["MIN_FRAMES"]), on_visit=notify)
    bird, animal = Classifier(), AnimalClassifier()
    feeder_boxes = parse_zones(cfg["FEEDER_BOXES"])
    day_visits = {k: Visits(db, bird, animal=animal, animal_sure=float(cfg["ANIMAL_SURE"]),
                            zone=k, quiet=feeder_boxes if k == "feeder" else (),
                            **common) for k in boxes}
    night_visits = {k: Visits(db, None, zone=k, **common) for k in boxes}
    watch_night = cfg["NIGHT"] == "1"
    settle_s = float(cfg["SWITCH_SETTLE_S"])

    def close_all():
        for v in (*day_visits.values(), *night_visits.values()):
            v.close()

    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    night = None
    switched = time.monotonic()
    try:
        for frame in frames(url, float(cfg["FPS"])):
            n = is_night(frame)
            if n != night:
                log(("night (infrared): logging movement only" if watch_night
                     else "night (infrared): not watching") if n
                    else "daylight: watching " + " and ".join(boxes))
                if night is not None:     # a real switch, not the first frame
                    switched = time.monotonic()
                night = n
                close_all()
                for m in boxes.values():
                    m.bg = None
            if n and not watch_night:
                continue
            settling = night is not None and time.monotonic() - switched < settle_s
            visits = night_visits if n else day_visits
            for k, m in boxes.items():
                box = m(frame)            # always run, so the background keeps learning
                if box is not None and (settling or (n and inside_any(box, feeder_boxes))):
                    box = None
                visits[k].feed(frame, box)
    finally:
        close_all()


if __name__ == "__main__":
    main()
