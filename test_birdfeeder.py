#!/usr/bin/env python3
"""Offline checks: no camera, no network.  Run: .venv/bin/python test_birdfeeder.py"""
import os
import tempfile

import numpy as np

import birdfeeder as bf

ZONE = (860, 440, 1240, 720)


def scene(seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((bf.H, bf.W, 3), np.uint8)
    base[..., 0], base[..., 1], base[..., 2] = 90, 130, 70        # greenish, in colour
    return np.clip(base + rng.integers(-4, 5, base.shape), 0, 255).astype(np.uint8)


def with_bird(frame, x, y, size=30):
    f = frame.copy()
    f[y:y + size, x:x + size] = (200, 60, 40)
    return f


class Clock:
    def __init__(self):
        self.t = 1_766_570_000.0

    def __call__(self):
        return self.t


def test_night_detection():
    grey = np.full((bf.H, bf.W, 3), 120, np.uint8)
    assert bf.is_night(grey)
    assert not bf.is_night(scene())


def test_motion_finds_bird_inside_zone_only():
    m = bf.Motion(ZONE, 28, 150, 0.35)
    bg = scene()
    assert m(bg) is None                       # first frame primes the background
    assert m(bg) is None                       # nothing changed
    box = m(with_bird(bg, 1000, 500))
    assert box is not None
    x1, y1, x2, y2 = box
    assert 995 <= x1 <= 1005 and 495 <= y1 <= 505 and 1025 <= x2 <= 1035, box
    m2 = bf.Motion(ZONE, 28, 150, 0.35)
    m2(bg)
    assert m2(with_bird(bg, 200, 200)) is None   # outside the box


def test_whole_box_change_is_not_a_bird():
    m = bf.Motion(ZONE, 28, 150, 0.35)
    bg = scene()
    m(bg)
    assert m(np.clip(bg.astype(int) + 60, 0, 255).astype(np.uint8)) is None


def test_tiny_speck_ignored():
    m = bf.Motion(ZONE, 28, 150, 0.35)
    bg = scene()
    m(bg)
    assert m(with_bird(bg, 1000, 500, size=6)) is None


def test_square_crop_stays_in_frame():
    f = scene()
    for box in [(0, 0, 10, 10), (1910, 1070, 1920, 1080), (1000, 500, 1030, 530)]:
        c = bf.square_crop(f, box)
        assert c.size[0] == c.size[1] >= 72, c.size


def test_visit_lifecycle_and_majority_species():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    answers = iter([("Cyanistes caeruleus", 70, 5), ("Parus major", 80, 5),
                    ("Cyanistes caeruleus", 65, 5)])
    clock = Clock()
    v = bf.Visits(db, lambda img: next(answers), end_after=6, min_score=40,
                  snapdir=tmp, clock=clock)
    f = with_bird(scene(), 1000, 500)
    for _ in range(3):
        v.feed(f, (1000, 500, 1030, 530))
        clock.t += 0.33
    clock.t += 3
    v.feed(f, None)
    assert v.cur is not None                    # not yet END_AFTER seconds
    clock.t += 4
    v.feed(f, None)
    assert v.cur is None
    rows = db.execute("SELECT label, species, score, frames, crop, full FROM visits").fetchall()
    assert len(rows) == 1, rows
    label, species, score, frames, crop, full = rows[0]
    # Blue tit wins on total (135 vs 80) despite great tit's single best frame.
    assert (label, species, score, frames) == ("Blue tit", "Cyanistes caeruleus", 70, 3), rows
    assert os.path.isfile(os.path.join(tmp, crop)) and os.path.isfile(os.path.join(tmp, full))


def test_low_confidence_is_unknown():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    v = bf.Visits(db, lambda img: ("Turdus merula", 22, 60), 6, 40, tmp, Clock(), min_frames=1)
    v.feed(scene(), (1000, 500, 1030, 530))
    row = v.close()
    assert row[3] == "Unknown" and row[4] == "Turdus merula", row


def test_flicker_is_not_a_visit():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    v = bf.Visits(db, lambda img: ("Turdus merula", 80, 0), 6, 40, tmp, Clock())
    for _ in range(2):
        v.feed(scene(), (1000, 500, 1030, 530))
    assert v.close() is None
    assert db.execute("SELECT count(*) FROM visits").fetchone()[0] == 0


def test_motion_box_is_the_bird_not_the_twigs():
    m = bf.Motion(ZONE, 28, 150, 0.35)
    bg = scene()
    m(bg)
    f = with_bird(bg, 1000, 500)
    f[650:653, 880:1080] = (20, 20, 20)        # a thin twig moving elsewhere in the box
    x1, y1, x2, y2 = m(f)
    assert 995 <= x1 <= 1005 and 495 <= y1 <= 505 and x2 <= 1035 and y2 <= 535, (x1, y1, x2, y2)


def test_only_uk_species_answered():
    import csv
    names = {int(r["id"]): r["name"] for r in csv.DictReader(open(os.path.join(bf.HERE, "model", "labels.csv")))}
    ids = {v: k for k, v in names.items()}
    s = np.zeros(max(names) + 1)
    s[ids["Zenaida macroura"]], s[ids["Columba palumbus"]] = 48, 20
    s[ids["background"]] = 5
    assert bf.best_label(s, names, bf.COMMON) == ("Columba palumbus", 20.0, 5.0)
    assert set(bf.COMMON) <= set(names.values()), set(bf.COMMON) - set(names.values())


def test_unsure_bird_but_sure_squirrel_is_logged_as_squirrel():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    v = bf.Visits(db, lambda img: ("Passer domesticus", 12, 30), 6, 40, tmp, Clock(),
                  animal=lambda img: ("Squirrel", 62))
    for _ in range(3):
        v.feed(scene(), (1000, 500, 1030, 530))
    row = v.close()
    assert row[3:6] == ("Squirrel", "Squirrel", 62), row


def test_sure_mammal_beats_a_middling_bird():
    # 25 Dec 10:06: the squirrel was "feral pigeon 48%" and "rabbit 56%".
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    v = bf.Visits(db, lambda img: ("Columba livia", 48, 0), 6, 40, tmp, Clock(),
                  animal=lambda img: ("Squirrel", 56))
    for _ in range(3):
        v.feed(scene(), (1000, 500, 1030, 530))
    assert v.close()[3] == "Squirrel"
    # ...but the 10:04 great tit (bird 48%, animal 7%) stays a bird.
    v = bf.Visits(db, lambda img: ("Parus major", 48, 0), 6, 40, tmp, Clock(),
                  animal=lambda img: ("Cat", 7))
    for _ in range(3):
        v.feed(scene(), (1000, 500, 1030, 530))
    assert v.close()[3] == "Great tit"


def test_confident_bird_beats_animal_and_weak_animal_is_unknown():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    v = bf.Visits(db, lambda img: ("Erithacus rubecula", 55, 0), 6, 40, tmp, Clock(),
                  animal=lambda img: ("Cat", 45))   # under ANIMAL_SURE
    for _ in range(3):
        v.feed(scene(), (1000, 500, 1030, 530))
    assert v.close()[3] == "Robin"
    v = bf.Visits(db, lambda img: ("Erithacus rubecula", 10, 0), 6, 40, tmp, Clock(),
                  animal=lambda img: ("Cat", 20))
    for _ in range(3):
        v.feed(scene(), (1000, 500, 1030, 530))
    assert v.close()[3] == "Unknown"


def test_weak_animal_is_unknown_not_named():
    # 25 Dec 10:42: great tit, bird 22%, the general model said "dog" 42%.
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    v = bf.Visits(db, lambda img: ("Cyanistes caeruleus", 22, 14), 6, 40, tmp, Clock(),
                  animal=lambda img: ("Cat", 42))
    for _ in range(3):
        v.feed(scene(), (1000, 500, 1030, 530))
    assert v.close()[3] == "Unknown"


def test_animal_classes_add_up():
    logits = np.zeros(1001)
    logits[282:287] = 4.0                        # spread over the five cat classes
    logits[336] = 5.0                            # one stronger squirrel class
    assert bf.best_animal(logits)[0] == "Cat"    # 5 x e^4 beats one e^5
    assert all(0 < k < 1001 for k in bf.ANIMAL_CLASSES)
    assert set(bf.ANIMAL_CLASSES.values()) == {"Cat", "Squirrel", "Rat or mouse"}
    logits = np.zeros(1001)
    logits[[331, 336]] = 5.0                     # rabbit and squirrel pool together
    assert bf.best_animal(logits)[0] == "Squirrel"
    logits = np.zeros(1001)
    logits[358], logits[336] = 4.0, 3.5          # the 15:06 rat: mink first, squirrel second
    assert bf.best_animal(logits)[0] == "Rat or mouse"


def test_robin_push_once_per_cooldown_and_not_when_unsure():
    import threading
    sent, clock = [], Clock()
    n = bf.Notifier("topic", "https://ntfy.example", ["Erithacus rubecula"], 1800, clock,
                    post=lambda t, b: sent.append((t, b)))
    robin = ("2026-12-25T10:30:00", 12.0, 30, "Robin", "Erithacus rubecula", 61.0)
    assert n(robin)
    assert not n(robin)                                        # within 30 min
    assert not n(robin[:3] + ("Unknown",) + robin[4:])         # unsure: never
    assert not n(robin[:3] + ("Blue tit", "Cyanistes caeruleus", 70.0))
    clock.t += 1801
    assert n(robin)
    for th in threading.enumerate():
        if th is not threading.current_thread() and th.daemon:
            th.join(1)
    assert sent[0] == ("Robin spotted", "Robin at the feeder, 10:30, 12s, 61% sure"), sent
    assert not bf.Notifier("", "https://ntfy.example", ["Erithacus rubecula"], 0)(robin)


def test_first_sighting_of_the_day_is_pushed_once():
    import threading
    sent = []
    n = bf.Notifier("topic", "https://ntfy.example", ["Erithacus rubecula"], 1800, Clock(),
                    post=lambda t, b: sent.append(t), new_today=True)
    tit = ("2026-12-25T10:30:00", 12.0, 30, "Great tit", "Parus major", 61.0)
    assert n(tit)
    assert not n(tit)                                                     # same day again
    assert not n(("2026-12-25T10:31:00", 5.0, 9, "Unknown", "Parus major", 20.0))
    assert n(("2026-12-25T10:32:00", 5.0, 9, "Squirrel", "Squirrel", 82.0))
    assert n(("2026-12-26T08:00:00", 5.0, 9, "Great tit", "Parus major", 55.0))  # next day
    for th in threading.enumerate():
        if th is not threading.current_thread() and th.daemon:
            th.join(1)
    assert sent == ["New today: Great tit", "New today: Squirrel", "New today: Great tit"], sent


def test_ground_box_ignores_the_feeder_box_inside_it():
    ground = (560, 600, 1780, 1075)
    m = bf.Motion(ground, 28, 300, 0.35, exclude=ZONE)
    bg = scene()
    m(bg)
    assert m(with_bird(bg, 1000, 620)) is None                 # in the feeder box: not ours
    box = m(with_bird(bg, 1400, 980, size=40))                 # rat at the patio edge
    assert box is not None and 1395 <= box[0] <= 1405 and 975 <= box[1] <= 985, box


def test_ground_visit_is_tagged_and_files_do_not_clash():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    clock = Clock()
    feeder = bf.Visits(db, lambda img: ("Parus major", 70, 0), 6, 40, tmp, clock, min_frames=1)
    ground = bf.Visits(db, lambda img: ("Turdus merula", 65, 0), 6, 40, tmp, clock, min_frames=1,
                       zone="ground")
    f = scene()
    feeder.feed(f, (900, 500, 930, 530))
    ground.feed(f, (1400, 980, 1440, 1020))
    feeder.close(), ground.close()
    rows = db.execute("SELECT label, zone, crop FROM visits ORDER BY zone").fetchall()
    assert [(r[0], r[1]) for r in rows] == [("Great tit", "feeder"), ("Blackbird", "ground")], rows
    assert rows[0][2] != rows[1][2] and "-ground-" in rows[1][2]


def test_night_logs_movement_without_naming_and_keeps_the_biggest_frame():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    clock = Clock()
    v = bf.Visits(db, None, 6, 40, tmp, clock, zone="ground")
    grey = np.full((bf.H, bf.W, 3), 90, np.uint8)
    for size in (20, 60, 30):
        v.feed(grey, (1400, 980, 1400 + size, 980 + size // 2))
        clock.t += 0.4
    clock.t += 7
    v.feed(grey, None)
    label, species, score, zone, crop = db.execute(
        "SELECT label, species, score, zone, crop FROM visits").fetchone()
    assert (label, species, score, zone) == ("Night movement", "", 0.0, "ground")
    from PIL import Image
    assert Image.open(os.path.join(tmp, crop)).size[0] == 96   # 60 px box x 1.6: the biggest
    v2 = bf.Visits(db, None, 6, 40, tmp, clock)
    v2.feed(grey, (1, 1, 30, 30))
    assert v2.close() is None                                  # one frame: flicker


def test_old_database_gains_zone_column():
    import sqlite3
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "old.db")
    old = sqlite3.connect(path)
    old.execute("""CREATE TABLE visits (id INTEGER PRIMARY KEY, start TEXT, seconds REAL,
        frames INTEGER, label TEXT, species TEXT, score REAL, background REAL, crop TEXT, full TEXT)""")
    old.execute("INSERT INTO visits (start, label) VALUES ('2026-12-25T09:00:00', 'Great tit')")
    old.commit(), old.close()
    db = bf.open_db(path)
    assert db.execute("SELECT zone FROM visits").fetchone() == ("feeder",)
    bf.open_db(path)                                           # second open: no error


def test_night_push_is_quiet_and_rationed():
    import threading
    sent, clock = [], Clock()
    n = bf.Notifier("topic", "https://ntfy.example", [], 1800, clock,
                    post=lambda t, b, quiet=False: sent.append((t, b, quiet)),
                    new_today=True, night_cooldown_s=1800)
    mv = ("2026-12-25T02:10:00", 9.0, 20, "Night movement", "", 0.0, 0, "a", "b", "ground")
    assert n(mv)
    assert not n(mv)                                           # within 30 min
    clock.t += 1801
    assert n(mv)
    assert not bf.Notifier("topic", "https://ntfy.example", [], 1800, clock,
                           post=lambda *a: None, new_today=True)(mv)   # night pushes off
    for th in threading.enumerate():
        if th is not threading.current_thread() and th.daemon:
            th.join(1)
    assert sent[0] == ("Movement at night",
                       "Movement on the ground at 02:10, 9s. Picture on the feeder page.", True), sent


def test_no_pushes_outside_the_hours():
    import threading
    sent = []
    n = bf.Notifier("topic", "https://ntfy.example", ["Erithacus rubecula"], 1800, Clock(),
                    post=lambda t, b, quiet=False: sent.append(t), new_today=True,
                    night_cooldown_s=1800, hours=bf.parse_hours("07:00-23:00"))
    assert not n(("2026-12-26T05:06:00", 4.0, 9, "Night movement", "", 0.0))
    assert not n(("2026-12-26T06:59:00", 5.0, 9, "Robin", "Erithacus rubecula", 70.0))
    assert not n(("2026-12-26T23:00:00", 5.0, 9, "Great tit", "Parus major", 70.0))
    assert n(("2026-12-26T07:00:00", 5.0, 9, "Robin", "Erithacus rubecula", 70.0))  # not "seen" at 06:59
    assert n(("2026-12-26T22:59:00", 5.0, 9, "Great tit", "Parus major", 70.0))
    for th in threading.enumerate():
        if th is not threading.current_thread() and th.daemon:
            th.join(1)
    assert sent == ["Robin spotted", "New today: Great tit"], sent
    assert bf.in_hours("23:30", ("22:00", "06:00")) and not bf.in_hours("12:00", ("22:00", "06:00"))
    assert bf.parse_hours("") is None and bf.parse_hours("junk") is None


def test_sunset_hours():
    from datetime import date
    leeds = (53.8, -1.55)
    winter = bf.sun_time(date(2026, 12, 30), *leeds, rising=False)
    summer = bf.sun_time(date(2026, 6, 21), *leeds, rising=False)   # BST
    assert "15:45" <= winter <= "15:55", winter
    assert "21:35" <= summer <= "21:50", summer
    assert "08:15" <= bf.sun_time(date(2026, 12, 30), *leeds, rising=True) <= "08:30"
    h = bf.parse_hours("08:00-sunset")
    assert h == ("08:00", "sunset")
    assert bf.resolve_hours(h, date(2026, 12, 30), leeds) == ("08:00", winter)
    assert bf.resolve_hours(h, date(2026, 12, 30), None) == ("08:00", "18:00")
    assert bf.sun_location({"SUN_LAT": "", "SUN_LON": ""}) is None
    assert bf.sun_location({"SUN_LAT": "", "SUN_LON": "", "BIRDNET_LAT": "1", "BIRDNET_LON": "2"}) == (1.0, 2.0)
    sent = []
    n = bf.Notifier("topic", "https://ntfy.example", ["Erithacus rubecula"], 0, Clock(),
                    post=lambda t, b, quiet=False: sent.append(t), hours=h, loc=leeds)
    robin = lambda hm: ("2026-12-30 " + hm + ":00", 5, 9, "Robin", "Erithacus rubecula", 90)
    assert not n(robin("07:59")) and not n(robin("16:10"))
    assert n(robin("12:00"))


def test_unknown_on_the_seed_tube_is_not_logged():
    tmp = tempfile.mkdtemp()
    db = bf.open_db(os.path.join(tmp, "t.db"))
    quiet = bf.parse_zones(bf.DEFAULTS["FEEDER_BOXES"])
    tube = (1100, 560, 1170, 690)
    unsure = bf.Visits(db, lambda img: ("Turdus merula", 5, 60), 6, 40, tmp, Clock(),
                       min_frames=1, quiet=quiet)
    unsure.feed(scene(), tube)
    assert unsure.close() is None                     # the tube swaying: dropped
    unsure.feed(scene(), tube)
    unsure.feed(scene(), (1100, 560, 1230, 690))      # moved off the tube: kept
    assert unsure.close()[3] == "Unknown"
    sure = bf.Visits(db, lambda img: ("Cyanistes caeruleus", 60, 0), 6, 40, tmp, Clock(),
                     min_frames=1, quiet=quiet)
    sure.feed(scene(), tube)
    assert sure.close()[3] == "Blue tit"              # a named bird on the tube: kept


def test_night_ignore_boxes():
    rects = bf.parse_zones(bf.DEFAULTS["FEEDER_BOXES"])
    assert len(rects) == 2 and bf.parse_zones("") == []
    # Real boxes from 26 Dec: the glowing seed tube and red feeder are ignored...
    assert bf.inside_any((1100, 560, 1170, 690), rects)
    assert bf.inside_any((948, 530, 982, 603), rects)
    # ...the rat on the patio and the streak across the lens are not.
    assert not bf.inside_any((1072, 957, 1156, 990), rects)
    assert not bf.inside_any((860, 440, 1044, 621), rects)
    # Something that starts on the tube and moves off it still counts.
    assert not bf.inside_any((1100, 560, 1230, 690), rects)


def test_redact():
    assert bf.redact("rtsp://user:secret@1.2.3.4:554/live0 fail") == "rtsp://***@1.2.3.4:554/live0 fail"


def test_stalled_stream_is_reopened():
    # A fake ffmpeg that sends one frame and then hangs, as a camera dropping off Wi-Fi does.
    import stat, time
    d = tempfile.mkdtemp()
    fake = os.path.join(d, "ffmpeg")
    with open(fake, "w") as f:
        f.write("#!/usr/bin/env python3\nimport sys, time\n"
                f"sys.stdout.buffer.write(bytes({bf.W * bf.H * 3})); sys.stdout.flush()\n"
                "time.sleep(600)\n")
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    path, os.environ["PATH"] = os.environ["PATH"], d + os.pathsep + os.environ["PATH"]
    try:
        gen = bf.frames("rtsp://x", 1, stall=2, retry=0)
        t0 = time.time()
        next(gen)
        next(gen)  # only arrives if the hung ffmpeg was killed and a new one started
        assert 1.5 < time.time() - t0 < 10, time.time() - t0
        gen.close()
    finally:
        os.environ["PATH"] = path


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} passed")
