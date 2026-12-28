#!/usr/bin/env python3
"""Offline checks for the review page.  Run: .venv/bin/python test_review.py"""
import http.client
import os
import tempfile
import threading
import urllib.parse
from http.server import ThreadingHTTPServer

import review

passed = 0


def check(name, cond):
    global passed
    assert cond, name
    passed += 1


def fixture():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "birds.db")
    db = review.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS visits (
        id INTEGER PRIMARY KEY, start TEXT, seconds REAL, frames INTEGER, label TEXT,
        species TEXT, score REAL, background REAL, crop TEXT, full TEXT,
        zone TEXT NOT NULL DEFAULT 'feeder')""")
    rows = [("2026-12-26T10:00:00", "Woodpigeon", "ground"),
            ("2026-12-26T10:05:00", "Collared dove", "feeder"),
            ("2026-12-26T10:06:00", "Unknown", "feeder"),
            ("2026-12-26T21:00:00", "Night movement", "ground"),
            ("2026-12-26T11:00:00", "<b>x", "feeder"),
            ("2026-12-27T09:00:00", "Magpie", "feeder")]
    for start, label, zone in rows:
        db.execute("INSERT INTO visits (start, seconds, frames, label, species, score,"
                   " background, crop, full, zone) VALUES (?, 4, 9, ?, 'Sp', 50, 3, ?, ?, ?)",
                   (start, label, f"d/{start[11:13]}-crop.jpg", f"d/{start[11:13]}-full.jpg", zone))
    db.commit()
    audio = os.path.join(tmp, "audio")
    os.makedirs(audio)
    with open(os.path.join(audio, "20261226-0745.txt"), "w") as f:
        f.write("20261226-0745.wav: 90.0 min, confidence >= 50%\n"
                "  Common Magpie                  51 clips  best 99%  07:45-09:13\n"
                "  Grey Heron                      1 clips  best 53%  08:52-08:52\n")
    snaps = os.path.join(tmp, "snapshots", "d")
    os.makedirs(snaps)
    with open(os.path.join(snaps, "10-crop.jpg"), "wb") as f:
        f.write(b"\xff\xd8jpeg")
    with open(os.path.join(tmp, "secret.txt"), "w") as f:
        f.write("no")
    return tmp, path, db, audio


tmp, path, db, audio = fixture()

page = review.render(db, "2026-12-26", audio=audio)
check("named sightings are shown", "Woodpigeon" in page and "Collared dove" in page)
check("Unknowns and night are hidden by default, and counted",
      "Show Unknown &amp; night (2)" in page and ">Night movement<" not in page)
check("names are escaped", "&lt;b&gt;x" in page and "<b>x" not in page)
check("the dawn chorus is shown", "Common Magpie" in page and "51 clips" in page)
check("a weak song match is marked", "class='weak'><td>Grey Heron" in page)
check("another day's sightings are not", "Magpie</div>" not in page)

page = review.render(db, "2026-12-26", show_all=True, audio=audio)
check("asking shows them", ">Night movement<" in page and ">Unknown<" in page)

page = review.render(db, "2026-12-26", zone="ground", audio=audio)
check("the patio filter keeps only the patio", "Woodpigeon" in page
      and "Collared dove</div>" not in page)

dove = db.execute("SELECT id FROM visits WHERE label = 'Collared dove'").fetchone()[0]
review.correct(db, dove, "Woodpigeon")
page = review.render(db, "2026-12-26", audio=audio)
check("a correction changes the name and the count",
      "Woodpigeon <b>2</b>" in page and "logged as <s>Collared dove</s>" in page)
check("the logged row itself is untouched",
      db.execute("SELECT label FROM visits WHERE id = ?", (dove,)).fetchone()[0]
      == "Collared dove")
review.correct(db, dove, review.NOT_ANIMAL)
page = review.render(db, "2026-12-26", audio=audio)
check("'Not an animal' joins the hidden ones", "Show Unknown &amp; night (3)" in page)
review.correct(db, dove, "")
page = review.render(db, "2026-12-26", audio=audio)
check("undo restores the logged name", "Collared dove <b>1</b>" in page)

check("a named sighting offers a Right button", "&#10003; Right</button>" in page)
wp = db.execute("SELECT id FROM visits WHERE label = 'Woodpigeon'").fetchone()[0]
review.correct(db, wp, "Woodpigeon")
page = review.render(db, "2026-12-26", audio=audio)
card = page[page.index(f"id=v{wp}>"):]
card = card[:card.index("</div></div>") if "</div></div>" in card else 2000]
check("confirming shows a tick, not a correction",
      "&#10003; confirmed" in card and "logged as" not in card and "fixed" not in card[:400])
check("and the count is unchanged", "Woodpigeon <b>1</b>" in page)

page = review.render(db, "2026-12-26", only="Woodpigeon", audio=audio)
check("a species chip filters the photos", "Sightings (1)" in page)

# Over HTTP: pictures only from snapshots, and a correction by form.
handler = review.make_handler(path, os.path.join(tmp, "snapshots"), audio)
srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]


def get(url):
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request("GET", url)
    r = c.getresponse()
    return r.status, r.read()


check("a picture is served", get("/snap/d/10-crop.jpg") == (200, b"\xff\xd8jpeg"))
check("nothing outside snapshots is", get("/snap/../secret.txt")[0] == 404
      and get("/snap/%2e%2e/secret.txt")[0] == 404)
check("a bad day falls back to today", get("/?day=nonsense")[0] == 200)

c = http.client.HTTPConnection("127.0.0.1", port)
body = urllib.parse.urlencode({"id": dove, "label": "Stock dove",
                               "back": "/?day=2026-12-26&zone=feeder"})
c.request("POST", "/correct", body, {"Content-Type": "application/x-www-form-urlencoded"})
r = c.getresponse()
check("a correction by form redirects back to the photo",
      (r.status, r.getheader("Location")) == (303, f"/?day=2026-12-26&zone=feeder#v{dove}"))
r.read()
check("and is saved", db.execute("SELECT label FROM corrections WHERE visit_id = ?",
                                 (dove,)).fetchone()[0] == "Stock dove")
c.request("POST", "/correct", urllib.parse.urlencode(
    {"id": dove, "label": "x", "back": "https://example.com/"}),
    {"Content-Type": "application/x-www-form-urlencoded"})
r = c.getresponse()
check("it never redirects off the page", r.getheader("Location") == f"/#v{dove}")
r.read()
srv.shutdown()

print(f"{passed} passed")
