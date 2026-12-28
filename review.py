#!/usr/bin/env python3
"""A page for reviewing what the bird feeder camera logged, and correcting it.

    .venv/bin/python review.py            # http://127.0.0.1:8100

Pick a day, see the counts by species, the photos, and that morning's dawn chorus
(BirdNET, from audio/*.txt). A wrong name can be corrected on the photo: corrections
go in their own table in birds.db (the logger's rows are never changed), and the
counts use them. "Right" marks a name as checked and correct, so accuracy can
be measured, not guessed from silence. Unknowns and night movement are hidden unless asked for.

Settings in .env: REVIEW_PORT (8100), REVIEW_BIND (127.0.0.1; 0.0.0.0 to open
it from a phone on the home network -- there is no password).
Standard library only.
"""
import http.server
import os
import re
import sqlite3
import urllib.parse
from datetime import date, datetime, timedelta
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "birds.db")
SNAPS = os.path.join(HERE, "snapshots")
AUDIO = os.path.join(HERE, "audio")

NOT_ANIMAL = "Not an animal"
HIDDEN = {"Unknown", "Unknown bird", "Night movement", NOT_ANIMAL}
PLACES = {"feeder": "Feeder", "ground": "Patio"}
EXTRA_NAMES = [NOT_ANIMAL, "Woodpigeon", "Feral pigeon", "Collared dove", "Magpie",
               "Blackbird", "Robin", "Blue tit", "Great tit", "House sparrow",
               "Starling", "Dunnock", "Chaffinch", "Goldfinch", "Greenfinch",
               "Jackdaw", "Carrion crow", "Jay", "Rat or mouse", "Squirrel", "Cat", "Fox"]


def load_env():
    cfg = {"REVIEW_PORT": "8100", "REVIEW_BIND": "127.0.0.1"}
    path = os.path.join(HERE, ".env")
    if os.path.exists(path):
        for line in open(path):
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#"):
                cfg[k.strip()] = v.strip().strip('"')
    cfg.update({k: v for k, v in os.environ.items() if k.startswith("REVIEW_")})
    return cfg


def connect(path=DB):
    db = sqlite3.connect(path, timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS corrections (
        visit_id INTEGER PRIMARY KEY, label TEXT NOT NULL, at TEXT NOT NULL)""")
    return db


def correct(db, visit_id, label):
    """Set a visit's corrected name; a blank label removes the correction."""
    label = (label or "").strip()[:60]
    if label:
        db.execute("INSERT OR REPLACE INTO corrections VALUES (?, ?, ?)",
                   (visit_id, label, datetime.now().isoformat(timespec="seconds")))
    else:
        db.execute("DELETE FROM corrections WHERE visit_id = ?", (visit_id,))
    db.commit()


def visits(db, day):
    """The day's visits, newest first, each with the name to believe."""
    rows = db.execute(
        "SELECT v.id, v.start, v.seconds, v.label, v.species, v.score, v.crop, v.full,"
        " v.zone, c.label FROM visits v LEFT JOIN corrections c ON c.visit_id = v.id"
        " WHERE v.start LIKE ? ORDER BY v.start DESC", (f"{day}%",)).fetchall()
    keys = ("id", "start", "seconds", "label", "species", "score", "crop", "full",
            "zone", "fixed")
    out = []
    for r in rows:
        v = dict(zip(keys, r))
        v["name"] = v["fixed"] or v["label"]
        out.append(v)
    return out


def days(db):
    return [d for (d,) in db.execute(
        "SELECT DISTINCT substr(start, 1, 10) FROM visits ORDER BY 1 DESC")]


def names(db):
    seen = [n for (n,) in db.execute(
        "SELECT label FROM visits UNION SELECT label FROM corrections")]
    return sorted(set(EXTRA_NAMES) | (set(seen) - {"Unknown", "Unknown bird",
                                                    "Night movement"}))


LINE = re.compile(r"^\s+(.+?)\s+(\d+) clips\s+best (\d+)%\s+(\S+)\s*$")


def dawn(day, audio=AUDIO):
    """[(file header, [(species, clips, best %, times)])] for that day's recordings."""
    stamp = day.replace("-", "")
    out = []
    if not os.path.isdir(audio):
        return out
    for name in sorted(os.listdir(audio)):
        if name.startswith(stamp) and name.endswith(".txt"):
            lines = open(os.path.join(audio, name), errors="replace").read().splitlines()
            rows = [(m[1], int(m[2]), int(m[3]), m[4]) for m in map(LINE.match, lines) if m]
            out.append((lines[0] if lines else name, rows))
    return out


# ---------------------------------------------------------------- page

CSS = """
:root{--bg:#f5f4ef;--card:#fff;--ink:#1f2328;--muted:#6a6f76;--line:#e2e0d8;
--accent:#2f6f4f;--fix:#b4561b}
*{box-sizing:border-box}body{margin:0;font:15px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 18px}
h1{font-size:20px;margin:0 0 8px}h2{font-size:16px;margin:22px 0 8px}
main{padding:0 18px 40px;max-width:1400px}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
a{color:var(--accent);text-decoration:none}
.chip{display:inline-block;padding:4px 10px;border:1px solid var(--line);border-radius:999px;background:var(--card);color:var(--ink);font-size:14px}
.chip.on{background:var(--accent);border-color:var(--accent);color:#fff}
.chip b{font-variant-numeric:tabular-nums}
.nav a{font-size:18px;padding:0 8px}
select{font:inherit;padding:3px 6px;border-radius:6px;border:1px solid var(--line);background:var(--card)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
.v{background:var(--card);border-radius:10px;padding:8px;box-shadow:0 1px 2px #0001;scroll-margin-top:140px}
.v img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;display:block;background:#ddd}
.v .n{font-weight:600;margin-top:6px}.v .n.fixed{color:var(--fix)}
.v small{display:block;color:var(--muted);font-size:12.5px}
.v s{color:var(--muted)}.v small.ok{color:var(--accent);font-weight:600}
.v button.ok{color:var(--accent);font-weight:600}
.v form{display:flex;gap:4px;margin-top:6px}
.v input{flex:1;min-width:0;font:inherit;font-size:13px;padding:3px 6px;border:1px solid var(--line);border-radius:6px}
.v button{font:inherit;font-size:12.5px;padding:3px 8px;border:1px solid var(--line);border-radius:6px;background:#f2f1ec;cursor:pointer}
.v .quick{display:flex;gap:4px;margin-top:4px}
.dawn{background:var(--card);border-radius:10px;padding:10px 14px;max-width:640px}
.dawn table{border-collapse:collapse;width:100%}.dawn td{padding:2px 8px 2px 0;font-variant-numeric:tabular-nums}
.dawn td.r{text-align:right}.dawn .weak td{color:var(--muted)}
.muted{color:var(--muted)}.empty{color:var(--muted);padding:20px 0}
"""


def link(params, **change):
    q = {**params, **change}
    q = {k: v for k, v in q.items() if v not in ("", None, "0")}
    return "/?" + urllib.parse.urlencode(q)


def render(db, day, zone="", show_all=False, only="", audio=AUDIO):
    all_days = days(db)
    rows = visits(db, day)
    if zone:
        rows = [v for v in rows if v["zone"] == zone]
    params = {"day": day, "zone": zone, "all": "1" if show_all else "", "only": only}

    counts = {}
    for v in rows:
        counts[v["name"]] = counts.get(v["name"], 0) + 1
    hidden_n = sum(n for k, n in counts.items() if k in HIDDEN)
    shown = [v for v in rows if show_all or v["name"] not in HIDDEN]
    if only:
        shown = [v for v in shown if v["name"] == only]

    d = date.fromisoformat(day)
    prev_day, next_day = (d - timedelta(days=1)).isoformat(), (d + timedelta(days=1)).isoformat()
    title = f"{d:%a} {d.day} {d:%b %Y}"
    out = [f"<!doctype html><html lang=en><meta charset=utf-8>"
           f"<meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>Bird feeder &middot; {title}</title><style>{CSS}</style><header>"]
    out.append(f"<h1>Bird feeder &middot; {title}</h1><div class='row nav'>"
               f"<a href='{link(params, day=prev_day, only='')}' aria-label='Previous day'>&lsaquo;</a>"
               f"<form method=get style='display:inline'>"
               f"<select name=day onchange='this.form.submit()'>"
               + "".join(f"<option{' selected' if x == day else ''}>{x}</option>"
                         for x in ([day] if day not in all_days else []) + all_days)
               + f"</select>"
               + "".join(f"<input type=hidden name={k} value='{escape(v)}'>"
                         for k, v in params.items() if k != "day" and v)
               + f"</form>"
               f"<a href='{link(params, day=next_day, only='')}' aria-label='Next day'>&rsaquo;</a>"
               f"<span style='width:14px'></span>")
    for key, text in (("", "Everywhere"), ("feeder", "Feeder"), ("ground", "Patio")):
        out.append(f"<a class='chip{' on' if zone == key else ''}' "
                   f"href='{link(params, zone=key, only='')}'>{text}</a>")
    out.append(f"<span style='width:14px'></span><a class='chip{' on' if show_all else ''}' "
               f"href='{link(params, all='' if show_all else '1', only='')}'>"
               f"{'Hide' if show_all else 'Show'} Unknown &amp; night ({hidden_n})</a></div>")
    named = sorted(((k, n) for k, n in counts.items() if show_all or k not in HIDDEN),
                   key=lambda kv: (-kv[1], kv[0]))
    out.append("<div class=row style='margin-top:8px'>"
               f"<a class='chip{' on' if not only else ''}' href='{link(params, only='')}'>"
               f"All <b>{len([v for v in rows if show_all or v['name'] not in HIDDEN])}</b></a>"
               + "".join(f"<a class='chip{' on' if only == k else ''}' href='{link(params, only=k)}'>"
                         f"{escape(k)} <b>{n}</b></a>" for k, n in named)
               + "</div></header><main>")

    for header, chorus in dawn(day, audio):
        out.append(f"<h2>Dawn chorus</h2><div class=dawn><div class=muted>{escape(header)}</div>")
        if chorus:
            out.append("<table>" + "".join(
                f"<tr class='{'weak' if best < 70 else ''}'><td>{escape(sp)}</td>"
                f"<td class=r>{clips} clip{'s' if clips != 1 else ''}</td>"
                f"<td class=r>best {best}%</td><td>{escape(times)}</td></tr>"
                for sp, clips, best, times in chorus) + "</table>"
                "<div class=muted style='margin-top:6px'>Grey: under 70%, often wrong."
                "</div>")
        out.append("</div>")

    out.append(f"<h2>Sightings ({len(shown)})</h2>")
    if not shown:
        out.append("<p class=empty>Nothing to show for this day"
                   + ("" if show_all or not hidden_n else
                      f" &mdash; {hidden_n} Unknown or night sightings are hidden") + ".</p>")
    out.append("<div class=grid>")
    back = link(params)
    for v in shown:
        guess = (f" &middot; model {escape(v['species'])} {v['score']:.0f}%"
                 if v["species"] else "")
        confirmed = v["fixed"] == v["label"]
        was = ("<small class=ok>&#10003; confirmed</small>" if confirmed else
               f"<small>logged as <s>{escape(v['label'])}</s></small>" if v["fixed"] else "")
        undo = (f"<button name=label value=''>Undo</button>" if v["fixed"] else "")
        right = ("" if v["fixed"] or v["label"] in HIDDEN else
                 f"<button name=label value='{escape(v['label'])}' class=ok>&#10003; Right</button>")
        quick = right + ("" if v["name"] == NOT_ANIMAL else
                         f"<button name=label value='{NOT_ANIMAL}'>{NOT_ANIMAL}</button>")
        out.append(
            f"<div class=v id=v{v['id']}>"
            f"<a href='/snap/{escape(urllib.parse.quote(v['full']))}' target=_blank>"
            f"<img loading=lazy src='/snap/{escape(urllib.parse.quote(v['crop']))}' alt=''></a>"
            f"<div class='n{' fixed' if v['fixed'] and not confirmed else ''}'>{escape(v['name'])}</div>{was}"
            f"<small>{v['start'][11:16]} &middot; {PLACES.get(v['zone'], escape(v['zone']))}"
            f" &middot; {v['seconds']:.0f}s{guess}</small>"
            f"<form method=post action=/correct>"
            f"<input type=hidden name=id value={v['id']}>"
            f"<input type=hidden name=back value='{escape(back)}'>"
            f"<input name=label list=names placeholder='Correct name' aria-label='Correct name'>"
            f"<button>Save</button></form>"
            f"<form method=post action=/correct class=quick>"
            f"<input type=hidden name=id value={v['id']}>"
            f"<input type=hidden name=back value='{escape(back)}'>{quick}{undo}</form></div>")
    out.append("</div><datalist id=names>"
               + "".join(f"<option value='{escape(n)}'>" for n in names(db))
               + "</datalist></main></html>")
    return "".join(out)


def make_handler(db_path=DB, snaps=SNAPS, audio=AUDIO):
    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self, body, ctype="text/html; charset=utf-8", status=200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if ctype.startswith("text")
                             else "max-age=86400")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            if url.path.startswith("/snap/"):
                rel = urllib.parse.unquote(url.path[6:])
                path = os.path.realpath(os.path.join(snaps, rel))
                if (not path.startswith(os.path.realpath(snaps) + os.sep)
                        or not os.path.isfile(path)):
                    return self.send_error(404)
                with open(path, "rb") as f:
                    return self.send(f.read(), "image/jpeg")
            if url.path != "/":
                return self.send_error(404)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            day = q.get("day", "")
            try:
                date.fromisoformat(day)
            except ValueError:
                day = date.today().isoformat()
            zone = q.get("zone", "") if q.get("zone") in PLACES else ""
            db = connect(db_path)
            try:
                page = render(db, day, zone, q.get("all") == "1", q.get("only", ""), audio)
            finally:
                db.close()
            self.send(page.encode())

        def do_POST(self):
            if self.path != "/correct":
                return self.send_error(404)
            n = min(int(self.headers.get("Content-Length") or 0), 4096)
            form = {k: v[0] for k, v in urllib.parse.parse_qs(
                self.rfile.read(n).decode(errors="replace"), keep_blank_values=True).items()}
            try:
                visit_id = int(form.get("id", ""))
            except ValueError:
                return self.send_error(400)
            db = connect(db_path)
            try:
                correct(db, visit_id, form.get("label", ""))
            finally:
                db.close()
            back = form.get("back", "/")
            if not back.startswith("/?") and back != "/":
                back = "/"
            self.send_response(303)
            self.send_header("Location", f"{back}#v{visit_id}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    return Handler


def main():
    cfg = load_env()
    bind, port = cfg["REVIEW_BIND"], int(cfg["REVIEW_PORT"])
    connect().close()
    srv = http.server.ThreadingHTTPServer((bind, port), make_handler())
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} review page at http://{bind}:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
