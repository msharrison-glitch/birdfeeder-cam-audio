# Bird feeder camera: visits, species and birdsong

A garden bird feeder logger for any IP camera that streams over RTSP (or anything
else ffmpeg can open). It watches the feeder and the ground beneath it, names each
visitor with on-device models, keeps a close-up of every visit, and serves a small
web page of the day's sightings. Everything runs locally: no cloud service, no
account, and no picture leaves the machine.

- **Visits:** motion in a box around the feeders becomes one row per visit in SQLite,
  with a close-up and the full frame.
- **Birds:** Google's AIY birds model, limited to a list of UK garden species.
- **Other animals:** MobileNet V2 names cats, squirrels and rats when it is sure.
- **Ground and night:** a second box covers the patio in front; in the infrared picture
  at night both boxes log "Night movement" with a picture.
- **Phone alerts (optional):** an ntfy push for chosen species (a robin, say), the
  first sighting of anything each day, and movement at night.
- **Birdsong (experimental):** BirdNET identifies species from the camera's microphone.

**Cameras.** Built and tested with a eufy floodlight camera (enable RTSP in the eufy
app), but nothing is eufy-specific: any stream ffmpeg reads will do. Frames are
scaled to 1920x1080, so the box coordinates are in that frame; a camera that is not
16:9 is stretched, so place the boxes with `--zone-check`. Night detection assumes
the infrared picture is grey, as it is on most cameras. Birdsong needs the stream
to carry audio.

**Platform.** Developed on macOS with Python 3.9. `run.sh` uses macOS's `caffeinate`
to stop the Mac sleeping; on Linux run `python birdfeeder.py` directly.

**Adapting it.** The species list (`COMMON`) and the animal list (`ANIMAL_CLASSES`)
at the top of `birdfeeder.py` are for one UK garden: edit them for yours.

## Running it

    ./run.sh                     # start (keeps the Mac awake; lid open, on power). Ctrl+C stops.
    .venv/bin/python review.py   # then open http://127.0.0.1:8100 (see "Reviewing" below)
    .venv/bin/python birdfeeder.py --zone-check   # snapshots/zone.jpg with the watch box drawn
    .venv/bin/python test_birdfeeder.py           # offline tests

Settings live in `.env` (gitignored): `RTSP_URL`, and optionally `ZONE`, `FPS`,
`DIFF`, `MIN_PIXELS`, `MAX_FRACTION`, `END_AFTER`, `MIN_SCORE`, and `NTFY_TOPIC`
(+ `NOTIFY_SPECIES`, `NOTIFY_COOLDOWN_MIN`) for a phone push when a robin is seen (see the
defaults at the top of `birdfeeder.py`).

## Reviewing

`review.py` serves a page at http://127.0.0.1:8100: pick a day, see the counts by
species, the photos (click one for the full frame), and that morning's dawn chorus.
Unknowns and night movement are hidden unless you ask for them. A wrong name can be
corrected on its photo, or marked "Not an animal"; corrections are kept in their own
table in `birds.db` (the logged rows are never changed) and the counts use them.
`REVIEW_BIND=0.0.0.0` in `.env` opens it to the home network (there is no password).

`start.sh` starts the logger, the daily dawn recording and the review page, skipping any
already running. On macOS it is run at login by a small app (`start.sh --wait`): a
background job only gets access to the home network through an app.

Two boxes are watched: `ZONE` (the feeders) and `GROUND_ZONE` (the patio; the lawn is left
out because birds there are too small to name; `GROUND_MIN_PIXELS` is higher for this box).
Each visit records which box it was in. At night (infrared, grey picture) nothing can
be named, so both boxes log "Night movement" with a picture, and `NOTIFY_NIGHT` sends a
low-priority push at most every `NIGHT_COOLDOWN_MIN` (30) minutes. `NIGHT=0` skips night.
At night, movement wholly inside a `FEEDER_BOXES` box (the two feeders, which glow and
flicker in infrared) is ignored, and so is anything in the first `SWITCH_SETTLE_S` (60)
seconds after the camera switches between day and night. By day, an "Unknown" that never
left a feeder box (the seed tube swaying) is not logged; a named bird there still is.
No push is sent outside `NOTIFY_HOURS` (default `07:00-23:00`; blank = any time).

Visits below `MIN_SCORE`% confidence
are logged as "Unknown" with the model's best guess alongside, unless Google's general
MobileNet V2 model names one of this garden's animals (cat, squirrel, or "rat or mouse";
ImageNet has no rat class, so that one is a guess) at ANIMAL_SURE (50%) or more.

Setup: `brew install ffmpeg`; `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`;
model from Kaggle `google/aiy/tfLite/vision-classifier-birds-v1` -> `model/aiy_birds_v1.tflite`,
labels from gstatic `aiy_birds_V1_labelmap.csv` -> `model/labels.csv`.

## Birdsong (experimental)

    .venv/bin/python birdsong.py audio/20261226-0745.wav   # species heard, by BirdNET

Record from the camera's audio with ffmpeg (`-vn -ac 1 -ar 16000`), then run
`birdsong.py` on the WAV. Eufy streams audio at 16 kHz, so nothing above 8 kHz is
heard: high-pitched species (goldcrest, long-tailed tit) are missed.
Model: BirdNET 2.4 TFLite, `BirdNET_v2.4_tflite.zip` from Zenodo record 15050749,
unzipped into `model/birdnet/` (not included here: CC BY-NC-SA 4.0).

## Models and credits

The code is MIT-licensed (see LICENSE); the model files are not covered by it.


- AIY birds V1 (Google), Apache 2.0, from Kaggle.
- MobileNet V2 1.0 224 quant (Google, TensorFlow), Apache 2.0.
- BirdNET 2.4 (K. Lisa Yang Center for Conservation Bioacoustics, Cornell Lab of
  Ornithology, and Chemnitz University of Technology), CC BY-NC-SA 4.0, not bundled.
