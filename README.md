# Bird feeder logger

Watches the eufy backyard camera's RTSP stream, spots movement in a box around
the feeders, identifies the bird with Google's AIY birds model (on the Mac, no
cloud), and logs one row per visit with a close-up, in `birds.db`.

    ./run.sh                     # start (keeps the Mac awake; lid open, on power). Ctrl+C stops.
    open http://127.0.0.1:8100   # today's visits; click a picture for the full frame
    .venv/bin/python birdfeeder.py --zone-check   # snapshots/zone.jpg with the watch box drawn
    .venv/bin/python test_birdfeeder.py           # offline tests

Settings live in `.env` (gitignored): `RTSP_URL`, and optionally `ZONE`, `FPS`,
`DIFF`, `MIN_PIXELS`, `MAX_FRACTION`, `END_AFTER`, `MIN_SCORE`, `PORT`, and `NTFY_TOPIC`
(+ `NOTIFY_SPECIES`, `NOTIFY_COOLDOWN_MIN`) for a phone push when a robin is seen (see the
defaults at the top of `birdfeeder.py`).

Two boxes are watched: `ZONE` (the feeders) and `GROUND_ZONE` (bark, lawn and patio
edge, with the feeder box cut out; `GROUND_MIN_PIXELS` is higher because grass moves).
Each visit records which box it was in. At night (infrared, grey picture) nothing can
be named, so both boxes log "Night movement" with a picture, and `NOTIFY_NIGHT` sends a
low-priority push at most every `NIGHT_COOLDOWN_MIN` (30) minutes. `NIGHT=0` skips night.

Visits below `MIN_SCORE`% confidence
are logged as "Unknown" with the model's best guess alongside, unless Google's general
MobileNet V2 model names one of this garden's animals (cat, squirrel, or "rat or mouse";
ImageNet has no rat class, so that one is a guess) at ANIMAL_SURE (50%) or more.

Setup: `brew install ffmpeg`; `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`;
model from Kaggle `google/aiy/tfLite/vision-classifier-birds-v1` -> `model/aiy_birds_v1.tflite`,
labels from gstatic `aiy_birds_V1_labelmap.csv` -> `model/labels.csv`.
