# Bird feeder logger

Watches the eufy backyard camera's RTSP stream, spots movement in a box around
the feeders, identifies the bird with Google's AIY birds model (on the Mac, no
cloud), and logs one row per visit with a close-up, in `birds.db`.

    ./run.sh                     # start (keeps the Mac awake; lid open, on power). Ctrl+C stops.
    open http://127.0.0.1:8100   # today's visits; click a picture for the full frame
    .venv/bin/python birdfeeder.py --zone-check   # snapshots/zone.jpg with the watch box drawn
    .venv/bin/python test_birdfeeder.py           # offline tests

Settings live in `.env` (gitignored): `RTSP_URL`, and optionally `ZONE`, `FPS`,
`DIFF`, `MIN_PIXELS`, `MAX_FRACTION`, `END_AFTER`, `MIN_SCORE`, `PORT` (see the
defaults at the top of `birdfeeder.py`).

Night (infrared, grey picture) is skipped. Visits below `MIN_SCORE`% confidence
are logged as "Unknown bird" with the model's best guess alongside.

Setup: `brew install ffmpeg`; `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`;
model from Kaggle `google/aiy/tfLite/vision-classifier-birds-v1` -> `model/aiy_birds_v1.tflite`,
labels from gstatic `aiy_birds_V1_labelmap.csv` -> `model/labels.csv`.
