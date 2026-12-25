#!/bin/sh
# Watch the feeder, keeping the Mac awake (lid must stay open). Ctrl+C to stop.
cd "$(dirname "$0")"
export PATH=/opt/homebrew/bin:$PATH
exec caffeinate -is .venv/bin/python birdfeeder.py "$@" 2>&1 | tee -a birdfeeder.log
