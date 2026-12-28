#!/bin/sh
# Start the logger, the daily dawn recorder and the review page, unless already running.
# Run at login by the "Bird feeder" app (start.sh --wait), so that macOS lets
# them reach the camera on the home network.
cd "$(dirname "$0")" || exit 1
export PATH=/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') start.sh: $*" >> start.log; }

if pgrep -if 'python birdfeeder.py' >/dev/null; then
  log "logger already running"
else
  log "starting logger"
  nohup caffeinate -is .venv/bin/python birdfeeder.py >> birdfeeder.log 2>&1 < /dev/null &
fi
if pgrep -f 'record_dawn.sh daily' >/dev/null; then
  log "dawn recorder already running"
else
  log "starting dawn recorder"
  nohup caffeinate -is /bin/sh ./record_dawn.sh daily 07:15 09:00 >> audio/dawn.log 2>&1 < /dev/null &
fi
if pgrep -if 'python review.py' >/dev/null; then
  log "review page already running"
else
  log "starting review page"
  nohup .venv/bin/python review.py >> review.log 2>&1 < /dev/null &
fi
# With --wait, stay as their parent: macOS ends an app's background
# children when the app quits, so the login app must not quit.
[ "$1" = "--wait" ] && wait
exit 0
