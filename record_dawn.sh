#!/bin/sh
# Record the dawn chorus from the camera's microphone, then identify it with BirdNET
# and send the list by ntfy (if NTFY_TOPIC is set).
#
#   ./record_dawn.sh now 09:00          record from now until 09:00, once
#   ./record_dawn.sh 07:15 09:00        wait for 07:15, record until 09:00, once
#   ./record_dawn.sh daily 07:15 09:00  every day, 07:15 to 09:00 (runs until killed)
#
# Keep it running with: nohup caffeinate -is ./record_dawn.sh daily >/dev/null 2>&1 &
cd "$(dirname "$0")" || exit 1

wait_for() {  # sleep until the next HH:MM
  t=$(date -j -f "%H:%M:%S" "$1:00" +%s)
  [ "$t" -le "$(date +%s)" ] && t=$((t + 86400))
  sleep $((t - $(date +%s)))
}

record_until() {  # record from now until HH:MM today, then identify
  end=$(date -j -f "%H:%M:%S" "$1:00" +%s)
  secs=$((end - $(date +%s)))
  [ "$secs" -gt 60 ] || return 0
  set -a; . ./.env; set +a
  out=audio/$(date +%Y%m%d-%H%M).wav
  /opt/homebrew/bin/ffmpeg -v error -rtsp_transport tcp -i "$RTSP_URL" -vn -t "$secs" \
    -ac 1 -ar 16000 -c:a pcm_s16le "$out" 2>&1 | sed 's#rtsp://[^ ]*#<url>#g' > "${out%.wav}.err"
  .venv/bin/python birdsong.py "$out" 2>/dev/null | grep -v INFO > "${out%.wav}.txt"
  if [ -n "$NTFY_TOPIC" ]; then
    curl -s -H "Title: Dawn chorus" -H "Tags: bird" -A "birdfeeder/1.0" \
      --data-binary @"${out%.wav}.txt" "${NTFY_SERVER:-https://ntfy.sh}/$NTFY_TOPIC" >/dev/null
  fi
}

case "$1" in
  daily)
    START=${2:-07:15}; END=${3:-09:00}
    while :; do wait_for "$START"; record_until "$END"; done ;;
  now)
    record_until "${2:-09:00}" ;;
  *)
    wait_for "${1:-07:15}"; record_until "${2:-09:00}" ;;
esac
