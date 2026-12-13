#!/bin/bash
# Live "only listening after her name" check (rhY 2026-12-11). Speaks lines through VoxaTest's edge-playback and judges Voxa's
# action log: narration without "Voxa" must produce NO request; a short follow-up right after a reply MUST; "go offline" must stop
# listening without locking the screen. Results: not-addressed.txt
D=/home/rhy/voxatest-night; A=/home/rhy/.var/app/io.github.crhy.voxa/.local/state/voxa/actions.jsonl; O=$D/not-addressed.txt
say_line() { local f=/home/rhy/voxatest-night/tts/line-$$.mp3; flatpak run --user --filesystem=/home/rhy/voxatest-night/tts --command=edge-tts io.github.crhy.voxatest --voice en-US-GuyNeural --text "$1" --write-media $f >/dev/null 2>&1 && flatpak run --user --filesystem=/home/rhy/voxatest-night/tts --command=ffplay io.github.crhy.voxatest -nodisp -autoexit -loglevel error $f >/dev/null 2>&1; rm -f $f; }
n() { wc -l < $A; }
check() { local want=$1 label=$2 before=$3; sleep "${4:-14}"; local got=$(( $(n) - before ))
  if [ "$want" = none ] && [ "$got" -eq 0 ]; then r=PASS; elif [ "$want" = some ] && [ "$got" -gt 0 ]; then r=PASS; else r=FAIL; fi
  echo "$r  $label  (new action-log entries: $got, wanted $want)" >> $O; [ "$got" -gt 0 ] && tail -n $got $A | cut -c1-200 >> $O; }
: > $O; echo "start $(date '+%F %T')" >> $O
b=$(n); say_line "What's happening party people? Rye from Spaced Linux here, and I want to share some of the new features."; check none "1 cold narration, no wake word" $b
b=$(n); say_line "Voxa, what time is it?"; check some "2a command (setup)" $b 10
b=$(n); sleep 3; say_line "And it also matched the skybox to each theme as well, so that is a new thing, and this app can do almost anything on the desktop for me."; check none "2b long narration inside the follow-up window" $b
b=$(n); say_line "Okay, I had to pause her manually. Anyway, I have been doing a lot of work on her and she has come a long way."; check none "3 third-person narration" $b
b=$(n); say_line "Voxa, what is the date today?"; check some "4a command (setup)" $b 5
b=$(n); sleep 2; say_line "And what time is it?"; check some "4b short follow-up without the wake word (must answer)" $b
b=$(n); say_line "Voxa, go offline."; sleep 12
mics=$(pactl list source-outputs | grep -c 'application.name = "voxa.py"'); lock=$(mate-screensaver-command -q 2>/dev/null | head -1)
[ "$mics" -eq 0 ] && echo "PASS  5a go offline stopped listening (voxa mic streams: 0)" >> $O || echo "FAIL  5a go offline: voxa mic streams still $mics" >> $O
echo "$lock" | grep -qi "is active" && echo "FAIL  5b go offline locked the screen ($lock)" >> $O || echo "PASS  5b screen not locked ($lock)" >> $O
echo "end $(date '+%F %T'): $(grep -c '^PASS' $O) passed, $(grep -c '^FAIL' $O) failed" >> $O
