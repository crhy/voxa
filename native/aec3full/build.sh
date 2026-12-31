#!/bin/sh
# Build libvoxa_aec3full.so against the webrtc-audio-processing on this system (1.x or 2.x).
# WAP_SRC: that version's source tree (only its headers are used; the library is the system's).
set -eu
cd "$(dirname "$0")"
if pkg-config --exists webrtc-audio-processing-2; then pc=webrtc-audio-processing-2; ver=-DVX_WAP2; else pc=webrtc-audio-processing-1; ver=; fi
: "${WAP_SRC:?set WAP_SRC to the webrtc-audio-processing source tree matching $(pkg-config --modversion $pc)}"
${CXX:-g++} -O2 -fPIC -shared -std=c++17 $ver -DWEBRTC_APM_DEBUG_DUMP=0 -o "${OUT:-libvoxa_aec3full.so}" voxa_aec3full.cc \
  -I"$WAP_SRC/webrtc" -I"$WAP_SRC" $(pkg-config --cflags --libs $pc)
echo "built ${OUT:-libvoxa_aec3full.so} against $pc $(pkg-config --modversion $pc)"
