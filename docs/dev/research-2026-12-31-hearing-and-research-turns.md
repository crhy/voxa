# What the rest of the class does: hearing over playback, and research turns (2026-12-31)

rhY: "For us to be best in class we're going to have to know what the rest of the class is."
This is the survey behind the 0.1.15-rc2 changes to #72 (hearing) and #116 (research turns),
with what was taken from each source and what was measured.

## Talking over her (#72)

**The problem, measured.** On her hearing bench (`python -m voxa.bench`, smoke suite, 52 clips,
seed 0) every canceller cost the user's words when the user spoke over her: the wheel's AEC3 turns
the near end down 28 dB while both talk (double-talk penalty 74.4 points); the neural DTLN default
142.7; no canceller 165.3, because her own voice is then transcribed. Letting raw audio through
whenever a double-talk guard fires (the live AEC3 path until now) was worst: 418.5.

**What others do.**
- *WebRTC AEC3 itself* has the answer: its suppressor has dominant-near-end detection and a
  separate near-end tuning, and upstream spent several commits on "transparent mode" so the
  suppressor backs off when the near end dominates ([config header](https://webrtc.googlesource.com/src/+/main/api/audio/echo_canceller3_config.h),
  ["Utilize dominant nearend functionality to increase transparency"](https://webrtc.googlesource.com/src.git/+/13d392d0e80a5053b4d16cd77974e26d9cc0bc37),
  ["AEC3 tunings to increase transparency"](https://webrtc.googlesource.com/src/+/c007857ab9cc977a21d0099225e520388342c0d4),
  ["Remove echo suppression in transparent mode"](https://webrtc.googlesource.com/src/+/46be80d3498551c8497a4a0e127b395f4f18676f)).
  The `pywebrtc-audio` wheel bakes the config in. **Taken:** `native/aec3full` builds the same AEC3
  from the system's webrtc-audio-processing (1.3 on Debian, 2.1 in the GNOME 50 runtime) with the
  config exposed; `voxa/aec3full.py` loads it. A Rust port with the same config exists
  ([sonora-aec3](https://docs.rs/crate/sonora-aec3/latest/source/src/config.rs)).
- *Targets:* ITU-T P.340 allows 3 dB of near-end loss in double talk; voice-agent projects gate on
  at most 6 dB with 95 % barge-in detection ([AI_friend #244](https://github.com/PALabs-v1/AI_friend/issues/244)).
- *The ICASSP AEC challenges* rank entries by speech-recognition word accuracy in double talk, and
  2023 added a personalized track: 15-25 s of the user's enrolled voice so the model keeps only that
  voice ([2022](https://arxiv.org/pdf/2202.13290), [2023](https://arxiv.org/pdf/2309.12553);
  Microsoft's joint personalized enhancement + AEC with E3Net, [arXiv 2211.02773](https://arxiv.org/pdf/2211.02773.pdf);
  personalized AEC from VoiceFilter/SpeakerBeam, [arXiv 2205.15195](https://arxiv.org/pdf/2205.15195.pdf)).
  **Not taken yet:** no open-source model with weights was confirmed; the next step after rc2.
- *Voice-agent frameworks* do not transcribe through double talk: LiveKit's adaptive interruption
  model tells a real interruption from a backchannel and the agent stops speaking
  ([LiveKit](https://docs.livekit.io/agents/logic/turns/adaptive-interruption-handling/)); Pipecat flushes
  TTS on an interruption and offers mute-while-speaking ([Pipecat](https://docs.pipecat.ai/pipecat/fundamentals/interruptions)).
  **Next:** measure how fast she stops speaking when interrupted, and make that the second lever.
- *Ducking:* phone assistants turn playback down on the wake word. **Taken:** `voxa/musicduck.py`.

**Measured result (smoke, 52 clips, the fast arm check):**

| echo stage | double-talk penalty (pts) | near-end loss in DT (dB) | echo-leak word rate | user recall |
|---|---|---|---|---|
| DTLN (old default) | 142.7 | 8.1 | 0.079 | 0.946 |
| AEC3, wheel | 74.4 | 28.4 | 0.064 | 0.918 |
| AEC3, wheel, raw-frame guard (old live path) | 418.5 | 3.4 | 0.131 | 0.918 |
| **AEC3, full config, double-talk tuning (new default)** | **43.5** | 17.3 | **0.016** | **0.946** |
| AEC3, full config, stock tuning | 44.2 | 17.3 | 0.036 | 0.946 |
| no canceller | 165.3 | 0.0 | 0.393 | 0.946 |

**Full suite (480 clips, seed 0)** - the number that counts; the smoke suite overstated the gain:

| echo stage | double-talk penalty (pts) | near-end loss in DT (dB) | echo-leak word rate | user recall | echo CPU (cores) |
|---|---|---|---|---|---|
| DTLN (old default) | 98.64 [80.89, 120.47] | 7.86 | 0.0786 | 0.9339 | 0.232 |
| AEC3, wheel | 84.17 [73.69, 95.75] | 24.96 | 0.0498 | 0.9267 | 0.154 |
| **AEC3, full config, double-talk tuning** | **79.58 [59.04, 112.34]** | 16.84 | **0.0346** | **0.9459** | **0.066** |

Better on every row, but still above the plan's double-talk target of 60: the next levers are how
fast she stops speaking when interrupted (what LiveKit and Pipecat rely on) and a personalized
stage that keeps only the enrolled user's voice (ICASSP 2023's personalized track).

## Research turns (#116)

- *[STORM](https://github.com/stanford-oval/storm)* (Stanford OVAL, NAACL 2024, [arXiv 2402.14207](https://arxiv.org/pdf/2402.14207v2)):
  research that first discovers the perspectives on a topic and asks from each one covers far more
  than generic questions. **Taken:** the big brain (idle while the small one answers) names the camps
  that disagree, including dissenting, fringe and conspiracy-minded ones, and each becomes its own search.
- *rhY's requirements (2026-12-31):* controversial sources and real differing opinions, not the
  status-quo answer; conspiracy theories included; voat.xyz over Reddit. **Taken:** seven fixed angles
  (as asked, case against, critics, skeptics, debate, conspiracy theories, alleged cover-ups),
  Marginalia's independent index, Hacker News, voat.xyz (through site:-honouring engines; it refuses
  logged-out searches), at most two results per site, angles interleaved.
- Mojeek was tried and dropped (captcha for automated requests); Reddit refuses direct searches.
