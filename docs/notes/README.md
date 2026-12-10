# Project notes

Working notes, decisions and standing orders for this project, kept by Claude Code while working with rhY. Each file is one fact or decision; `[[name]]` links point to other notes (some live in other crhy repos' `docs/notes/`).

- [voxa-0-1-6-handoff](voxa-0-1-6-handoff.md): State of Voxa 0.1.6 work as of 2026-10-07 ~13:00 — what is built, what rhY is about to test, open decisions, and how the Strata/Qwen task queue is run
- [voxa-0-1-7-release-plan](voxa-0-1-7-release-plan.md): Voxa 0.1.7's main goal (end users can get Ollama models and the High face), the GitHub-hosting decision, and the later torrent update backend
- [voxa-close-issues-with-summary](voxa-close-issues-with-summary.md): When a Voxa GitHub issue is resolved, close it with a comment covering what was done, how, and what would make it better
- [voxa-hearing-profile](voxa-hearing-profile.md): Voxa's canceller starts from a hearing profile saved per output/microphone pair, keeps adapting during use, and re-learns when the pair or the volume range changes (issue #72)
- [voxa-flatpak-host-access-approved](voxa-flatpak-host-access-approved.md): rhY explicitly approved broad host access for the Voxa flatpak (start/stop local AI servers) and wants Voxa to reach Brave tabs, LibreOffice and everything else via permissioned tools.
- [voxa-issue-102-capability-loop](voxa-issue-102-capability-loop.md): rhY's standing order (2026-10-10) to work through GitHub issue crhy/voxa #102's 100 assistant capabilities with VoxaTest until each is 90% successful, through Monday 2026-10-12
- [voxa-separate-from-voice2text](voxa-separate-from-voice2text.md): Voxa and Voice2Text AI are two separate apps that must look nothing alike; a mixup between them already happened once.
- [voxa-spec-lives-in-github-issues](voxa-spec-lives-in-github-issues.md): Voxa's directives are GitHub issues on crhy/voxa; #7 is the master roadmap (phases A-E) and supersedes #6. Read them, comments included, and work one phase at a time.
- [voxa-speed-is-top-priority](voxa-speed-is-top-priority.md): rhY made response speed and natural conversation Voxa's top priority (GitHub crhy/voxa #69), ahead of new features; goal is the most efficient and most capable voice assistant.
- [voxa-scripted-listening](voxa-scripted-listening.md): Live tests switch Active on themselves: the start-listening/stop-listening app actions, the listening.json state file, and the VoxaTest preflight that never plays into a deaf Voxa (issue #130)
- [voxa-tell-before-live-audio-tests](voxa-tell-before-live-audio-tests.md): Tell rhY before any lab test that plays sound or records the microphones, so the room can be quietened first
- [voxa-two-brains-plan](voxa-two-brains-plan.md): Voxa's next phase (after the Dr. Mario Wii port ships) is the two-brain design in crhy/voxa#116.
- [voxa-verify-before-root](voxa-verify-before-root.md): Voxa only runs a downloaded Ollama installer as root when its SHA-256 is on a reviewed pin list (empty until rhY pins one); Spaced owns the privileged host helper, Voxa owns the user flow and the refusal.
- [voxa-local-ai-menu](voxa-local-ai-menu.md): Voxa lists installed Ollama models by reading Ollama's own model folder, so the picker is never empty just because the server is stopped (crhy/voxa#27)
- [voxatest-clean-up-after-each-run](voxatest-clean-up-after-each-run.md): After every live Voxa/VoxaTest run, close what the run opened (VLC, windows, browser tabs) and remove its leftovers
- [voxatest-never-lower-volume](voxatest-never-lower-volume.md): VoxaTest runs and Voxa lab runs must never turn rhY's system volume down
- [voxa-hearing-2](voxa-hearing-2.md): Hearing 2 program (2026-11-20): root cause of the hearing chain failures and the h01-h05 plan.
- [voxa-gpu-choice](voxa-gpu-choice.md): How the "Graphics card" choice (crhy/voxa#9) is stored and handed to the server Voxa starts, and what stays open (Whisper's device, combining cards, the AMD hand-off)
- [voxa-second-gpu-brain](voxa-second-gpu-brain.md): How Voxa lists the machine's GPUs (crhy/voxa#113), stores "auto"/"cpu"/"nvidia:1", and hands that card to Ollama or llama.cpp; what stays unverified on real silicon
- [voxa-backend-lifecycle](voxa-backend-lifecycle.md): One lifecycle owner for the AI server (task vaudit01, audit A01): generation claims on start/stop, guarded health publication, lock ordering, and the state transitions
- [face-avtr1-eval](face-avtr1-eval.md): avaturn-live/avtr-1 as a High-face candidate (vf10): licence chain (Community weights, PolyForm-Noncommercial renderer, research-only InsightFace), gated HF downloads, no stated VRAM; verdict TRY LATER, what rhY must do first
