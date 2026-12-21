# Voxa 0.1.13

Voxa now uses the full speech model for conversational follow-ups. Start a question while the follow-up window is open and you can finish it after the timer runs out. The standby hint tells you when to say “Voxa” again.

## What changed

- Try “Tell me about…”, “Explain…” or “Describe…” without repeating the wake word during a follow-up.
- Set one pace for all voices and samples in **Preferences → Speech → Speaking rate**. The default is 220 words per minute. Actual cadence varies by voice.
- Dictation waits for the final transcript before pasting. Recovery keeps track of confirmed text to avoid duplicate inserts.
- Fresh installations start with the small brain. You can turn on a larger model in Preferences.
- Flatpak keeps model storage writable. A missing facts database no longer blocks ordinary requests.
- **Preferences → Help** links to VoxaTest when the signed catalog lacks the package.

## Install on x86_64 Linux

Download the Voxa Flatpak and its matching SHA-256 file from the release assets. From the download folder, run

```sh
sha256sum -c Voxa-0.1.13-x86_64.flatpak.sha256 &&
  flatpak install --user ./Voxa-0.1.13-x86_64.flatpak
flatpak run io.github.crhy.voxa
```

## Known limitations

- Charlotte has a recorded sample but no bundled Kokoro blend. Her live voice may use a fallback.
- Report submission requires a configured service at voxaai.me. You can preview and save locally. Publishing creates a **public** GitHub issue. Review the preview before confirming.
- Recognition and reply times vary by hardware and room acoustics. Long spoken answers can take extra time to start.

[Full changelog](https://github.com/crhy/voxa/blob/v0.1.13/CHANGELOG.md)
