Voxa 0.1.14 brings the 0.1.13 conversation, speech and dictation improvements to the Flatpak update channel. The launcher and assistant now use the silver microphone from voxaai.me. If you downloaded 0.1.13 directly, the voice experience is unchanged.

### Update Voxa

If you installed Voxa from the official Flatpak bundle, run `flatpak update io.github.crhy.voxa` and reopen Voxa. Automatic installation depends on your desktop's update settings.

### New installation on x86_64 Linux

Download the Voxa Flatpak and its matching SHA-256 file below. In the download folder, run

```sh
sha256sum -c Voxa-0.1.14-x86_64.flatpak.sha256 &&
  flatpak install --user ./Voxa-0.1.14-x86_64.flatpak
```

VoxaTest is an optional separate download. [Read the changelog](https://github.com/crhy/voxa/blob/v0.1.14/CHANGELOG.md) for details.
