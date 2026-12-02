# Voxa website

Static website for **voxaai.me**, hosted from `crhy/voxa` with Cloudflare Pages.

The source files are in `website/`. `build.sh` copies the site, current logo, product captures, and VoxaTest proof screenshot into `website/dist/`. This keeps the deployed output limited to public website assets.

## Cloudflare Pages settings

- Connect GitHub repository: `crhy/voxa`
- Production branch: `main` (after this pull request is merged)
- Framework preset: **None**
- Root directory: repository root (leave blank)
- Build command: `bash website/build.sh`
- Build output directory: `website/dist`
- Custom domain: `voxaai.me`

Test a local build with `bash website/build.sh`, then inspect `website/dist/index.html`. The generated directory is ignored by Git.

Keep screenshot references in `index.html` and the corresponding copies in `build.sh` in sync when new media is ready.
