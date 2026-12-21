# Voxa website

The **voxaai.me** Cloudflare Worker serves the site and handles public report submissions. See [report deployment](../docs/REPORTS.md) for the production secret and verification steps.

The source files are in `website/`. `build.sh` copies the site, current logo, product captures, and VoxaTest proof screenshot into `website/dist/`. This keeps the deployed output limited to public website assets.

## Cloudflare Workers Builds

Use the repository root with production branch `main` and deploy with
`npx wrangler@4 deploy`. The build command in `wrangler.jsonc` prepares the
assets. A static-only deployment omits the report endpoint.

Test a local build with `bash website/build.sh`, then inspect `website/dist/index.html`. The generated directory is ignored by Git.

Keep screenshot references in `index.html` and the corresponding copies in `build.sh` in sync when new media is ready.
