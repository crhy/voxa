# Report a problem

Open **Help → Report a problem** or say “Voxa, send a problem report”. Both
open a preview. No GitHub account, login, or GitHub CLI is needed.

**Send report** asks for confirmation. **Create public issue** submits the
preview to `https://voxaai.me/api/reports`. The service opens a public issue in
[crhy/voxa](https://github.com/crhy/voxa/issues) under the service account.
Anyone can read it. Review your description and device information before
publishing. Leave conversation transcripts unchecked unless you want to publish
those words. The service receives the request IP for rate limiting and does
not add it to the issue.

The public body includes the report code, description, system and performance
data and recent actions in reverse order. The log window is 10, 30 or 120
minutes. Raw application and microphone logs, command arguments and free-form
action details stay out of the issue. Large previews trim the end of the text
to fit a 60,000-byte budget. **View issue** opens the returned GitHub URL.
If submission times out, search the repository for the report code before
retrying to avoid duplicate issues.

**Save report** writes the fuller diagnostic ZIP locally. It can contain private
information even with transcripts off. Review it separately before sharing.
The dialog does not upload that ZIP. The older encrypted collector tools
remain available for legacy reports and are separate from the public flow.

## Configure the production Worker

1. Use a dedicated GitHub service account with access to crhy/voxa. Create a
   fine-grained token scoped to this repository with **Issues read and write**.
   Give it an expiry and schedule rotation. Keep repository contents, workflows
   and administration permissions off. Check that issues are enabled.
2. In Cloudflare Workers & Pages, select the production **voxa** Worker.
   Under Settings → Variables and Secrets, add **VOXA_ISSUES_TOKEN** as a
   secret. Keep it out of Git, website assets, build variables and Flatpaks.
   Use a separate staging Worker with a fake upstream for testing.
3. From the checkout root run the checks below. Deploy the reviewed revision
   to the existing Worker with its voxaai.me domain. The config builds the
   static site and routes /api/reports to website/worker.mjs. Preserve the
   production secret across deployments.

```sh
node --test website/worker.test.mjs
python3 -m pytest -q tests/test_report_issue.py tests/test_vrep1_report.py
npx wrangler@4 deploy --dry-run
# From a Cloudflare-authenticated deployment environment
npx wrangler@4 deploy
```

4. Check the homepage and verify GET /api/reports returns 405. After deployment
   send one approved synthetic report from Voxa. Verify the returned URL and
   body before shipping the client. A missing secret returns 503. A 502 means
   the Worker could not confirm issue creation. Check token expiry, scope,
   repository access and GitHub service health. Keep request bodies and
   authorization headers out of logs.

The [Worker rate limiter](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/)
allows three attempts per IP per minute per Cloudflare location. This is
approximate. Monitor spam, apply edge rules as needed, and treat incoming issue
text as untrusted user content. Remove the Worker secret to suspend submissions
while retaining local saves. Revoke the token on GitHub if compromised.

See [GitHub issue creation permissions](https://docs.github.com/en/rest/issues/issues#create-an-issue)
and [Cloudflare Worker secrets](https://developers.cloudflare.com/workers/configuration/secrets/).
