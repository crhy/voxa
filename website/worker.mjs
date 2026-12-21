const endpoint = "https://api.github.com/repos/crhy/voxa/issues";
const codePattern = /^VXR-[0-9ABCDEFGHJKMNPQRSTVWXYZ]{4}-[0-9ABCDEFGHJKMNPQRSTVWXYZ]{2}$/;
const issuePattern = /^https:\/\/github\.com\/crhy\/voxa\/issues\/[1-9][0-9]*$/i;

function reply(status, data = {}) {
  return Response.json(data, { status, headers: { "Cache-Control": "no-store" } });
}

export async function submit(request, env, send = fetch) {
  if (request.method !== "POST") return reply(405);
  if (!env.VOXA_ISSUES_TOKEN || !env.REPORT_LIMIT) return reply(503);
  if (request.headers.get("Content-Type") !== "application/json") return reply(415);
  const length = Number(request.headers.get("Content-Length"));
  if (!Number.isSafeInteger(length) || length < 1 || length > 400000) return reply(413);
  const key = request.headers.get("CF-Connecting-IP") || "unknown";
  if (!(await env.REPORT_LIMIT.limit({ key })).success) return reply(429);
  const data = await request.json().catch(() => null);
  const { code, body } = data ?? {};
  // Only the literal, indented diagnostic block may reach GitHub. Clients cannot
  // specify an issue title, repository, labels, assignees or arbitrary Markdown.
  if (typeof code !== "string" || code.length !== 11 || !codePattern.test(code) ||
      typeof body !== "string" || !body.startsWith(`    Report code: ${code}\n`) ||
      new TextEncoder().encode(body).length > 60000 ||
      /[\r\0\u2028\u2029]/.test(body) ||
      body.split("\n").some(line => line && !line.startsWith("    "))) return reply(400);
  try {
    const result = await send(endpoint, {
      method: "POST", redirect: "error", signal: AbortSignal.timeout(15000),
      headers: {
        "User-Agent": "Voxa-Report-Service",
        "Authorization": `Bearer ${env.VOXA_ISSUES_TOKEN}`,
        "Content-Type": "application/json",
        "Accept": "application/vnd.github+json",
      },
      body: JSON.stringify({ title: `Voxa problem report ${code}`, body }),
    });
    if (result.status !== 201) return reply(502);
    const { html_url: url } = await result.json();
    if (typeof url === "string" && issuePattern.test(url)) return reply(201, { url });
  } catch {
    // Never reflect upstream errors, secrets, or report contents to callers.
  }
  return reply(502);
}

export default {
  fetch(request, env) {
    if (new URL(request.url).pathname !== "/api/reports") return env.ASSETS.fetch(request);
    return submit(request, env).catch(() => reply(503));
  },
};
