import test from "node:test";
import assert from "node:assert/strict";
import worker, { submit } from "./worker.mjs";

const env = { VOXA_ISSUES_TOKEN: "mock", REPORT_LIMIT: { limit: () => ({ success: true }) } };
const code = "VXR-1234-56";
const body = `    Report code: ${code}\n    Synthetic example\n`;
const url = "https://github.com/crhy/voxa/issues/42";
function request(data = { code, body }) {
  const text = JSON.stringify(data);
  return new Request("https://voxaai.me/api/reports", {
    method: "POST", body: text,
    headers: { "Content-Type": "application/json", "Content-Length": String(Buffer.byteLength(text)) },
  });
}

test("fixed issue destination and preview, no client credentials", async () => {
  const result = await submit(request({ code, body, title: "ignored" }), env, async (target, opts) => {
    assert.equal(target, "https://api.github.com/repos/crhy/voxa/issues");
    assert.equal(opts.headers.Authorization, "Bearer mock");
    assert.equal(opts.redirect, "error");
    assert.deepEqual(JSON.parse(opts.body), { title: "Voxa problem report " + code, body });
    return Response.json({ html_url: url }, { status: 201 });
  });
  assert.equal(result.status, 201);
  assert.deepEqual(await result.json(), { url });
});

test("invalid, unconfigured and rate limited requests stop before GitHub", async () => {
  let sent = 0;
  const send = () => { sent++; };
  assert.equal((await submit(request(), {}, send)).status, 503);
  const denied = { ...env, REPORT_LIMIT: { limit: () => ({ success: false }) } };
  assert.equal((await submit(request(), denied, send)).status, 429);
  for (const bad of [null, {code: "bad", body}, {code, body: body + "@someone"},
                     {code, body: body + "    " + "x".repeat(60000)}]) {
    assert.equal((await submit(request(bad), env, send)).status, 400);
  }
  assert.equal(sent, 0);
});

test("upstream failures stay private and static requests use the site", async () => {
  const result = await submit(request(), env, async () => new Response("private", { status: 403 }));
  assert.equal(result.status, 502);
  assert.equal(await result.text(), "{}");
  const site = await worker.fetch(new Request("https://voxaai.me/"), { ASSETS: { fetch: () => "site" } });
  assert.equal(site, "site");
});
