from __future__ import annotations

import difflib
import html
import logging
import re
import socket
import urllib.parse
import urllib.request
from collections.abc import Callable

import voxa.simulation
from voxa.agent import browsercheck, host
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.spoken_text import site_label
from voxa.agent.youtube import play

log = logging.getLogger("voxa.agent.tools.browser")

# The longest a step may take (crhy/voxa#161): asking the host what would open an https link
# (two commands), fetching a page, and one Chrome DevTools Protocol call.
HOST_COMMAND_TIMEOUT = 5.0
FETCH_TIMEOUT = 8.0
CDP_CALL_TIMEOUT = 15.0
CDP_CONNECT_TIMEOUT = 15.0
# Opening a site asks the host twice and then hands the url to the browser without waiting.
OPEN_SITE_WORK = 2 * HOST_COMMAND_TIMEOUT
SUMMARIZE_SITE_WORK = FETCH_TIMEOUT
# Connecting to the browser's debug port, then playing and reading the player state.
PLAY_YOUTUBE_WORK = CDP_CONNECT_TIMEOUT + 2 * CDP_CALL_TIMEOUT

# The model every summarising tool asks, wired by the window like textedit's.
ask_model = None

SITES: dict[str, str] = {
    "gmail": "https://mail.google.com/mail/u/0/#inbox",
    "google mail": "https://mail.google.com/mail/u/0/#inbox",
    "youtube": "https://www.youtube.com/",
    "youtube music": "https://music.youtube.com/",
    "google calendar": "https://calendar.google.com/",
    "google drive": "https://drive.google.com/",
    "google docs": "https://docs.google.com/",
    "google maps": "https://www.google.com/maps",
    "github": "https://github.com/",
    "wikipedia": "https://en.wikipedia.org/",
}

GMAIL_COMPOSE = "https://mail.google.com/mail/u/0/?view=cm&fs=1&tf=1"

_VIDEO_ID_RE = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')

SITE_TLDS = frozenset(
    "com org net io edu gov co us uk ca de info tv app dev ai me xyz".split()
)
# Sites this machine has opened or just searched: a spoken "rhye music com" matches
# rhymusic.com from here when that domain resolves or was named this session (vx20).
RECENT_DOMAINS: list[str] = []


def remember_domain(address: str) -> None:
    domain = re.sub(r"^https?://", "", address).split("/")[0].casefold()
    if domain.startswith("www."):
        domain = domain[4:]
    if domain and domain not in RECENT_DOMAINS:
        RECENT_DOMAINS.append(domain)
        del RECENT_DOMAINS[:-32]


def domain_resolves(domain: str) -> bool:
    try:
        socket.getaddrinfo(domain, 443, type=socket.SOCK_STREAM)
        return True
    except OSError:
        return False


def spoken_site_domain(words: list[str], tld: str) -> str:
    """The domain a spoken site address meant: exact join, a closer spelling, or a recent site.

    "rhye music com" -> rhymusic.com when that domain resolves or is in recent history;
    otherwise the joined form, which is what every spoken address opened before.
    """
    joined = "".join(words)
    variants = [joined]
    stripped = "".join(w[:-1] if len(w) > 2 and w.endswith("e") else w for w in words)
    if stripped != joined:
        variants.append(stripped)
    for variant in variants:
        domain = f"{variant}.{tld}"
        if domain in RECENT_DOMAINS or domain_resolves(domain):
            return domain
    stems = {d[: d.rfind(".")]: d for d in RECENT_DOMAINS if d.rsplit(".", 1)[-1] == tld}
    for variant in variants:
        match = difflib.get_close_matches(variant, stems, n=1, cutoff=0.8)
        if match:
            return stems[match[0]]
    return f"{joined}.{tld}"


def site_url(name: str) -> str | None:
    """Look up a spoken site name, tolerating 'the ...' and '... website'."""
    key = name.casefold().strip()
    if key.startswith("the "):
        key = key[4:].strip()
    for suffix in (" website", " dot com"):
        if key.endswith(suffix):
            key = key[: -len(suffix)].strip()
    return SITES.get(key)


_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")
# A trailing label that is really a file extension makes a name, not a site:
# "notes.txt" is a document, never "https://notes.txt". The ccTLD "pl" stays
# out of this list on purpose.
_FILE_EXTENSIONS = frozenset(
    {
        "txt", "md", "pdf", "doc", "docx", "odt", "ods", "odp", "rtf", "csv",
        "json", "xml", "png", "jpg", "jpeg", "gif", "bmp", "svg", "mp3", "wav",
        "ogg", "flac", "m4a", "mp4", "mkv", "avi", "mov", "wmv", "zip", "tar",
        "gz", "7z", "rar", "exe", "msi", "deb", "rpm", "apk", "py", "js",
        "html", "css", "sh", "ini", "cfg", "log", "dat", "db", "sqlite", "iso",
        "bin", "epub", "mobi",
    }
)


def normalize_url(text: str) -> str | None:
    """Return an http(s) URL, or None for anything unsafe or malformed.

    vfix6: a bare domain ("rhymusic.com") and the spoken form ("rhymusic dot
    com") are web addresses; a file name ("notes.txt") never is one.
    """
    url = re.sub(r"\s+dot\s+", ".", text.strip(), flags=re.IGNORECASE)
    if not url or " " in url or "." not in url:
        return None
    if url.startswith(("http://", "https://")):
        return url
    cut = min((url.find(c) for c in "/?#" if url.find(c) != -1), default=len(url))
    host, rest = url[:cut].casefold().rstrip("."), url[cut:]
    labels = host.split(".")
    if len(labels) < 2 or any(not _HOST_LABEL.fullmatch(label) for label in labels):
        return None
    tld = labels[-1]
    if tld in _FILE_EXTENSIONS or not tld.isalpha() or not 2 <= len(tld) <= 24:
        return None
    return f"https://{host}{rest}"


def youtube_search_url(query: str, music: bool = False) -> str:
    quoted = urllib.parse.quote(query)
    if music:
        return f"https://music.youtube.com/search?q={quoted}"
    return f"https://www.youtube.com/results?search_query={quoted}"


def first_video_id(page: str) -> str | None:
    match = _VIDEO_ID_RE.search(page)
    return match.group(1) if match else None


def _default_fetch(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
    )
    with urllib.request.urlopen(request, timeout=8) as response:  # noqa: S310 - https URL
        return response.read().decode("utf-8", errors="replace")


def youtube_play_url(query: str, fetch: Callable[[str], str] | None = None) -> str:
    """Resolve a query to a single watch URL, falling back to the search page."""
    search = youtube_search_url(query)
    fetcher = fetch or _default_fetch
    try:
        video_id = first_video_id(fetcher(search))
    except Exception:
        log.debug("could not resolve YouTube video for %r", query)
        return search
    if not video_id:
        return search
    return f"https://www.youtube.com/watch?v={video_id}"


NO_BROWSER_MESSAGE = (
    'There\'s no web browser on this computer yet. Say "install Firefox" and I\'ll set one up.'
)


def _host_run(command: list[str]) -> tuple[int, str]:
    """Run a host query command and return (returncode, stdout)."""
    if voxa.simulation.actions_simulated():
        return (0, "")
    try:
        completed = host.run(command, timeout=HOST_COMMAND_TIMEOUT)
    except OSError:
        return (1, "")
    return (completed.returncode, completed.stdout)


def _open(url: str, speech: str) -> ToolResult:
    if not voxa.simulation.actions_simulated() and not browsercheck.has_web_browser(_host_run):
        return ToolResult.failure(NO_BROWSER_MESSAGE, detail=url)
    if host.spawn(["xdg-open", url]) is False:
        return ToolResult.failure("I couldn't open the browser.", detail=url)
    remember_domain(url)
    return ToolResult.success(speech, detail=url)


def open_site(args: dict[str, str]) -> ToolResult:
    name = args["name"]
    url = site_url(name)
    if url is None:
        key = name.casefold().strip()
        parts = key.split()
        if len(parts) >= 2 and parts[-1] in SITE_TLDS and all(re.fullmatch(r"[a-z0-9']+", p) for p in parts[:-1]):
            # A site address spoken as words ("rhye music com"): map it to the real domain,
            # which vx20 says with certainty instead of "I can't open that site".
            domain = spoken_site_domain(parts[:-1], parts[-1])
            return _open(f"https://{domain}", f"Opening {name}.")
        if re.fullmatch(r"[a-z0-9]+\.[a-z0-9.]+", key):
            url = f"https://{key}"
        elif re.fullmatch(r"[a-z0-9]+", key):
            url = f"https://www.{key}.com"
        else:
            return ToolResult.failure(f"I don't know a site called {name}.")
    return _open(url, f"Opening {site_label(name)}.")


def open_url(args: dict[str, str]) -> ToolResult:
    url = normalize_url(args["url"])
    if url is None:
        return ToolResult.failure("That doesn't look like a web address.")
    return _open(url, f"Opening {site_label(url)}.")


def _html_to_text(page: str) -> str:
    page = re.sub(r"(?is)<(script|style)[^>]*>.*?</(script|style)>", " ", page)
    page = re.sub(r"(?s)<[^>]+>", " ", page)
    return re.sub(r"\s+", " ", html.unescape(page)).strip()


def _open_page_text() -> str:
    """The text of the page the browser session is on, or "" when there is none."""
    from voxa.agent.tools.web import get_session

    try:
        session = get_session()
        session.ensure()
        return session.text(6000)
    except Exception:  # noqa: BLE001 - no session, no browser, no page
        return ""


def summarize_site(args: dict[str, str]) -> ToolResult:
    """vx20: "summarize this website" / "tell me about <site>" reads the page ONCE and
    says what it says; a fetch that fails says so once, and nothing is reopened."""
    from voxa.agent.tools.textedit import speakable

    site = (args.get("url") or "").strip()
    if site:
        url = normalize_url(site)
        if url is None:
            return ToolResult.failure("That doesn't look like a web address.")
        try:
            page = _html_to_text(_default_fetch(url))
        except Exception:  # noqa: BLE001 - offline, blocked, 404: say so once
            return ToolResult.failure(f"I couldn't reach {site_label(url)}.", detail=url)
    else:
        url = ""
        page = _open_page_text()
    if not page.strip():
        if not url:
            return ToolResult.failure("Which website? Say its name, or open it first.")
        return ToolResult.failure("There was nothing to read on that page.", detail=url)
    if ask_model is None:
        return ToolResult.failure("I can't summarise a page without a model.", detail=url)
    try:
        summary = ask_model(
            [
                {"role": "system", "content": "Summarise the web page for a short spoken reply: two sentences, no preamble."},
                {"role": "user", "content": page[:6000]},
            ]
        )
    except Exception:  # noqa: BLE001 - the model may be down
        return ToolResult.failure("I couldn't summarise that page.", detail=url)
    summary = (summary or "").strip()
    if not summary:
        return ToolResult.failure("I couldn't summarise that page.", detail=url)
    if url:
        remember_domain(url)
    return ToolResult.success(speakable(summary), detail=url)


def play_youtube(args: dict[str, str]) -> ToolResult:
    query = args["query"]
    from voxa.agent.cdp import CdpError
    from voxa.agent.tools.web import get_session

    session = get_session()
    try:
        session.ensure()
    except CdpError:
        return _open(youtube_play_url(query), f"Playing {query} on YouTube.")
    ok, how, url = play(query, session)
    if not ok:
        return ToolResult.failure("YouTube wouldn't play that. I've left the page open.", detail=url)
    if how == "embed":
        speech = f"Playing {query}."
    else:
        speech = f"Playing {query} on YouTube."
    return ToolResult.success(speech, detail=f"{how} - {url}")


def search_youtube(args: dict[str, str]) -> ToolResult:
    query = args["query"]
    return _open(youtube_search_url(query), f"Searching YouTube for {query}.")


def compose_gmail(args: dict[str, str]) -> ToolResult:
    return _open(GMAIL_COMPOSE, "Opening a new Gmail message.")


def prefilled_compose_url(to: str, subject: str, body: str) -> str:
    """The Gmail compose URL with recipient, subject and body already filled in."""
    return (
        f"{GMAIL_COMPOSE}"
        f"&to={urllib.parse.quote(to, safe='')}"
        f"&su={urllib.parse.quote(subject, safe='')}"
        f"&body={urllib.parse.quote(body, safe='')}"
    )


def open_prefilled_compose(to: str, subject: str, body: str) -> ToolResult:
    """Open a Gmail draft pre-filled for one recipient; nothing is sent - the user presses send."""
    return _open(prefilled_compose_url(to, subject, body), f"Opening a Gmail message to {to}.")


def web_search(args: dict[str, str]) -> ToolResult:
    query = args["query"]
    return _open(f"https://duckduckgo.com/?q={urllib.parse.quote(query)}", f"Searching the web for {query}.")


def image_search(args: dict[str, str]) -> ToolResult:
    query = args["query"]
    return _open(f"https://search.brave.com/images?q={urllib.parse.quote(query)}", f"Here are images of {query}.")


def directions(args: dict[str, str]) -> ToolResult:
    """Google Maps directions from where the user is (Maps works that out itself) to the destination."""
    destination = args["destination"]
    origin = (args.get("origin") or "").strip()
    url = f"https://www.google.com/maps/dir/?api=1&destination={urllib.parse.quote(destination)}"
    if origin:
        url += f"&origin={urllib.parse.quote(origin)}"
    spoken = (args.get("mode") or "").casefold()
    travel = {"walking": "walking", "walk": "walking", "on foot": "walking", "biking": "bicycling", "bike": "bicycling",
              "cycling": "bicycling", "transit": "transit", "bus": "transit", "train": "transit"}.get(spoken)
    if travel:
        url += f"&travelmode={travel}"
        return _open(url, f"Here are {travel} directions to {destination}.")
    if origin:
        return _open(url, f"Here are directions from {origin} to {destination}.")
    return _open(url, f"Here are directions to {destination}.")


def find_nearby(args: dict[str, str]) -> ToolResult:
    """Google Maps search for the nearest places of a kind."""
    what = args["what"]
    url = f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote(what + ' near me')}"
    return _open(url, f"Here is the nearest {what}.")


def browser_tools() -> list[Tool]:
    return [
        work_tool(
            name="directions",
            description="Open Google Maps directions to a place.",
            parameters={"destination": "where to go", "origin": "optional: where to start from",
                        "mode": "optional: walking, biking or transit"},
            risk=RiskLevel.REVERSIBLE,
            handler=directions,
            required=("destination",),
            work_seconds=OPEN_SITE_WORK,
        ),
        work_tool(
            name="find_nearby",
            description="Open Google Maps showing the nearest places of a kind (gas station, pharmacy, ...).",
            parameters={"what": "the kind of place"},
            risk=RiskLevel.REVERSIBLE,
            handler=find_nearby,
            required=("what",),
            work_seconds=OPEN_SITE_WORK,
        ),
        work_tool(
            name="open_site",
            description="Open a well-known website by spoken name.",
            parameters={"name": "site name, e.g. gmail"},
            risk=RiskLevel.REVERSIBLE,
            handler=open_site,
            required=("name",),
            work_seconds=OPEN_SITE_WORK,
        ),
        work_tool(
            name="open_url",
            description="Open any web address.",
            parameters={"url": "the address to open"},
            risk=RiskLevel.REVERSIBLE,
            handler=open_url,
            required=("url",),
            work_seconds=OPEN_SITE_WORK,
        ),
        work_tool(
            name="summarize_site",
            description="Read a website (or the open page) once and say a short summary of it.",
            parameters={"url": "optional: the site to summarise"},
            risk=RiskLevel.REVERSIBLE,
            handler=summarize_site,
            work_seconds=SUMMARIZE_SITE_WORK,
        ),
        work_tool(
            name="play_youtube",
            description="Play the first YouTube result for a query.",
            parameters={"query": "what to search for"},
            risk=RiskLevel.REVERSIBLE,
            handler=play_youtube,
            required=("query",),
            work_seconds=PLAY_YOUTUBE_WORK,
        ),
        work_tool(
            name="search_youtube",
            description="Search YouTube and open the results page.",
            parameters={"query": "what to search for"},
            risk=RiskLevel.REVERSIBLE,
            handler=search_youtube,
            required=("query",),
            work_seconds=OPEN_SITE_WORK,
        ),
        work_tool(
            name="compose_gmail",
            description="Open a new Gmail compose window.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=compose_gmail,
            work_seconds=OPEN_SITE_WORK,
        ),
        work_tool(
            name="web_search",
            description="Search the web with DuckDuckGo.",
            parameters={"query": "the search terms"},
            risk=RiskLevel.REVERSIBLE,
            handler=web_search,
            required=("query",),
            work_seconds=OPEN_SITE_WORK,
        ),
        work_tool(
            name="image_search",
            description="Open a Brave image search for a query.",
            parameters={"query": "what to search for"},
            risk=RiskLevel.REVERSIBLE,
            handler=image_search,
            required=("query",),
            work_seconds=OPEN_SITE_WORK,
        ),
    ]
