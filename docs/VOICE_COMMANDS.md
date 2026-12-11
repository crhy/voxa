# Voice commands

A reference for what you can say to Voxa once it is listening. Every command
below is one Voxa can carry out on your desktop. Simple commands run
instantly and need no AI model; multi-step requests are planned by the local
model and take a few seconds.

## Web

| Say | Voxa does |
|---|---|
| "open gmail", "show my email", "check my inbox" | Opens Gmail in your browser |
| "any important email", "how many unread emails?", "what's in my inbox?" | Reads your inbox over IMAP: the unread count, who it is from, what it is about, and the important ones first |
| "read me the email from Sam" | Speaks that message aloud without marking it read |
| "open https://example.com" | Opens that exact web page |
| "search the web for the weather today" | Runs a web search for the phrase you said |
| "compose an email" | Opens a new Gmail compose window |
| "send it" | Sends the email you have just dictated |
| "what's Bitcoin at?", "how much is Bitcoin in euros" | Speaks the current Bitcoin price from your exchange's public ticker (no key needed) |
| "how much Bitcoin do I have?", "what's my Bitcoin balance" | Speaks the Bitcoin balance your exchange holds for your key |
| "show my recent exchange orders", "show recent Bitcoin trades" | Reads out your most recent orders at the exchange |
| "buy fifty dollars of Bitcoin" | Refused out loud: buying waits for the spending rule in issue #43, and the key in use must have withdrawals disabled |

## YouTube and media

| Say | Voxa does |
|---|---|
| "play lo-fi beats on YouTube" | Searches YouTube and plays the top result |
| "watch https://youtu.be/… in vlc" | Plays that exact video in VLC — the installed Flatpak or native binary — and only reports it playing once VLC has actually started; a failed launch, an unresolvable URL or a player that never begins is reported as a failure, never silently swapped for the browser |
| "search youtube for cat videos" | Searches YouTube without playing anything |
| "play simon and garfunkel" | Searches your Music folder first, then falls back to YouTube |
| "open UFO in Audacious" | Opens matching tracks from your Music folder in Audacious |
| "play the currently loaded playlist in Audacious" | Resumes Audacious without replacing its playlist |
| "what song is playing?" | Names the track reported by the active player |
| "pause the music", "turn it down a bit" | Sends the matching media key to your player |

## Apps and windows

| Say | Voxa does |
|---|---|
| "open spotify" | Launches the named application |
| "close spotify" | Closes the application by name |
| "close this window" | Closes the window that is currently focused |
| "switch to spotify" | Focuses the window of the named application |

## Desktop theme

| Say | Voxa does |
|---|---|
| "change to the Windows 7 dark theme" | Switches the Spaced Linux desktop theme |
| "start the theme tour" | Walks through every installed Spaced theme one at a time, naming each as it lands |
| "next theme" / "previous theme" | Moves the tour one theme forward or back |
| "start the theme tour and move on every 15 seconds" | The same tour, advancing by itself every 15 seconds |
| "pause the theme tour" / "resume the theme tour" | Holds the tour where it is, then picks it up again |
| "stop the theme tour" | Ends the tour and puts the theme you started with back |
| "restore my theme" | Puts the starting theme back without anything else |
| "what theme is on" / "list the themes" | Names the current desktop theme / lists what is installed |

The tour reads the installed catalog from `/usr/share/spaced-themes/themes.json` at run time and
applies each theme with the real Spaced switcher. A theme is named only once the switch has
finished and the desktop confirms it; a switch that fails, hangs or cannot start is reported as a
failure, never as done. A theme you change yourself after starting the tour is never overwritten.

## Demo

| Say | Voxa does |
|---|---|
| "start the demo" | Runs the Spaced Linux walkthrough as chapters, paced by you: each scene is narrated and its tools run, then it waits for your next cue |
| "start the demo by itself" | The same walkthrough running on its own: a scene advances when its narration and its work have both finished |
| "next scene" / "go back a scene" / "repeat the scene" | Moves one scene forward, back, or runs the current one again |
| "pause the demo" / "resume the demo" | Holds the demo where it is, then picks it up again |
| "stop the demo" / "restore the demo" | Ends the demo; the desktop theme goes back if the demo started the theme tour |
| "rehearse the demo" | Renders the whole cut read-only: what is missing and the estimated timings, with nothing touched on the desktop |

The demo walks the scenes of `docs/demo/spaced-linux-youtube.md` through already-registered tools
only — there is no second planner. A scene is never narrated as done before its tool reports
success, and a failed step ends the session honestly. The finale video URL is yours: give it with
"start the demo" or set `VOXA_DEMO_YOUTUBE_URL`; it is never invented.

## Capability and health

| Say | Voxa does |
|---|---|
| "what can you do on this desktop?" / "what are you able to do on this machine?" | Lists what she can do right now: every registered tool, with runtime availability for the ones that need something installed (theme catalog, xdotool, VLC); a missing dependency is named with its fix |
| "check the demo setup" / "demo health" / "is the demo setup ready?" | A read-only preflight: session and display, theme catalog and switcher, dictation target, browser/search, brain and voice, VLC, yt-dlp, and the demo's own chapters — each available, missing (with the fix) or unverified; nothing is launched, downloaded or switched |
| "what happened?" / "what did you just do?" | The last action from the action log: what was heard, the observed outcome, whether it was cancelled, and how long it took; nothing is retried |
| "show the rehearsal report" / "cue report" / "rehearsal timings" | The demo's measured chapter and cue timings for editing and troubleshooting, with dictated text, credentials and URLs redacted by default |

The capability check and the preflight reuse the same dependency probes as the demo's rehearsal
(`voxa/agent/tools/demohealth.py`, `voxa/agent/tools/demosession.py`) — there is one set of
dependency checks, not two. Checks are cached briefly so repeated questions do not re-run them;
after installing something, say "check the demo setup again" to re-probe or "clear the checks"
to drop the cache. A slow check is reported unverified instead of freezing the window, and
nothing that can only be known by touching the desktop — network reachability, model-server
liveness, live picture and sound — is ever claimed as available.

## Personal details

| Say | Voxa does |
|---|---|
| "my name is Rhy" | Remembers your name |
| "my address is 12 oak street" | Saves your home address |
| "what address do you have?" / "what is my address?" | Reads your saved home address back |
| "my phone number is 555 1212" / "what is my phone number?" | Saves and reads back your phone number |
| "forget my address" | Clears it |

These are the plain facts Voxa keeps about you: name, home address, phone number. They
are stored in `~/.config/voxa/config.json`, the same file as the other preferences, and
they may be read back out loud.

Anything secret — a password, a code — never goes in that file. Voxa keeps secrets in
the system keyring (libsecret's `secret-tool`, or the `keyring` command), says only the
name of a secret back and never its value, and on a machine with no keyring it refuses
and keeps nothing.

## Typing and dictation

| Say | Voxa does |
|---|---|
| "type hello there" | Types the words you said into the focused field |
| "start dictating" | Enters dictation mode: everything you say is typed |
| "stop dictating" | Leaves dictation mode |
| "scratch that" | Deletes the last dictated sentence |
| "send it" | Sends what you typed (for example a composed email) |

Dictation mode is meant for longer text. After "start dictating", speak
normally and Voxa types as you go. Spoken punctuation works: say "period",
"comma", "question mark" or "new line" and the matching character is typed.
"scratch that" removes the most recent sentence if you misspoke. "send it"
finishes the message wherever you are typing.

## Keys

| Say | Voxa does |
|---|---|
| "press enter" | Presses the Enter key |
| "press escape" | Presses Escape |
| "copy that" | Copies the selection (Ctrl+C) |
| "paste it" | Pastes the clipboard (Ctrl+V) |

Any key you can name, Voxa can press.

## Documents

| Say | Voxa does |
|---|---|
| "make me an invoice for two office chairs to Acme, net 40 dollars freight 6 taxes 2, terms 15 days" | Numbers the invoice, writes it into your Voxa Drafts folder and opens it in LibreOffice |
| "invoice for Acme net 40 dollars freight 6 taxes 2" | The same invoice, without the lead-in words |
| "read me the invoice back" | Speaks the client, the total and when it is due |

The invoice is an ODF document, the way every Voxa draft is written, and it is opened in LibreOffice there for you to
edit, print, keep or delete. Nothing is sent anywhere: sending an invoice is a later step.

## Spending and bills

| Say | Voxa does |
|---|---|
| "what bills are due this week" | Names the recurring charges in your spending log that come due in the next seven days, with their amounts |
| "what do I have to pay for this week" | The same answer in other words |
| "what subscriptions do I pay for" | Lists the charges that repeat month after month, with the amount and how often |
| "remind me about my bills" | Sets a reminder for each recurring charge; it is spoken on the day it comes due |

Recurring charges are found in the spending log you build with "I spent 12 dollars on lunch":
a charge seen in at least three different months at a steady amount counts as one you pay for.
Nothing is sent anywhere and no bill is ever paid or cancelled by voice.

## Spending and bank statements

| Say | Voxa does |
|---|---|
| "i spent 12 dollars on lunch" | Adds the expense to your spending log |
| "how much have I spent this week" | Totals the spending log for the period |
| "import the statement march 2026" | Reads a bank statement file you already have and adds its transactions |
| "compare this month with last month" | This month against the month before, per category, with the change |
| "how much did I spend on groceries last month" | One category, last month against the month before it |
| "report on my spending" | Writes a spending report document and speaks a short summary |
| "what is the biggest charge this month" | The largest charges, the merchants you pay most often, anything unusual |

The statement is a file already on your machine (a CSV, a text file or a PDF); Voxa
reads it with `pdftotext` or `cat`, categorises each line locally and appends it to
`Documents/Voxa Expenses.md`, tagged with the statement's name so it can be traced
back. Importing the same statement again is refused rather than counted twice. No
part of this feature uses the network: the file is read locally, the spending log
is written locally, and merchant corrections are kept in Voxa's own state file.

## Multi-step requests

You can chain actions in one sentence and Voxa carries them out in order:

| Say | Voxa does |
|---|---|
| "open gmail and then compose a message" | Opens Gmail, then opens compose |
| "close brave and open libreoffice writer" | Closes Brave, then launches Writer |
| "find cat videos on youtube and then press escape" | Searches YouTube, then presses Escape |
| "switch to brave after that close the window" | Focuses Brave, then closes the window |

These are not instant: the local model plans the steps, so expect a few
seconds before the first action runs.

## Questions

| Say | Voxa does |
|---|---|
| "what is the capital of France" | Answers from the local model |
| "when should I use dictation" | Explains how Voxa works |

Questions are handled by the local model and answered out loud; they do not
touch your desktop.

## Meetings and calls

| Say | Voxa does |
|---|---|
| "take notes on the dentist call" | Transcribes that recording with the local Whisper model and saves a dated meeting note |
| "make meeting notes from the dentist call in documents" | The same, looking for the recording in your Documents folder |
| "what did we decide yesterday" | Searches the meeting notes for that day and reads back its decisions and action items |
| "what did we agree last week" | The same, over the whole of last week |
| "read my meeting notes" | Reads back the most recent meeting notes |
| "add the action items from the dentist call to my calendar" | Writes that meeting's action items as calendar entries |

A meeting note is one dated block: the transcript, the decisions heard in it, the
action items heard in it and the speakers whose names open the transcript lines.
The decisions and action items are found by plain sentence rules, not by a model,
so they are instant and repeatable. Nothing is uploaded: the recording is read
from your own folders, the model runs on your own machine, and the note is written
there. "What did we decide" on its own still summarises the conversation you are
having with Voxa; naming a day or a topic asks the meeting notes instead.

## Instant versus planned

Single commands ("open gmail", "press enter") are matched directly and run
immediately, with no model involved. Multi-step requests ("open gmail and
then compose a message") are broken into steps by the local model, which
takes a few seconds.

## Where the data goes

Every action Voxa performs is written to an action log on your machine, and nothing
about you leaves the machine:

- `~/.local/state/voxa/actions.jsonl` — one line per action, what was said
  and what was done. It stays local.
- `~/.config/voxa/config.json` — your preferences and your plain profile (name,
  home address, phone number). It stays local.
- The system keyring — anything secret. Its value appears in no file Voxa writes,
  not the settings and not the action log.
- `Documents/Voxa Meeting Notes.md` — one dated block per call: transcript, decisions,
  action items, speakers. Written by the meeting note tools and read back by them.
- `voxatest commands` — the test suite's catalog of the commands above, used
  to verify that phrasings map to the right tools.
