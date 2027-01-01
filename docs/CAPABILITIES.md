# What Voxa can do

A living list of everything you can ask Voxa, with a phrase to try for each. It doubles as the **test checklist**:
work down it, tick what works, and file an issue for anything that does not.

Say **“Voxa”** first, then the request (or speak straight away in the follow-up window after a reply).

**Status key**

| Mark | Meaning |
| --- | --- |
| ✅ | Works — checked on a real desktop |
| 🧪 | Built and passing its automated tests — needs testing by ear and eye |
| ⚠️ | Partly working — see the note |
| ❌ | Known not to work yet |

Last updated: 2 December 2026 (development build after 0.1.10).

---

## Automated evidence

[VoxaTest's generated capability audit](VOXATEST_CAPABILITY_AUDIT.md) runs 384
deterministic command phrases across 20 categories. A 38,400-check benchmark
records the measured rate and lists every router failure and unimplemented
wishlist phrase. This covers text routing and tool argument validation.

The status tables below remain the source for desktop, audio, model, network,
and hardware behavior. Those paths need the 30-case focused spoken VoxaTest suite
or a real desktop check. Current known limitations remain marked below: the
High neural face needs its developer service, lip sync can trail slightly,
echo can recur at high speaker volume, and speech over loud music still lacks
adaptive noise cancellation.

## Talking to Voxa

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Voxa” … then a question | Caption goes **Ready → Listening → Thinking → Speaking → Ready** | ✅ |
| Ask another question just after her answer | She listens during the follow-up window; no second “Voxa” needed | 🧪 |
| Ask anything while she is answering | She stops and listens (barge-in) | ✅ |
| “Voxa, pause” / press **PAUSE** | Caption **Paused**; everything is ignored until you say “Voxa” | ✅ |
| “Voxa” (while paused) | Back to **Ready/Listening** | ✅ |
| “Pause the music” | Pauses the player, not Voxa | ✅ |
| Press **OFFLINE** | Microphone off, nothing is heard | ✅ |
| “Can I get that in German?” | Repeats the last answer in German. Spanish, French, German, Italian, Portuguese, Hindi and Russian have a natural voice; Japanese, Korean, Chinese and Arabic a robotic one (eSpeak NG). All on this computer | 🧪 |
| “Back to English” | Returns to the character's own language | ✅ |
| “Volume up” … “again” … “do that again” | Repeats the last command (never a delete, a send or a lock) | 🧪 |
| A short reply | She starts speaking while the answer is still being written | ✅ |
| “What can you do?” / “What can you do with files?” | A short spoken list, with phrases to try | 🧪 |
| “How do I say where is the station in Japanese?” | Translates and says it in that language's voice (Japanese: the robotic one) | 🧪 |
| “Interpreter mode English and Spanish” | Two languages alternate: each turn is heard in one and answered in the other's voice | 🧪 |
| “Switch languages”, “What languages am I interpreting” | Flips which side speaks next, and says which pair is open | 🧪 |
| “Good morning” / “brief me” | Date, weather, today's reminders, this month's bills, deliveries arriving today and tomorrow, and the important mail in one short summary — mail is skipped when no mail account is configured or OFFLINE is on | 🧪 |
| Change the wake word in Preferences | Every hint and tip names your word instead of “Voxa” | 🧪 |

## The face

| Try | What should happen | Status |
| --- | --- | --- |
| Click the round portrait (top right) | Grid of 22 characters; picking one switches face and voice | 🧪 |
| Facial Quality → **Low** | Still portrait | ✅ |
| Facial Quality → **Medium** | Lips move with the words; blinks | 🧪 |
| Facial Quality → **High** | Neural face with head movement — on a supported NVIDIA computer, Voxa checks the hardware and disk space, then installs and manages the face server in the app | 🧪 |
| Lip sync | Lips neither early nor late | ⚠️ reported a split second late; adjustable lead is in |

## Questions and the web

| Try saying | What should happen | Status |
| --- | --- | --- |
| “What is Tesla's stock price?” | Speaks the current Nasdaq quote, including after-hours trading when available | ✅ |
| “What is the British pound in USD?” | Speaks the latest GBP-to-USD reference exchange rate | ✅ |
| “What is the current price of Bitcoin?” | Speaks the price your exchange's public ticker reports (Kraken, Coinbase or Bitstamp); no key needed | 🧪 |
| “How much Bitcoin do I have?” | Speaks the balance your exchange holds for your trade-only key | 🧪 |
| “Show my recent exchange orders” | Reads out your most recent orders at the exchange | 🧪 |
| “Buy fifty dollars of Bitcoin” | Refused out loud until issue #43 decides the spending rule; this slice never trades, withdraws or sends funds | 🧪 |
| “Tell me about Spaced Linux” | Searches for the named thing instead of guessing | ✅ |
| “How many wins do they have?” (after a sports question) | Follow-up search using the previous topic | 🧪 |
| “What's 532 plus 789?” / “15 percent of 80” / “square root of 144” | Answered instantly, exactly, without the AI model | ✅ |
| “How many miles is 10 kilometers?” / “72 Fahrenheit in Celsius” | Unit conversion, instantly | ✅ |
| “How many cups are in a liter?” / “what is 5 miles in kilometers?” / “how tall is 180 centimeters in feet?” / “how many ounces per pound?” | Length, weight, volume, time, speed, area, data and temperature, in any combination that makes sense | 🧪 |

## Apps and windows

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Open Brutal Chess” / “Open LibreOffice” | App opens (names are matched by sound) | ✅ |
| “Close Brutal Chess” | App closes | ✅ |
| “Close the browser” | Closes Voxa's own browser only — never yours | 🧪 |
| “Close Brave” | Closes the browser you named | 🧪 |
| “Minimize Pluma” / “Maximize Pluma” / “Restore Pluma” | Window state changes | 🧪 |
| “Show the desktop” | Everything minimizes | ✅ |
| “What's open?” | Lists the windows that are open | ✅ |
| “What window is this?” | Names the window in front | 🧪 |
| “Lock the screen” | Screen locks | 🧪 |
| “Rotate cube right” / “rotate cube left” | Compiz cube turns (uses your Compiz key bindings) | 🧪 |
| “Zoom in” / “zoom in more” / “zoom out” / “reset zoom” | Compiz desktop zoom | 🧪 |
| “Zoom left” / “zoom right” | Moves the zoomed view | 🧪 |
| “Take a screenshot” | Saves a picture of the screen to Pictures | 🧪 |
| “Install the most popular SNES emulator” / “Install GIMP” | Finds it on Flathub, opens it in Spaced Bazaar, presses Install there, and checks it is really installed before saying so | 🧪 |
| “Uninstall Snes9x” | Removes an installed Flatpak app | 🧪 |
| “Spin cube” … “stop” | The cube slowly rotates while zoomed out (like holding ctrl+alt and dragging) until you say stop or give any command, then returns to where it started | 🧪 needs the owner's check on a real desktop |
| “Take a picture” / “show me the picture” | A webcam photo saved to Pictures | 🧪 |

## Music and video

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Play Dirty Old Town by the Pogues” | Plays in VLC, no ads | ✅ |
| “Play the second movement of Beethoven's seventh” | Plays the video in VLC | ✅ |
| “Play UFO on my Audacious player” / “Play Boz Skaggs in Audacious” | Plays the song on the player you name, not the default one | 🧪 |
| “Stop music” | Stops **and closes** the player | ⚠️ works when heard; mis-heard over loud music (see #72) |
| “Pause the music” / “resume” / “next” | Player control | ✅ |
| “Volume up” / “volume down” / “mute” / “unmute” | Computer volume | 🧪 |
| “Set the volume to 40 percent” | Computer volume set exactly | 🧪 |
| “Mute the microphone” / “is my mic on?” | The microphone, off for every program; she says that she can't hear you any more and how to turn it on again | 🧪 |
| “Is my camera on?” / “turn off the camera” | Which program is using the camera. A camera has no switch that a program may use | 🧪 |
| “Turn off the TV” | Stops the channel that she plays, otherwise the TV in the room (Home Assistant) | 🧪 |
| “Dim the screen” / “make the screen a bit brighter” / “set the brightness to 50 percent” / “my eyes hurt” | The light of a laptop's screen; on a computer without one, the picture itself | 🧪 |
| “Speak slower” / “you're talking too fast” / “speak normally” | Her voice gets slower, faster or normal, from that answer on | 🧪 |
| “Say that again slower” | Repeats her last answer, more slowly | 🧪 |
| “Turn on Bluetooth” / “turn off the Wi-Fi” / “is the internet working?” | Wi-Fi, Bluetooth, internet, airplane mode, do not disturb, notifications, the screen and power saving, if this computer has them | 🧪 |
| “My YouTube channel is …” | Remembers your channel | 🧪 |
| “Play the latest video from my channel” | Plays your newest upload in VLC | 🧪 |
| “Play Groove Salad” / “play some ska radio” / “put on the radio” | Internet radio in VLC: SomaFM's ten most listened stations, Bob's Ska Radio, Cowpoke Radio | ✅ |
| “What stations do you have?” / “what station is this?” | Names the stations; says the one playing and its genre | 🧪 |

## Finding and buying

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Get me the cheapest ticket to Hawaii” | Expedia flight search from your current city, cheapest first | ✅ |
| “Read back the flights” / “what are the cheapest flights” / “compare them” | Opens the search in the browser Voxa controls, or reads the page already open, and says the top three aloud, cheapest first, with stops, duration and price | 🧪 |
| “Get me a Lyft to the airport” | Opens a Lyft page with the airport pre-filled and reads the price estimate and time back; nothing is ordered until #43 decides | 🧪 |
| “Find me a cheap hotel in Tokyo for 4 nights” | Expedia hotels, low to high | ✅ |
| “Rent a car in Denver next week” | Expedia car search by price | ✅ |
| “Cheapest used Toyota Tacoma under 20000” | Cars.com by list price | ✅ |
| “Best price on a 4070 Ti Super” | Google Shopping, price ascending | ✅ |
| “Track this package” with a confirmation email pasted | Reads the tracking numbers out of the pasted text, opens each carrier page, speaks the status that page states and keeps an order list; “Where is my filament order?” and “What's arriving this week?” answer from that list | 🧪 |
| “Read back the products” / “what are the best rated” / “compare the prices” / “tell me the top three” | Product search opened in the browser Voxa controls, top three said aloud cheapest first with price and rating | 🧪 |
| “Give me directions to the San Diego Zoo” | Google Maps directions | 🧪 |
| “Where is the nearest gas station?” | Google Maps, nearest first | 🧪 |
| “Book a table for four at Luigi's on Friday at seven” | The restaurant's booking page opens with party size, date and time pre-filled; nothing submitted yet | 🧪 |
| “Plan a three day trip to Rome” / “Read my trip to Rome” / “Forget my trip to Rome” | Plans a trip one line per day in a file and reads it back | 🧪 |
| “My flight to Denver was cancelled” / “I missed my connection to Chicago” | Gives three rebooking options from a web search | 🧪 |
| “Where am I?” | The city you set in Preferences or that Voxa worked out from the network | 🧪 |
| “Show the local weather” | Now, today and tomorrow from Open-Meteo, on the answer card | 🧪 |
| “Play the local news” | Reads the top three headlines for your city (Google News RSS) | 🧪 |
| “Open the news” | Opens the news page instead of reading it again | 🧪 |
| “Live music tonight in my area” | A search for shows near your place | 🧪 |
| “Show me pictures of …” | Image search | ✅ |

## Browsing

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Open my email” | Gmail opens | ✅ |
| “Open Expedia” / “Open spacedlinux.com” | Site opens, known or not | ✅ |
| “Search Wikipedia for …”, “click History”, “go back” | Voxa drives her own browser | ✅ |
| “Download the annual report” | Clicks the link you name, saves the file in Downloads/Voxa and says where it went | 🧪 |
| "Search Wikipedia for …", "click History", "go back" | Voxa drives her own browser | ✅ |
| “Fill in this form” | Voxa reads the form's fields, fills name, address and email from what she remembers, asks for what is missing, and sends only when you say yes | 🧪 |

## Writing and files

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Start dictation” … “stop dictation” | Types what you say into the focused window; caption reads **Dictating** | 🧪 |
| “New line”, “comma”, “period” while dictating | Punctuation | ✅ |
| “Save file” / “load file” / “close file” / “new document” | Sends the app's own shortcuts and asks for a file name | 🧪 |
| “Clean up the text” | Fixes spelling, grammar and clarity in the selected text, or in the whole text of the foreground window when nothing is selected | 🧪 |
| “Read the selection to me” | Speaks the text you have selected in the focused window | 🧪 |
| “What's on my clipboard?” | Reads the clipboard aloud | 🧪 |
| “Summarize this” (select the text first) | Answers in three short sentences | 🧪 |
| “Copy report from Downloads to Documents” | Copies the file, no confirmation | 🧪 |
| “Move holiday video from Downloads to Videos” | Moves the file, no confirmation | 🧪 |
| “Delete old notes from Documents” | Goes to the trash, no confirmation | 🧪 |
| “Empty trash” | Empties the trash | 🧪 |
| “Find the file called budget” | Locates the file by name | 🧪 |
| “Open the file budget in Documents” | Opens it in its usual program | 🧪 |
| “Find files bigger than 2 gigabytes” | Lists the oversized files | 🧪 |
| “Open the Downloads folder” | Opens the folder | 🧪 |
| “What's in my Documents?” | Reads the first few names | 🧪 |
| “Rename report in Documents to final report” | Renames the file, keeping the old extension when the new name has none | 🧪 |
| "Create a folder called Taxes in Documents" | Makes the new folder | 🧪 |
| "Make me an invoice for two office chairs to Acme, net 40 dollars freight 6 taxes 2, terms 15 days" | Numbers the invoice, writes it as a document in Documents/Voxa Drafts and opens it in LibreOffice | 🧪 |
| "Read me the invoice back" | Speaks the last invoice's client, total and due date | 🧪 |
| “Undo that” / “put it back” (after a file action) | Reverses the last copy, move, rename, delete or folder made | 🧪 |
| “Post an issue to GitHub for Voxa” | Asks for a title, then a description (say “stop dictation” to finish), then opens GitHub's new-issue page filled in for you to submit | 🧪 |
| “Send an email to my mom” | Asks for her address the first time (and remembers it), then the subject, then you dictate the message; opens the draft in your mail program for you to press Send | 🧪 |
| “Email Bob about the meeting” | Voxa writes a draft about that topic and opens it for you to review | 🧪 |
| "Mom's email is mom at example dot com" / "what is Mom's email?" | Remembers and reads back email addresses | 🧪 |
| "Any important email" / "how many unread emails?" / "what's in my inbox?" | Reads your own account over IMAP: the unread count, who it is from, what it is about, the important ones first; nothing is sent, moved or marked read (#56) | 🧪 |
| "Read me the email from Sam" | Speaks that message aloud, without marking it read | 🧪 |
| "Reply to Sam" / "answer Mom's email" / "get back to Dave about the invoice" | Finds the newest unread mail from that person, prefills the Re: subject, you dictate the body, and the draft opens in your mail program for you to press Send (#56) | 🧪 |
| "Find my receipts" / "which ticket did I book?" / "where is my package?" | Searches the inbox over IMAP for receipts, tickets and tracking numbers and speaks the amounts, confirmation codes and tracking numbers; read-only, newest first (#56) | 🧪 |
| “Recite The Raven by Poe” / “recite a poem by Edgar Allan Poe” | Says a whole public-domain poem from an online library; “stop” ends it like any reply | 🧪 |
| “What are the dates and amounts in invoice-sample.txt” | Reads the dates, money and names out of a document you name | 🧪 |
| “Summarize our conversation” | A short recap of the turns spoken so far | 🧪 |
| “Make me a presentation about solar power” | Builds slide notes into a deck and opens it in LibreOffice Impress | 🧪 |
| “Find files containing invoice” | Finds files by the words inside them, and never moves, renames or deletes anything | 🧪 |

## About you

| Try saying | What should happen | Status |
| --- | --- | --- |
| “My name is Rhy” / “what is my name?” | Remembers your name and reads it back | ✅ |
| “My address is 12 oak street” / “what address do you have?” | Saves your home address in the settings file and reads it back | ✅ |
| “My phone number is 555 1212” / “what is my phone number?” | Saves and reads back your phone number | ✅ |
| “Forget my address” | Clears it | 🧪 |
| “Remember my passport expires on June 5 2028” / “When does my passport expire?” | Saves a travel document and its expiry and reads the date back | 🧪 |
| A secret, such as a password | Kept in the system keyring (libsecret's `secret-tool`, or the `keyring` command); its value appears in no file Voxa writes and is never said back, only its name. No keyring on the machine means nothing is kept | 🧪 |

## Meetings and calls

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Take notes on the dentist call” | Finds that recording in your usual folders, transcribes it with the local Whisper model, and saves one dated block in Documents: transcript, decisions, action items, speakers | 🧪 (#65) |
| “What did we decide yesterday” | Searches the meeting notes for that day and reads back its decisions and action items | 🧪 (#65) |
| “What did we agree last week” | The same, over the whole of last week | 🧪 (#65) |
| “Read my meeting notes” | Reads back the most recent meeting notes | 🧪 (#65) |
| “Add the action items from the dentist call to my calendar” | Writes that meeting's action items as calendar entries | 🧪 (#65) |
| “Take notes on this call” while Voxa is recording her | ❌ consent-gated capture with a visible indicator is not built; Voxa names the recording you already have instead | ❌ (#65) |

Nothing about a call leaves the machine: the recording is read from your own folders,
the model runs locally, and the note is written into your Documents folder. The decisions
and action items come from plain sentence rules, so they are instant and need no AI model;
speaker names come only from “Name:” prefixes in the transcript, not from voice
identification.

## Spending and bank statements

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Import the statement march 2026” | Reads a bank statement you already have (CSV, text or PDF), categorises every transaction and adds it to your spending log, tagged with the statement's name | 🧪 |
| “Import the same statement again” | Refused, not counted twice: she says it is already in your spending log | 🧪 |
| “Compare this month with last month” | This month against the month before, per category, with the change | 🧪 |
| “How much did I spend on groceries last month” | One category, last month against the month before it | 🧪 |
| “Report on my spending” | A spending report document in Voxa Drafts, opened in LibreOffice, plus a short spoken summary | 🧪 |
| “Set a 200 dollar budget for food” | Holds a category to a monthly budget and says how the month compares | 🧪 |
| “What is the biggest charge this month” | The largest charges, the merchants you pay most often, anything unusually large | 🧪 |
| A merchant no rule knows | Lands in **other** until you correct it; the local model is not wired in yet | ⚠️ |
| “Download my statement from my bank” | Not built: fetching a statement needs browser control (#40, #41) | ❌ |

Nothing about your spending leaves the machine: the file is read from your own disk,
the spending log and the merchant corrections are written on your own machine, and
these commands use no network at all.

## Time and routines

| Try saying | What should happen | Status |
| --- | --- | --- |
| “Set a timer for 5 minutes” / “Remind me at 3 pm to call Bob” | Reminder fires and is spoken | ✅ |
| “Cancel my reminders” | Reminders cleared | 🧪 |
| “What bills are due this week” / “what do I have to pay for this week” | The recurring charges in your spending log that come due in the next seven days, with their amounts | 🧪 |
| “What subscriptions do I pay for” | The charges that repeat month after month, with the amount and how often | 🧪 |
| “Remind me about my bills” | One reminder per recurring charge, spoken on the day it comes due | 🧪 |
| “Take a note: call the vet on Friday” | Appends to a plain text file, Voxa Notes.md in Documents | 🧪 |
| “Write that down” / “remember that” / “type that” | Notes, remembers or types what you just told her, or otherwise her last answer | 🧪 |
| “Read my notes” | Speaks the notes back, newest first | 🧪 |
| “Delete my last note” | Removes the last note from the file | 🧪 |
| “Open my notes” | Opens the notes text file in Documents | 🧪 |
| “Good morning” (a routine you defined) | Runs its steps | 🧪 |
| “Add soccer practice for Emma on Tuesday at 5 pm” / “What’s on for the family this week?” | Keeps a family schedule and reads the week back | 🧪 |
| “Plan a wedding for Saturday” / “Plan a barbecue” | Breaks an event into a plan you can edit | 🧪 |
| “Add dentist on Thursday at 4” / “When am I free tomorrow?” / “Move my dentist to Friday” | Reads and edits appointments in the Voxa Calendar file and names the first gap long enough | 🧪 |

## The computer

| Try saying | What should happen | Status |
| --- | --- | --- |
| “What time is it?” | Answered instantly from the computer, not by the AI model | ✅ |
| “What's the date?” | Answered instantly from the computer, not by the AI model | 🧪 |
| “How much disk space do I have?” | Answered instantly from the computer, not by the AI model | 🧪 |
| “How much memory is free?” | Answered instantly from the computer, not by the AI model | 🧪 |
| “How much battery is left?” | Answered instantly from the computer, not by the AI model | 🧪 |
| “Update Spaced Linux” | Opens Spaced Update and presses its buttons: the OS release update first, then the app updates; you type your password when the desktop asks and she says “please enter your password” when the desktop asks. Checks the installed version against the latest release before saying it worked | 🧪 |
| “Am I up to date?” | Installed and latest Spaced Linux version | 🧪 |
| “Change to the Windows 7 dark theme” | Switches the Spaced Linux desktop theme | 🧪 |

## Pressing buttons in other programs

| Try saying | What should happen | Status |
| --- | --- | --- |
| "Press Update System in Spaced Update" | Presses the named button in that program's window | 🧪 |
| "Click the Install button" | Presses the named button in the window in front | 🧪 |
| "What buttons are there?" | Lists the buttons you can press in the window in front | 🧪 |
| "Read this window" | Reads the text shown in the window in front | 🧪 |
| "Press Save in GIMP" in a program the accessibility bus cannot see | Voxa reads the screen instead: takes a screenshot, finds the control by the text written on it, and clicks there | 🧪 |
| Desktop accessibility off the whole time | The a11y bus is on for the length of one action only, and the value that was there before is put back when the action ends, also when it fails | 🧪 |
| Voxa takes control of another program | She says she is operating that program, and the switch goes back as soon as the action ends | 🧪 |
| Deleting, formatting, paying and buying are never pressed by voice. | Refused by safety rule, before either layer is tried | 🧪 |

## Hearing

| Situation | What should happen | Status |
| --- | --- | --- |
| Voxa speaking at normal volume | She does not hear and interrupt herself (system echo cancellation) | ⚠️ still happens at higher volume |
| Her own voice leaks into the mic while she speaks | The echoed words are dropped, not heard as the user | 🧪 (#88) |
| Adaptive noise cancellation switch on/off | Saves setting and takes effect immediately on running capture | 🧪 |
| Echo mode "WebRTC (recommended test)" | One pipeline with the WebRTC canceller; hidden when unavailable; falls back if it fails | 🧪 experimental (#88) |
| Loud music playing, you say “Voxa, stop music” | Heard correctly | ❌ adaptive noise cancellation is not built yet (#72) |
| “Fox, stop music”, “Xa, pause” (mis-heard wake word) | Treated as the command you meant | 🧪 |
| Background words (“Music”, “As”, “Up”) | Ignored, not sent to the AI | 🧪 |

## Models and setup

| Try | What should happen | Status |
| --- | --- | --- |
| Start Voxa with Ollama selected | Starts Ollama itself; models list within seconds | 🧪 |
| Preferences → Local AI → pull a model | Moving progress bar; list refreshes when done | 🧪 |
| Backend → Strata | Shows Strata's model when Strata is running | 🧪 |
| Backend → llama.cpp | Lists model files even before the server starts | 🧪 |
| Backend → llama.cpp, brains list | Suggests the largest brain this machine fits, and each rung says "Fits this machine" or "Too big for this machine (~N GB)"; no Ollama tag is ever offered (#130) | 🧪 |
| Default brain | With llama.cpp and no model configured, Voxa uses **Spaced 0.8b**, downloaded from the crhy/spaced-0.8b GitHub release (pinned size + sha256); the first-run welcome fetches it and falls back to the Qwen small brain if that download fails; free replies use Spaced's Modelfile system prompt (vd01) | 🧪 |
| Ollama `spaced:0.8b` | Listed for reference; offering it through `ollama create`/file import is out of scope, so the model picker does not add it on its own (vd01) | 📄 docs |
| High selected with a large model | Warns when the two will not fit on the graphics card | 🧪 |
| Look beside the backend selector | A dot and a word: Online, Starting… or Offline | 🧪 |
| Preferences → Big brain → Claude or ChatGPT | The big brain (#116) answers from Anthropic's Claude (`claude-opus-5-5`, effort `medium`) or OpenAI's ChatGPT (`gpt-5`) instead of the local server; the api key is pasted once and kept only in the system keyring, never shown or logged. A cloud brain has 20 s to start speaking (not the local 2.5 s), and the post-answer review runs against it only when you switch "Review answers with the paid big brain" on. Local stays the default and sends exactly what it sends today (crhy/voxa#137) | 🧪 |
| "Show my turn log" | Speaks the summary of the turns logged on this machine (which brain answered, escalation accuracy, review hits, median time to the first spoken word) and names the file; off until switched on, and nothing leaves the machine (#116) | 🧪 |
| "Clear my turn log" | Deletes that file and says where it was | 🧪 |

## On the screen

| Look for | What should happen | Status |
| --- | --- | --- |
| Top-left tips | Change with what you are doing (dictating, paused, music playing …) | 🧪 |
| Small face when Voxa is not in focus | A round talking head floats in the top-right corner of the screen, above other programs, with a one-line status; click it to bring Voxa back. X11 only | 🧪 |
| Whisper model that fits this computer | At the first-run welcome Voxa checks the hardware and switches a too-heavy Whisper model to one this computer runs comfortably (Turbo only with a usable graphics card; otherwise Base, or Tiny on small machines); Preferences show the recommendation and a heavy manual choice warns. (#94) | 🧪 |

---

## Not built yet

Tracked as issues: adaptive noise cancellation (#72), first-boot welcome (#76), slimming the
download (#75), messages, calendar sync beyond one-way pull with collection discovery (both built; two-way, periodic and push stay open), phone calls, purchases and the other assistant plans (#41–#67).
For #41 the first step is in — the keyring wrapper, and the plain profile (name, home address,
phone number) said and read back; speaking a secret by voice is in too: kept and forgotten by name,
the reply names the key only, and the value never reaches the action log. Still open there: using
those fields inside forms.
download (#75), messages, calendar, phone calls, purchases and the other assistant plans (#41–#67).
Email is mostly built (#56): reading over read-only IMAP, summarising, replying by dictation into a draft
the mail program opens for you to press Send (f627), bulk newsletter clean-up with unsubscribe links (f636),
receipt emails filed into the spending ledger (f652), tracking numbers from the inbox into the orders ledger
(f654), and triage — the digest and attention read-back (f645) plus the per-category unread counts,
reply-needed, receipts, tickets, newsletters and other mail (f673, the optional detail argument of
`mail_triage`). Still open for #56: attachments, provider APIs, the Gmail-through-browser fallback and
pressing Send for you; ticket emails are found by `mail_find` but have no filing destination yet.
The record, archive and calendar hand-off of the meeting and call notes (#65) are in; what is left there is
consent-gated live capture with a visible indicator, speaker identification beyond “Name:” prefixes, and a
summary written by the AI model rather than by sentence rules.
download (#75), messages, calendar, phone calls, purchases and the other assistant plans (#41–#67),
and #116's big brain itself — its model choice, the GPU split and the review sampling rate stay open.
---

## Evidence

Rows upgraded from 🧪 to ✅ above, one line each, from Voxa's own action log on
rhY's desktop (`~/.var/app/io.github.crhy.voxa/.local/state/voxa/actions.jsonl`
plus `~/.local/state/voxa/actions.jsonl`). Each row lists the registry tool that
serves it, how many turns used that tool, how many came back `ok=true`, and the
last date it worked. Spoken text, arguments and page detail are never copied in.
Regenerate with `python3 tools/capability_evidence.py <log> ...`. The uses column
shows how strong each label is: some rows (radio, show desktop, the one find_deal
cheapest-search) rest on a single successful turn, so treat them as "seen once and
working", not stress-tested.

| Capability row | tool(s) | uses | ok=true | last seen |
| --- | --- | --- | --- | --- |
| arithmetic sums, percentages, square roots | calculate | 10 | 10 | 2026-11-30 |
| unit conversion (miles/km, F/C) | calculate | 10 | 10 | 2026-11-30 |
| internet radio (SomaFM, ska, radio) | play_radio | 1 | 1 | 2026-11-30 |
| cheapest flight / hotel / rental car / used car / GPU prices | find_deal | 1 | 1 | 2026-11-30 |
| open Expedia / spacedlinux.com by name | open_site | 3 | 3 | 2026-10-10 |
| show the desktop | minimize_all | 1 | 1 | 2026-10-10 |
| what's open / list windows | list_open_windows | 1 | 1 | 2026-10-10 |
| "tell me about X" (named thing search) | web_search | 2 | 2 | 2026-11-30 |
| search Wikipedia / click / go back (her browser) | read_page, click_on, search_web | 4 | 4 | 2026-11-24 |
| say it in another language (Japanese) | say_in_language | 1 | 1 | 2026-11-30 |
| pause / resume / next the player | media_control | 1 | 1 | 2026-11-30 |
| remember name, address, phone | remember_fact | 6 | 6 | 2026-11-25 |
| set a timer / remind me at a time | set_timer | 5 | 5 | 2026-11-25 |
| what time is it | tell_time | 3 | 3 | 2026-11-24 |

Also reconfirmed on the real desktop by the same logs, and already ✅ above:
`open_app` (7 ok of 10), `close_app` (2 ok of 4), `market` (2 ok of 2, the stock
quote), `play_music` and `play_video` (the VLC rows). `change_character` failed
once on 2026-11-30 with no later success, so the face-picker row stays 🧪.
