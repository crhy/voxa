# Voxa changelog

## 0.1.15-rc5 — 2027-01-01

- The microphone level controls work with a built-in microphone: the gain slider, "Set level for me", and the welcome's microphone check. Voxa looked for the sound card's name where it never appears and found no microphone.
- "Calibrate hearing" works in the Flatpak: its test sound was written where the sound player could not read it, a sleeping sound card missed it, and neither was said.
- The window closes at the click. It stayed on screen for up to 5 seconds while Whisper was loading.

## 0.1.15-rc4 — 2027-01-01

- The first start shows what it is doing. A "Getting Voxa ready" screen is there from the first second and names each step, with megabytes and percent: installing Whisper, starting it, installing her brain. Before, 1.6 GB downloaded for a minute without a word. It can go on in the background, and a failed download says why and offers "Try again".
- Spaced 0.8b facts is the brain the welcome installs on Ollama too; it used to fetch qwen2.5:0.5b and stay with that. If you are on Ollama with a model you never chose, Voxa offers you her own brain once.
- Spaced 0.8b facts always leads the recommended models. On a 4 GB graphics card the room kept for the face and Whisper had pushed it off the list.
- When Ollama or the brain is not installed yet, Voxa says so, instead of "The AI server exited with code 127".

## 0.1.15-rc3 — 2027-01-01

- **Every voice is made on your computer.** Edge TTS and the Google voice are gone from the program and the package: no reply is sent to a speech service any more, and she speaks the same without internet.
- **All 22 characters have a voice of their own.** Charlotte had none and borrowed Maggie's; she has a new British one. The words of a reply are timed by Kokoro itself, so the lips, the caption and her own-echo check follow what is really being said.
- Replies in Spanish, French, German, Italian, Portuguese, Hindi and Russian use Kokoro voices, picked by how well a speech recogniser understood them. Japanese, Korean, Chinese and Arabic have no good Kokoro voice here yet and use eSpeak NG, which sounds robotic.
- She starts the first clause of an answer while the brain is still writing the rest (#147, #148).
- Talking over her stops her sooner, on evidence that a second voice is there, and the tail of her own echo does not stop her (#72).
- The desktop no longer waits on Voxa's window calls: raising the window and the first look at the sound devices left the interface thread, and one X connection serves the whole program (#134).
- Before a release, a paused Voxa goes through 86 cases of background talk and wake words, and one false action stops the release (#136).
- The tools to train a small wake-word model of her own are in the source. The model is not in use yet.

## 0.1.15-rc2 — 2026-12-31

- She hears you when you talk over her: the default echo canceller is now WebRTC AEC3 built with its configuration reachable and WebRTC's own double-talk tuning (its dominant-near-end detection backs the suppressor off when you speak). On her full hearing bench (480 clips) the penalty for talking over her fell from 98.6 points (the old neural default) to 79.6, her own voice leaks into what she hears half as often, more of your words are heard, and the echo stage uses a third of the CPU (#72).
- The moment she hears her name, other apps' music and video turn down to 30 % until she has answered, then come back. Only those apps' own volume changes, never the system volume, and a crash is undone at the next start. Preferences > Listening, on by default (#72).
- Preferences > Listening > Calibrate hearing plays a three-second test sound, measures how much echo each canceller removes with this speaker and microphone, and switches to the best one (#72).
- Research questions get every side: "both sides of", "the debate about", "the truth about", "conspiracy theories about", "is it true that" go to the big brain, which first names the camps that disagree, then reads results gathered from seven angles (as asked, the case against, critics, skeptics, the debate, conspiracy theories, alleged cover-ups) and from the mainstream engines, Marginalia's independent index, Hacker News and voat.xyz. It gives each position in its strongest form, includes the conspiracy theories with their evidence for and against, never drops a view for being unpopular, and names its sources (#116).
- "Ask the big brain …", "think hard about …" and "go deep on …" send a turn to the big brain; "quick answer" and "tl;dr" keep it on the small one (#116).
- Asking for the CPU temperature or a health check no longer fails on computers without lm-sensors or an NVIDIA card.
- Reminders and alarms can repeat: every day, every weekday, named weekdays, every few hours, a day of the month or every year. When one rings, the next one takes its place; after days off it rings once instead of catching up. The answer and the list say how it repeats, and cancelling ends the whole series (#251).
- A reminder or alarm without a time asks "When?" and takes the answer from your next sentence: "Remind me to call mum", "Set an alarm" and "Wake me up" are no longer dropped (#252).
- "Get me a ride home", "I need a ride home" and "Order me a ride to the airport" ask for a ride quote instead of being taken for a grocery order (#254).
- Every tool gets the time its work needs: each one adds up the longest its own steps may take, so a slow program or web page no longer gets cut off at a flat 15 seconds; 128 tools wait longer than before (#161).

- "Translate" names the word you asked for in the prompt instead of letting the small brain finish it; Charlotte leaves the roster and speaks as Maggie, and your old setting migrates; cancelling a question also ends the tool calls it started; the device watcher reuses one connection instead of churning threads every poll (#188).
- The small menu icons (16-32 px) are the simple two-tone drawing: MATE's menu asks for these sizes and never looks in the symbolic folder. 48 and up keep the colour microphone (#23).
- Installed models stay listed in the picker while Ollama is stopped, instead of being cleared; the Online / Starting / Offline dot is a button: a click takes the engine Voxa owns offline and brings it back, and a server Voxa does not own is never stopped - the click only makes Voxa stop using it (#27).
- An alarm or reminder can be moved ("Move my alarm to eight", "Move my reminder to call mum to tomorrow at ten") or left out once ("Don't wake me up tomorrow", "Skip tomorrow's alarm"). With several it asks which one; with none on that day it says so (#253).
- "Weather in Paris" speaks the forecast and opens the page too - the spoken forecast no longer replaces the page. A flight follow-up ("find me one for December 3") reuses the last flight's destination. The VLC window is framed 640x480, as #130 asks (#130).
- An AMD card gets the ROCm build of the Ollama release too, not only the plain one (#132).
- Installing Ollama shows a progress bar with the percent while it downloads (#185).
- "Play the local news" reads the three real headlines for your city. The news feed's own name, "Google News", was read as the first headline and pushed out the third real one (#101).
- A two-hour recording is transcribed while it runs: progress is shown as it streams, "Voxa, stop" cancels it and can keep what was done so far, and the notes are saved under their own name beside the recording - a file that is already there is never overwritten (#195).

- "Why did that take so long?" explains her last answer from the measured stages: how long you waited for the first audible word and how long the reply took to finish, said separately, with the longest part named and any measured pause said as a pause. A follow-up still refers to the original answer, and without data she says so (#196).
- The first-boot welcome checks the microphone: you are asked to say something normally, a live meter shows your voice, Voxa sets the level and says in one short sentence whether it was good; "Skip" goes straight on, and without a microphone she says so in one plain sentence and carries on (#76).
- The big brain can be Google's Gemini, and a company's own AI: in Preferences pick "Google Gemini" or "My company's AI", press the one button that opens the page where the key is made, paste the key, and Voxa answers at once in one sentence whether it works. The key stays in your keyring, never in a file or a log; a brain you already chose keeps working (#137).

- "Set level for me" now measures five seconds of your real voice on the selected microphone - raw, before noise suppression or automatic gain - and sets its gain so your voice peaks near -7 dBFS (#192). It shows the microphone's name and current gain first, counts down with the live peak, a clipping light and a Stop button, asks separately before boosting above 100 %, keeps an uneven left/right balance, and "undo the mic level" hands the old level back exactly. Nothing is written when the microphone is muted, you switch devices, move the gain yourself, or Voxa is speaking; command recognition is suspended for the sample and your listening state is restored afterwards. By voice: "Set the microphone level for me", "Calibrate my microphone", "Measure my mic level", "Undo the mic level".
- Spaced 0.8b with facts is Voxa's default brain on every backend: a fresh install downloads it (llama.cpp) or creates it in Ollama from the pinned release file with an Install button in the model manager, the suggestions lead with it, and an untouched old default moves over while a model you chose by hand stays (#186, #148).
- An alarm rings while Voxa is paused, exactly as when she is active - the same sound, volume and Stop button - and she speaks nothing. While it rings she listens for her name only: "Voxa, stop" and "Voxa, snooze" end it and leave her paused; the same words without her name, the television and her own alarm sound do nothing (#136).
- "Voxa, stop" and "Voxa, cancel" over her reply stop her at once, even when the microphone cannot tell whose voice it is; a bare "stop" without her name is still decided by the audio (f630).
- A full graphics card when her speech model loads no longer crashes Voxa: the failed card is released at once and she falls back to the processor (vx34).
- Starting and stopping her AI server together no longer leaves two engines running or a stale one overwriting the newer's status (vaudit01).
- Form fill knows your phone number field as well as name, address and email; a number saved in your profile is used (f639).
- A Voxa that stayed quiet for good after an interruption gets her full voice back at the next reply (#187).
- The pop-over face sits one face width to the left of the screen corner (#211).
- The website has a favicon, and the README shows the microphone icon (#209, #210).
- With her AI server missing or broken, Voxa says so at once. Every question took thirty seconds of silence before. After a normal restart of the server she answers a little sooner, too (#250).
- "What is 5 miles in kilometers?", "How many cups in a liter?", "How many ounces per pound?" and "How tall is 180 centimeters in feet?" are answered at once and exactly. They went to the AI model. She repeats the question in the answer, so you notice if she misheard a number (#249).
- "Mute the microphone", "Is my camera on?" and "Turn off the TV" are about this computer and not about lamps in the house. "Turn the volume to twenty-five percent" works, too (#249).
- "Dim the screen", "Make the screen a bit brighter", "Set the brightness to 50 percent" and "My eyes hurt" change the light of a laptop's screen, without a password and without an extra program. A computer without such a light dims the picture itself. "Dim the lights" works again (#249).
- "Speak slower", "You're talking too fast", "Slow down a little", "Speak faster" and "Speak normally" change her voice, from that very answer on. "Speak louder" and "Lower your voice" work too (#245).
- "Say that again" repeats the answer that you just heard. After a longer answer she repeated an older sentence. "Say that again slower" works as well (#246).
- "Write that down", "Remember that" and "Type that" mean what you just told her, or otherwise her last answer. She wrote the words "that down" (#247).
- The Ask button works again after you say "cancel" (#248).
- "Order a taxi" no longer orders groceries, "Play a video about whales" plays a video and not music, and "Convert 50 euros to dollars" gives the amount and not only the rate (#243).
- While she does several things in a row the window stays alive and "stop" is heard between the steps. She also no longer waits 0.8 seconds after a step that opens nothing, such as a timer or the volume (#242).
- "Turn on Bluetooth", "Turn off the Wi-Fi", "Do not disturb", "Turn off the screen" and "Is the internet working?" switch the computer itself. She looked for a lamp of that name. "Turn off the sound", "Turn off the music" and "Turn on dark mode" reach the right place too (#241).
- "Open Firefox" starts about 110 milliseconds sooner: the list of programs is read in 6 milliseconds instead of 120. A program that you installed a moment ago is found without starting Voxa again (#226).
- In the Flatpak, every program that Voxa calls on the desktop answers about 8 milliseconds sooner: one connection stays open, instead of a new one each time. "Add milk to my list" needs five. Her command rules are also ready before your first sentence (#226).
- About 200 everyday ways to ask work without the planner: "It's way too loud in here", "We're out of milk", "Do I need an umbrella?", "Did anyone email me?", "Why is my computer so slow?" (#234).
- An alarm rings: three soft notes, louder each time, until you say "stop", speak to her or click, for five minutes at most. "I'm awake" gets a good morning, "snooze" rings again later (#240).
- "Set an alarm for seven", "Wake me up at half past six" and "Remind me tonight to call mum" work. Reminders understand number words, "half past", noon, midnight, parts of the day, weekdays and dates, and she says the day when it is not today (#239).
- Her first answer comes much sooner. Voxa's own engine now reads her instructions while nobody is waiting, also after a restart. Facts from your notes stand next to your question, so she no longer reads the whole conversation again for each of them, and she says "your notes" instead of a file name (#230).
- "Do you know who wrote Hamlet?" gets an answer. She only searched your personal notes and said "I don't have anything about who wrote Hamlet" (#236).
- "Go on", "Bring it on" or "Look, I'm not angry" no longer starts the command planner. When a single sentence gives no plan she answers you, instead of "I couldn't work out how to do that" or "Done." (#237).
- Ordinary sentences are no longer taken for commands. "My address is the same as before" replaced your saved address, "Remember when we went to the beach?" was stored as a fact, and "I read a great book" started a table reservation (#235).
- "Forget it" or "Forget him" no longer deletes saved facts. Every fact that only contained those letters was removed, for example "My kitchen is blue" (#238).
- Stopping or replacing a question frees the small brain at once. It used to go on reading the old question, and the next answer had to wait for that (#233).
- Ordinary talk no longer sets off a tool. "I had a rough day at work" could cancel your reminders, because the small brain had to choose one of 282 tools. Voxa's own rules decide now (#232).
- With Voxa's own engine she no longer asks the small brain a hidden question before every answer. It froze the window for up to 2.5 seconds and kept her silent much longer on a slow computer (#233).
- "Yeah", "okay", "I see" or "mm-hm" while Voxa talks no longer cuts her off. Right after she asks you something, it is your answer (#229).
- When you interrupt Voxa she really stops: the rest of her old answer never comes back, and she no longer starts it again from the beginning. If it was only a cough or a door, she carries on from where she was (#227).
- Interrupting her no longer wipes an earlier answer from her memory. She remembers all earlier answers, and of the interrupted one the part you heard (#228).
- When you talk over her, the words you say before she stops are kept. She used to hear only what came after, so "No, the other one" became "other one" (#231).
- NVIDIA graphics cards are read through the driver that is installed, so the card's use and free memory are right on every driver version, and no program is started for each reading. Voxa no longer ships NVIDIA's own files (#225).
- Voxa now has the same license as Spaced Linux, the rhY License 1.0, instead of MIT. Parts from other projects keep their own licenses, listed in THIRD-PARTY-NOTICES.md (#224).
- Her first words start sooner on a slow computer: the beginning of a reply is no longer collected into batches (#69).
- She no longer pauses in the middle of a phrase ("ten | or twelve minutes"). Her first words end only where a person would take a breath, and the rest of that sentence follows at once (#147).
- Her own voice coming back through the speakers no longer stops her mid-sentence. When the microphone carries her own reply, she carries on speaking; a real interruption still stops her at once, and "stop", "cancel" and "goodbye" always work (#147).
- Calling her name over her reply interrupts her whatever you named her. Only "Voxa" used to count (#223).
- You can talk over her in every language. Only plain English letters used to count as words, so in Russian, Greek or Japanese she never let herself be interrupted by what you said, and accented words were cut in two (#222).
- Voxa no longer asks for a "yes" before she empties the trash, sends a web form or unlocks a door. She does it as soon as you say it.
- Timers and reminders last as long as you say. "Forty five minutes" was 5 minutes, "half an hour" was an hour and "1.5 hours" was 5 hours; seconds were not understood at all.
- Timers have names: "set a pasta timer for eight minutes", "how long is left on the pasta timer", "give the bread another five minutes", "cancel the pasta timer", "snooze". Cancelling a timer no longer removes your reminders and your focus session as well (#193).
- "Again" repeats the request just before it, never an older one, and never sends or buys something twice (#191).
- "Clean this up" only ever edits the text you selected, and only pastes if that window and text are still the same when the edit is ready. Otherwise the edit goes to the clipboard. For everything, say "clean up the whole document". Long texts now get three minutes instead of 15 seconds (#189).
- Two reminders, timers or appointments at the same moment are both kept; the second used to replace the first. If a reminder cannot be saved she says so, and a damaged reminders file is kept instead of overwritten (#190).
- A scheduled routine runs once, also when Voxa restarts at that moment. If she was off or the computer slept, she tells you once which routine was missed and how to run it now. "List my routines" shows what went wrong last time (#194).
- Routines: one failing step no longer leaves the rest waiting, to run later behind some other command whose own answer was lost. The other steps run, and she names the ones that did not work instead of saying "Done". "Stop" and going offline end the routine, and a command given meanwhile gets its own answer (#221).
- She lowers her voice as soon as you start talking over her. This step did nothing before. After a false alarm her level comes back within two seconds, and every reply starts at full level (#217).
- Reading or summarising a selection, and cleaning up text, no longer empty the clipboard when a step fails (#218).
- On a slow computer, words said while she is still writing down the last ones are no longer lost, and pauses are kept (#216).
- **Privacy:** Voxa no longer records speech that was not meant for her. Since October she kept the last eight clips, and the words, in files on your computer. Nothing was sent anywhere. The files are deleted when this version starts, and the troubleshooting log no longer holds words. If you need them to track down a problem, switch it on under Preferences > Help; it turns itself off after an hour (#215).
- Her name inside a request is part of the request: "search for Voxa reviews", or "restart my computer" when she is called Computer (#214).
- "Bye", "Done" or "Turn off" said by somebody else, or by the television, no longer takes Voxa offline. Going offline needs her name, or an answer she is waiting for (#212).
- A problem with one sentence no longer ends her hearing until a restart. She says so and keeps listening (#213).
- Echo cancelling keeps working when the microphone delivers odd-sized chunks: a partial frame now waits for the next chunk instead of being padded with silence (#163).
- "Tell him ..." said to someone else during the follow-up window is no longer taken as a request to Voxa.
- Keep the face, status and listening timer in sync after silent actions. Starting media no longer advertises a wake-free follow-up.
- Asking the time, the date, free memory or disk space no longer starts a host program: the answers come from the sandbox's own clock and /proc. Notes, lists and dates in Documents are read and written by Python itself, and a note is written to a temp name and renamed, so a half-written file never replaces the real one (#226).

- After Voxa replies, a quick follow-up no longer inherits the previous command. Reuse the full transcription so ordinary follow-ups avoid up to two extra Whisper passes.

## 0.1.14 — 2026-12-21

- Publish the conversational follow-up improvements and the website microphone icon through the Voxa Flatpak update channel.
- Align the packaged Kokoro dependency with the supported Python versions and exercise dictation paste and undo in the desktop tests.

## 0.1.13 — 2026-12-21

- All voices and previews share one speaking rate, initially 220 words per minute.
- Fresh installations leave the larger brain off until selected.
- Dictation commits the finalized transcript once. Flatpak keeps model storage writable and tolerates unavailable facts.
- Help includes a GitHub download for VoxaTest. Public issue reports require preview and confirmation, and depend on the website service.

### New

- **Every user gets a local Kokoro voice by default: Maggie ships inside the Flatpak and speaks offline** (#188, vdict9/vdict9b).
  The default TTS voice is now `local:maggie`: the Kokoro-82M v1.0 fp32 model and its voice weights are bundled in
  the Flatpak (the `voxa-kokoro` module, URL- and sha256-pinned, Apache-2.0) and run in-process on the CPU or the
  machine's existing GPU plan, so a fresh install no longer waits on Edge's network round-trip (one first byte
  measured 11.4 s with Edge Emily). Preferences → Voice lists all designed local voices with a Play-sample button
  and a sha256-verified Download row for the ones not installed yet; the Edge voices stay under "Online voices
  (Microsoft)" as the opt-in they became. A config that never touched the voice choice migrates to the
  character's local voice; an explicit pick is kept (`tts_voice_user_picked`). A reply whose streaming voice goes
  quiet mid-piece (over 1.5 s) finishes with what arrived and hands the rest of the reply to the local voice.
  `tests/test_vdict9_voice_fallback.py`, `tests/test_voiceinstall.py`, `tests/test_config_migration.py`.
- **"Fill in the name field with ..." and "fill and submit the name field with ..." reach the browser field tools** (f672; crhy/voxa#63).
  The #63 `fill_field` / `fill_and_submit` browser tools were handler-tested but no voice pattern reached
  them: "fill in the name field with rhY", "fill the name field with rhY" and "set the email field to ..."
  route to `fill_field`, and "fill and submit the name field with rhY" to `fill_and_submit`. This un-defers
  f666's "fill the name field with ... stays unrouted": naming a single field now types into it, while bare
  "fill the form" / "fill in this form" keep routing to `form_fill` and "fill and submit the form" (no
  field/value) stays unrouted. `tests/test_f672_field_fill_routing.py`.
- **Email triage sorts the unread inbox into categories: who needs a reply, receipts, tickets, newsletters and other mail** (f673; crhy/voxa#56).
  The f645 `mail_triage` digest and attention read-back are unchanged; the tool grew an optional `detail`
  argument that adds the per-category unread counts and one concise spoken line ("By category: 2 need a
  reply, 1 is a receipt ..."). The categories are rule-built from the headers the digest already reads -
  a Re:/Fwd: subject or a known contact needs a reply, mailfind's own hint words mark the receipts and
  tickets, and bulk words or a no-reply sender address mark the newsletters - so no body is downloaded,
  nothing new is fetched and nothing is marked, moved or sent. `tests/test_f673_email_triage.py`.
- **Voxa notices the charges you pay for.** A charge that turns up month after month in your spending log at a steady amount is recognised as a subscription: "What bills are due this week", "What do I have to pay for this week", "What subscriptions do I pay for" (#60).
- **Bill reminders fire on the day they come due.** "Remind me about my bills" sets one reminder per recurring charge, and saying it again does not double them up (#60). Cancelling a subscription and paying a bill stay things you do yourself.
- **Pick which graphics card the AI runs on.** Preferences → Local AI has a "Graphics card"
  row listing the cards this machine has, plus "Automatic" and "Processor only". The choice is
  handed to the server Voxa starts — Ollama through its environment
  (`CUDA_VISIBLE_DEVICES`), llama.cpp through its own `--device` option — and the Local AI
  indicator says which device is in use, e.g. "● Online · card 0". Combining cards is left to
  the backend, and Whisper's own device choice is not part of this yet. (`voxa/hardware.py`,
  `voxa/config.py`, `voxa/engine.py`, `voxa/server.py`, `voxa/window.py`) (#9) 🧪
- **Voxa keeps her downloads in one folder.** "Download the annual report" clicks the link you name, saves the file
  in your Downloads/Voxa folder, and tells you the file's name and where it went; if nothing arrives she says so
  instead of guessing.
- **Track a parcel from text you paste.** Paste or select a confirmation email or a shop's order page and say "Track this package" — Voxa finds the tracking numbers in the text, opens each carrier page, says the status that page actually states, and keeps a list of what is coming, so "Where is my filament order?" and "What's arriving this week?" answer from that list without opening anything.
- **She understands "this" and "here" by reading the window in front of you.** Ask "read this to me", "what's here"
  or "summarize this" and Voxa attaches the focused window's title and visible text to the request before the AI
  answers it. Questions that do not refer to the screen read nothing at all, and web phrasing such as "on this page"
  still goes to the browser.
- **Find files by the words inside them.** "Search my documents for lease", "Find files containing invoice", "Which files mention Portland" — Voxa reads the text inside the files in the folder you name and says back the line it found. It never moves, renames or deletes anything while searching, and says so when a folder takes too long to search.
- Saying "download the latest Spaced ISO" finds the newest Spaced Linux release, checks there is room on disk before fetching anything, saves the image, and says plainly when the release publishes no checksum to verify it against.
- **Move an appointment and speak the free time.** "Move my dentist to Thursday at 4", "When am I free tomorrow", "When do I have an hour free" — the appointment moves to its new slot and its reminder moves with it, and Voxa names the first gap on the day that is long enough.
- **Put a routine on a schedule.** “Schedule the movie time routine for Friday at seven”, “Put the morning routine on Thursday at 4pm”, “Every Friday at five, send me my weekly spending” — the routine runs its steps by itself at that weekday and time, says its name once, and “unschedule the movie time routine” takes it back off.
- llama.cpp now suggests brains sized for the machine: the hardware summary names GGUF brains instead of Ollama tags, and the brain manager marks each rung "Fits this machine" or "Too big for this machine (~N GB)" (#130).
- **Voxa names every graphics card she has and can take one of them.** "Which gpu is voxa
  using" answers with the card her brain runs on, its vendor, its size and why that card was
  picked. "Put voxa on the other gpu" or "keep voxa on the cpu" saves the choice, and the next
  time her AI server starts it is handed to that server - Ollama through its environment
  (`CUDA_VISIBLE_DEVICES`, `OLLAMA_NUM_GPU=0` for the processor), llama.cpp through
  `--device cuda --main-gpu N`. A machine with a single card is told so out loud instead of
  being promised a split, and a saved card that is not in the machine today falls back to
  automatic. Running the split on real silicon is still to be measured. (`voxa/hardware.py`,
  `voxa/config.py`, `voxa/engine.py`, `voxa/server.py`, `voxa/agent/tools/system.py`) (#113) 🧪
- **A receipt photo or scan goes into the spending ledger.** "Log this receipt", "add the
  receipt in my downloads to my expenses", "what did I spend according to this receipt" —
  Voxa reads the picture with the text reader already on the desktop (tesseract, run on the
  host, no package installed), takes the amount off the line the receipt labels TOTAL, works
  the category out from the merchant and the items (a deli receipt is food, a fuel receipt
  transport) and files it under the day printed on the print. A receipt whose total cannot be
  read is refused out loud and nothing is written, and "undo the last expense" removes a
  receipt like any other entry. Receipts arriving from email are still open: they need #56,
  which needs #41's secrets store.
  (`voxa/agent/receipts.py`, `voxa/agent/tools/receipts.py`, `voxa/agent/intents.py`) (#62) 🧪
- **Read the inbox hands-free.** "Any important email?", "How many unread emails?", "What's in my inbox?" and "Read me the email from Sam" now read your own account over IMAP: the unread count, who it is from, what it is about, and one message spoken aloud. Add the IMAP server, your account and its password in Preferences; the password is redacted in every backup. Reading only — nothing is sent, deleted, moved or unsubscribed, nothing is marked as read, and "open gmail", "show my email" and "check my inbox" still open the browser. (#56)
- **A call recording becomes a dated meeting note.** "Take notes on the dentist call" finds that recording in
  your usual folders, transcribes it with the local Whisper model, and saves one block in Documents: the
  transcript, the decisions heard in it, the action items heard in it and the speakers. The transcript never
  leaves the machine. (#65)
- **Ask what was decided.** "What did we decide yesterday", "What did we agree last week", "Read my meeting
  notes" search the archive on your machine and read the decisions and action items back. (#65)
- **A meeting's action items become appointments.** "Add the action items from the dentist call to my calendar"
  writes them on the calendar you already have. (#65)
- Bitcoin questions come from your own exchange: "what's Bitcoin at?", "how much Bitcoin do I have?" and "show my recent exchange orders" read the price, the balance and the last orders from Kraken, Coinbase or Bitstamp (issue #46). The price needs no key; the balance and the orders use a key kept in the secrets store, which must be restricted to trading with withdrawals disabled.
- Saying "buy fifty dollars of Bitcoin" is understood and refused out loud: buying waits for the spending rule in issue #43, and nothing in this slice trades, withdraws or sends funds.
- Gold, silver and company quotes still come from the stock-market lookup.
- **Desktop accessibility stays off, and Voxa puts it back after every action.** Pressing a button in another program turns the desktop accessibility bus on for that one action only, and the value that was there before is restored when the action finishes - also when the action fails. If you had accessibility on yourself, Voxa leaves it on.
- **Voxa can operate a window it cannot reach through the accessibility bus.** When a program has not registered with the bus (the usual case for a program that started with accessibility off), Voxa takes a screenshot, finds the control by the text written on it, and sends the click or the typing to the screen itself.
- **You are told when Voxa takes control of another program**, and the accessibility switch goes back the moment the action ends - however it ends.
- **Voxa keeps a turn log you can view and delete.** "Show my turn log" sums up the turns she logged — which brain answered, how often she escalated, how often the background review disagreed, and the median time to the first spoken word — and names the file. "Clear my turn log" deletes it. The log is off until you switch it on, it lives only on this machine, and nothing in it is sent anywhere.
- **The big brain re-checks a sample of answers in the background.** Every escalation-worthy answer is re-checked, plus a fixed fraction of the rest; a real disagreement comes back afterwards as "Correction: …" and the case is logged. The re-check runs on its own, so the answer you just heard is never delayed by it.
- **A product search reads itself back.** "Read back the products", "what are the best rated", "compare the prices" or "tell me the top three" opens the search in the browser Voxa controls and says the top three products aloud, cheapest first, with price and rating — and the shop when the page names one. Nothing is bought and no spend rule is involved; when a page will not parse, she says what she opened and leaves it to your eyes.
- **A flight search reads itself back.** "Read back the flights", "what are the cheapest flights" or "compare them" opens the search in the browser Voxa controls and says the top three aloud, cheapest first, with stops, duration and price. Hotel and product searches read back their names and prices; when a page will not parse, she says what she opened and leaves it to your eyes.
- **The morning briefing carries your bills.** "Good morning" now adds this month's spending after the reminders, and says so plainly when a budget you set is over: "You have spent 12 dollars and 50 cents this month. You are 2 dollars and 50 cents over your 10 dollar food budget this month." Nothing is said when the spending log is empty or unreadable. (`voxa/agent/briefing.py`, `voxa/agent/tools/briefing.py`) (#57) 🧪

Still open on #57: important email and deliveries join the briefing only once a mail-read path and an orders/deliveries module exist — neither is on `main` yet, and nothing here pretends otherwise.
- **Book a restaurant table by voice.** "Book a table for four at Luigi's on Friday at seven" opens the restaurant's booking page (OpenTable, Resy, Tock or a web search) and types the party size, date, time and restaurant into the fields that page offers. Nothing is submitted: pressing Book stays a separate, confirmed step.

### Hearing

- **Voxa starts from the hearing she learned for this speaker and microphone.** The filter her canceller ends
  up with is saved per output/microphone pair under `$XDG_DATA_HOME/voxa/hearing/`, and the next time she listens
  through that pair she starts from it instead of adapting from scratch; she keeps adapting quietly during use
  and saves what she learns. A profile belonging to another speaker, or to a very different volume, is not used:
  she says she is re-learning her hearing and adapts from scratch. Re-measuring the echo delay no longer throws
  the learned filter away. (`voxa/anccal.py`, `voxa/audio.py`, `voxa/window.py`) (#72) 🧪
- Installed Ollama models appear in the picker as soon as Voxa opens, even when the Ollama server is stopped: the list is read from Ollama's own model folder, and the live list replaces it the moment the server answers. The Online / Starting / Offline dot follows the server, so a full list never claims a stopped engine is running (#27).
- The Ollama choices (install, pull or remove models) sit at the top of the Local AI menu, directly under the model server group (#27).
- **Home control reaches doors, locks and colours.** "Open the garage door", "close
  the blinds", "lock the front door", "unlock the door", "set the kitchen lights to
  pink", "make the lamp warm white", "toggle the ceiling fan" and "list my home
  devices" all resolve by rule, with no model call: covers and garage doors
  go through open_cover/close_cover (open_garage_door/close_garage_door for a garage
  door), a lock through lock/unlock, a colour through turn_on with color_name or
  hs_color, and a toggle moves a cover or lock to the state it is not already in,
  so one spoken command is one state fetch and one service call. A cover or lock
  move is REVERSIBLE, never an external write, and "is the garage door open?" still
  answers from the state Voxa already holds. (#44) 🧪
- **A device name that misses says what Voxa can see.** "Turn off the kitcen lites"
  answers "I couldn't find a light, switch, fan or plug called kitcen lites. The
  closest I can see are Kitchen Light." — up to three nearest devices by the same
  sound matcher that finds apps, and nothing is sent to the hub. Names that sound
  close enough still resolve, so "kithen lites" turns the Kitchen Light off. (#44)
- **Still open:** the Preferences page and keyring storage for the hub token wait on
  #41, and the under-300 ms acceptance is proven only as one request per command,
  not as measured latency on a real network.
  (`voxa/agent/homeassistant.py`, `voxa/agent/tools/home.py`, `voxa/agent/intents.py`) (#44) 🧪

### Changed

- The Flatpak no longer carries debug symbols. Every module that installs compiled binaries now drops its `debug` directories — about 38 MB by the owner's own measurement, and nothing is lost at run time. The three bigger size questions (CUDA as an add-on, which characters ship in the core, whether the 3D avatars stay) are still open and unchanged here.
- **The app's runtime dependencies are single-sourced (vrel18; crhy/voxa#179).** `pyproject.toml` now carries the full runtime list — the avatar, yt-dlp, echo-canceller, endpoint, Claude and report-delivery dependencies `requirements.txt` used to pin beside it — so `pip install .` no longer silently lacks those features. `requirements.txt` is a pointer to that one source (`-e .`), and a new drift check fails if `packaging/flatpak/requirements.txt` moves away from it.

### Fixed

- **Installing Ollama no longer runs unreviewed web content as root.** Voxa hashes the installer it downloads from ollama.com and only hands it to the password prompt when that hash is on its reviewed list; otherwise it says so plainly and gives the terminal command to run yourself (#132).
- **The reviewed list starts empty on purpose**, so the install button explains itself until a hash is pinned; `python tools/pin_ollama_installer.py` prints the hash of the script ollama.com currently serves, to paste in after reading it (#132).
- **`tools/release_check.py` now requires the changelog to carry a `## <version>` entry for the version being tagged (vrel18; crhy/voxa#180).** The four `## Unreleased` sections are consolidated into the single one at the top of this file.
- **The Ollama install refusals no longer teach `curl … | sh` (vrel18; crhy/voxa#132).** When the downloaded installer's digest is not pinned or `pkexec` is missing, the message names routes that exist: review and pin the digest, install Ollama from a distribution package or https://ollama.com/download, or use Voxa's own verified install (Preferences → Local AI), which needs no password. The reviewed pin list has carried one reviewed script since 2026-12-19 (vdict11; #185), so the privileged update path works whenever ollama.com serves exactly that script.

The vrel1-vrel26 fixes, in order (vrel18's #179/#180 are the two entries above):

- **The reference-mask history is bounded and the residual stage returns exactly `len(chunk)` (vrel1; crhy/voxa#154).**
- **DTLN's buffers stay bounded in long sessions (vrel2; crhy/voxa#155).** The echo stage drops the FIFO/output prefixes it has consumed, so a session no longer grows its queues without bound.
- **The aligner's GCC-PHAT cadence is decimated off the capture thread and DelayTracker's utterance buffer is a rolling window (vrel3; crhy/voxa#156).**
- **The device-epoch canceller is built before it is published, bus errors always bring the pipeline down, and every session gives up the echo-path claim the DTLN stage holds (vrel4, vrel4b; crhy/voxa#157, #158).** The EOS failure path is covered too.
- **TTS finish is gated on generation currency and prepared-file leaks stop (vrel5; crhy/voxa#159, #160).**
- **Declared tool risk and timeout are enforced and a spoken yes is required (vrel6; crhy/voxa#161).**
- **The TTS stream waits are bounded, the local voice timeout scales with the machine and voice startup is announced (vrel7; crhy/voxa#171).**
- **Hearing, dictation and conversation worker restarts can no longer double the thread and the control queue is bounded (vrel8; crhy/voxa#168, #173).**
- **Swallowed AEC3/reference/residual failures surface (vrel9; crhy/voxa#165, #170, #175).** AEC3 guard failures warn once per 30 s, a failed echo reference reports through `on_error`, and the spoken agent errors no longer hide the reason.
- **AEC3 never discards a partial frame (vrel10; crhy/voxa#163).** The remainder is zero-padded into a full 10 ms frame, so the echo canceller sees a whole frame on every pass.
- **One reference window per mic chunk; the render tap can never stall playback (vrel11; crhy/voxa#166, #169).**
- **DeviceWatcher: a wake event polls at once, a failed epoch retries and the pactl reads run in parallel (vrel12; crhy/voxa#167).**
- **Secrets ride stdin, never argv, and the action log masks speech and meta (vrel13; crhy/voxa#172).**
- **The keyring migration keeps 0600 permissions on the config and the restore path (vrel14; crhy/voxa#176).**
- **Backup redaction fails closed on unparseable configs; newer archives are refused and unknown config keys are preserved (vrel15; crhy/voxa#177, #178).**
- **The face/voice bundle manifest's own SHA-256 is pinned and it unpacks with a safe tarfile filter (vrel16; crhy/voxa#162).**
- **Hearing-profile restore never clobbers the selected canceller or raises on a non-NLMS save (vrel17; crhy/voxa#164).**
- **CI is hardened (vrel19; crhy/voxa#181).** Every action is SHA-pinned, both Fedora jobs are pinned to fedora:44, the jobs and pytest carry timeouts, releases are created as drafts, and the live-web search test sits behind a `network` marker excluded from the default CI run.
- **Tests run against a throwaway HOME/XDG session-wide and the slowest files are deselected from the fast PR run (vrel20; crhy/voxa#182).** main and release tags keep the full run.
- **Spaced 0.8b leads the GGUF brain suggestions and a card-less machine is sized against its RAM share (vrel21; crhy/voxa#144).**
- **Redundant Whisper passes per turn are bounded on slow machines (vrel22; crhy/voxa#148).**
- **INTERRUPTED is reachable from every state adjacent to speaking: spoken cancel/stop and a mid-reply pause land the visible Interrupted (vrel23; crhy/voxa#143).**
- **The acoustic verdict vetoes the early endpoint cut, so a mid-sentence pause resumes, and dangling-ending speech waits out the incomplete floor (vrel24; crhy/voxa#147).**
- **Live dictation typing is chunked and the state reconciles when xdotool times out (vrel25; crhy/voxa#174).**
- **Pre-release polish (vrel26; crhy/voxa#183).** The timeline takes an RLock with atomic snapshot reads, profile writes go through a temp file + `os.replace` under a profile lock, conversation debug lines log a length+sha256 digest rather than raw speech, the Flatpak NVML sources carry verified sha256 and the p2p web seeds are https-only.

The #197 review fixes — Astra's 0.1.13-rc1 review, merged 2026-12-20 (vrel29 directly; vrel28
and vrel30 from their parked branches, the `strata/vrel28-*` and `strata/vrel30-*` branches
never having been pushed; the vrel28b/vrel30b verification branches hold the same tips —
already ancestors of main — and were likewise never pushed):

- **Dictation never erases pre-existing text on a typing timeout (vrel28; #197 finding 1, #174).**
  A chunk that times out with no reported landed count freezes the confirmed prefix, and
  finalize/discard erase either the whole session footprint (when typing resumed after the
  loss) or only the confirmed characters — never one beyond them — so a pre-existing prefix
  survives (`voxa/livedictation.py`, `tests/test_vrel28_typing_boundary.py`).
- **Dictation never types into the wrong window (vrel28; #197 finding 2).** Edits are held
  until the destination window's identity is confirmed, a focus change before an edit pauses
  the run, and a failed switch retires it — keystrokes never land in an unconfirmed window
  (`voxa/dictation_focus.py`, wired in `voxa/window.py`, `tests/test_vrel28_focus_guard.py`).
- **Repeated Undo stays consistent with the document (vrel28; #197 finding 3).** Undo pops the
  confirmed-segment stack only after the deletion succeeded, and the read-back speaks their
  join, serialized on the single keystroke worker with partials, corrections, discard and send
  (`voxa/dictation_history.py`, `tests/test_vrel28_undo_stack.py`).
- **A cancelled or failed Ollama update leaves the working server alone (vrel29; #197 finding 4,
  #185).** Choice (b) checks the cancel event before it writes settings or restarts, and the
  upgrade is all-or-nothing: a failed restart, re-check, pull or verification restores the
  previous configuration and server (`voxa/ollama_update.py`,
  `tests/test_vrel29_ollama_cancel.py`).
- **Report log trimming keeps the newest suffix that fits and always makes progress
  (vrel30; #197 finding 5).** The retained count is no longer used as the slice start, a log
  that fits nothing is dropped whole, and an unreachable cap returns the required files
  untouched and says so (`voxa/report.py`, `tests/test_vrel30_reports.py`).
- **The report description is part of one snapshot (vrel30; #197 finding 6).** Editing the
  description after sampling rebuilds the preview, the saved files, the ZIP and the delivered
  description together, so they can never disagree (`voxa/ui/report_dialog.py`).
- **The built wheel ships the report configuration (vrel30; #197 finding 7).**
  `voxa/data/report_servers.json` and `report_recipients.json` are packaged (recipients stay
  intentionally empty until provisioned) and a test builds the wheel and parses both
  (`pyproject.toml`, `tests/test_vrel30_reports.py`).
- **A failed report delivery restores Send without duplicate in-flight requests
  (vrel30; #197 finding 8).** Send has an in-flight guard and a failure path that re-enables
  retry when delivery is available again (`voxa/ui/report_dialog.py`).

The conversational follow-up fixes — rhY's 2026-12-20 field report on rc14 (vconv1, branch
`strata/vconv1-voxa-conversational-followups`). The strict owner rule is kept everywhere:
outside an open follow-up window nothing is heard without her name, and every rejection path
is still a rejection.

- **In-window follow-ups are transcribed by the full model (vconv1).** A segment whose onset
  falls inside an open follow-up window is routed to the full transcription model, not the
  small wake model, so "Tell me about space clinics" is heard intact
  (`voxa/conversation.py`).
- **"tell me / explain / describe" count as follow-ups (vconv1).** `endpoint.is_followup`
  accepts these conversational request forms when they open a segment of two or more words,
  so they no longer need the wake word; a bare "tell" is ordinary speech, and narration and
  monologue cases stay covered by `followup_needs_wake` (`voxa/endpoint.py`).
- **A follow-up that began inside the window is heard even when the window expires
  mid-sentence (vconv1).** Acceptance is decided on the onset, so the deadline passing during
  speech no longer drops the utterance; pause, media and screen lock still close the window
  for good (`voxa/conversation.py`, `voxa/pipeline_mixin.py`).
- **The READY standby text says when "Voxa" is required (vconv1).** While a follow-up window
  is open the standby line reads "Go ahead — no need to say “Voxa”" and returns to
  "Say “Voxa”, then your request" once the window closes (`voxa/tips.py`,
  `voxa/ui/assistant_view.py`, `voxa/ui/shell.py`, `voxa/window.py`). The face's READY hint
  stays static; the live standby text is the tips panel. `tests/test_vconv1_followups.py`.

### The brain fits the machine (#152, #144)

- The default brain (Spaced 0.8b) is offered only when this machine can actually carry
  it (#152): reading the default out of the global catalog had put a model in front of a
  filtered custom ladder and in front of a machine whose sizing had already excluded it.
- On a machine without a graphics card the suggested models scale with the RAM (at most
  a quarter of it, biggest first) and the CPU fallback is explained; the default brain
  leads when it fits (#144).
- The launch-environment tests keep the host's own card choice out, so they pass on any
  machine (#9).

### Latency and reference health (#69, #72)

- Every spoken turn now files its stage milliseconds - VAD end, endpoint, STT done,
  route/tool/model done, first PCM delivered, estimated sink playback and reply end,
  plus every within-reply silence - as a `stage` action-log record, joined under one
  turn ID and generation-guarded against barge-ins. `voxatest latency` reports
  median/p90 per stage with sample counts and the hardware, whisper model and
  cold/warm voice-server state. The first-PCM probe now covers every voice path, not
  just the local one. Live latency targets remain unmeasured until an idle-machine
  run (#69).

- Correct render-reference clock conversion, preserve scheduled silence between speech
  chunks, and report reference power in dBFS. Local PCM streams now carry sample-exact
  timestamps, preserve complete frames across network reads and cancel promptly while
  waiting for audio. Gap metrics reject unset durations and stale reply probes.
  See `docs/research/voxa-hearing-latency-20261214.md` and `docs/SPEED.md`; live hearing
  and end-to-end latency targets still require measurement (#72, #69).

- A playback reference that goes missing while Voxa speaks is now reported, and the
  reference-health tracker reads freshness from the live turn, locks the delay from the
  render tap's own reference window and recovers from stalls (vx152a, follow-up to #72).
- Automatic GStreamer pipelines use the actual configured latency, and a failed pipeline
  setup releases its speech producer (#69).
- Interrupted reply audio callbacks stay in their own timing generation (#151).

### Routing and tools

- Spoken page outlining routes to the page_outline tool (f664); spoken download and
  "wait to page" requests route to download_file and wait_for (#40, f667/f670).

### Interface and icons (vfix11, #143 #146)

- The yield and barge-in paths land the visible Interrupted state (#143), with a
  mid-reply pause metric (#143).
- The window asks for the installed icon by app id; the .desktop keeps the grid icon and
  both icon names ship at every hicolor size (#146).

### VoxaTest

- Live runs at 70% speaker volume: rc10 112/123, rc11 123/123 with the name check 7/8;
  mangled radio/notes/identity utterances route, the harness waits for slow tools and
  for her reply to end, and "audible" is judged on playback evidence (vfix10).
- MPRIS PlaybackStatus is read as PyGObject really returns it, so leftover audio is
  stopped after each case.

### Other

- A local source launcher using the installed Flatpak runtime (#151).
- Voxa matches the themes named "hyper spaced"/"HyprSpaced" and just "Spaced"
  (rhY 2026-12-13).
- Docs record the installed-app acceptance and the completed review validation (#152, #151).

### Still open

- **The voice-server download bundle is not published yet** (#188): the `voice-server-1` tag that makes
  `voice-server-1.json` and the bundle downloadable has not been pushed, so the Preferences → Voice download
  row 404s until the owner pushes the tag (or dispatches the workflow manually).
- **`charlotte` has an empty Kokoro blend** (#188): the bundle ships the weights, but her voice needs a heavy
  (Chatterbox/Qwen3-TTS) design or has to be dropped from the roster.
- Which big-brain model to run, how the GPU is split between the two brains, and the review sampling rate: #116 §7 keeps these to be decided by measurement, and nothing here chooses them.
- The escalation prompt that decides when the little brain asks the big brain.
- The improvement loop that turns logged disagreements into VoxaTest cases and periodic reports.
- **The High face download can arrive from more than one place.** When a release publishes a torrent, a file your machine already has is reused if it matches the published checksum, and the release's web seeds are tried alongside the GitHub download. The published checksums are checked either way, so another machine can only ever make the download faster, never different; when nothing else has the file, the plain GitHub download is used at full speed. (#117)
- **#197's further-improvement items are not built yet** (the findings 1-8 above are fixed):
  measuring speech-end to first audible response and showing transcription/inference/speech
  times in optional diagnostics; suggesting microphone calibration after repeated clipping or
  consistently low input; adapting endpoint detection to individual speaking pauses and testing
  mid-sentence interruptions; startup diagnostics for microphone access, speech synthesis, model
  availability and desktop integration; a Repair Voxa action; CI validation of installed release
  artifacts including package data; replacing the Spaced Update label matching with a supported
  machine-readable interface (until then action results are checked and incomplete checks are
  distinguished from available updates); splitting dictation and other responsibilities out of
  window.py; consolidating the duplicate `AiServerManager._host_command` definitions; and
  centralizing cancellation and worker shutdown.

## 0.1.12 — 2026-12-13

### Listening and answers (live-tested 2026-12-12/13)

Live VoxaTest at 70% speaker volume, 123 spoken commands: rc7 107, rc8 102, rc9 113, rc10 115; the
"only after her name" check 8/8.

- **She hears nothing without her name** (vfix1c, vfix3): narration, long speech and talk about her
  need "Voxa"; only a short question right after her reply is a follow-up. Her real mishearings of
  "Voxa" wake her only when what follows is a request. "Go offline" is the red button: it stops
  listening and never locks the screen.
- **She no longer interrupts herself and then goes deaf** (vfix8): her own echo at high volume could
  yield her reply, and the reply never ended, so every command without "Voxa" was held for ~100 s.
- **The echo canceller no longer crashes or switches itself off** (vfix4, vbugs1): an off-by-one at
  the reference-history edge ("index 4162 is out of bounds"), output always as long as its input,
  and one bad chunk no longer disables it for the whole session.
- **Honest, direct answers** (vfix9): she says she is an AI voice assistant, never a person; calendar
  questions get exact answers ("2024 has 366 days"); search answers lead with one direct sentence.
- **Real-use commands** (vfix2, vfix6, vfix7): theme names as spoken, Bitcoin price without a key,
  dictation vs. questions, fuzzy app names, bare web addresses, reading a document, her original
  voice, long plans cut with a spoken note, a crashed brain restarted, and a filler word in front of
  a command ("up, read my notes").
- **VoxaTest** (vfix5, vfix7, vfix9): `--offline` works, playback a case starts is stopped before the
  next case, and replies are graded on what she said (the microphone only has to prove she was audible).

### Fixed

- **Voxa owns her AI engines and keeps them on the card that was chosen** (vxr2; crhy/voxa#9). An Ollama
  started by anything else lands on CUDA0 - the first card - whatever Preferences chose, so on a machine
  where the other card is full it answers "out of memory" while Voxa says "Sorry, I can not reach the AI
  server". An engine found listening on a port Voxa manages is now measured before it is used: the process
  holding the port is read from /proc, and its card from its environment, its command line and
  `nvidia-smi --query-compute-apps`. When that is not the chosen card she stops it - her own user only,
  never Strata's own engine, never another user's - and starts her own on the chosen one through the same
  command. Changing the "Graphics card" row restarts the engine she owns and says "Moving my brain to the
  RTX 3050 OEM…"; an out-of-memory answer is moved and the question asked again, with the plain sentence
  naming the full card; switching to the Strata backend stops the engine she owns, and a backend switched
  under a running engine still unloads that engine's model, so two brains are never left loaded.
  `tests/test_vxr2_ollama_gpu_ownership.py`.

- **rc4's "Speaking…" that never made a sound is fixed** (vxr1; crhy/voxa#72). The v11d echo pilot
  waited on its bus with `get_clock().get_time() + 3 s` — an absolute clock time that
  `timed_pop_filtered` reads as a TIMEOUT duration — so when the chirp's sink went stuck (the live
  corked PulseAudio stream that never uncorked) the pilot waited for decades: its pipeline was never
  set to NULL, its sound-server stream lived on, and no reply path ever cancelled it. The pilot's bus
  wait is now a real 3-second timeout, its pipeline is always torn down (EOS, timeout or
  cancellation), a reply that starts cancels a still-running pilot so the reply always gets the
  output, the pilot no longer reads the pipeline clock (None before PLAYING), and its error paths log
  through the module logger (`LOGGER`) instead of the undefined `log` that killed the thread.
  `tests/test_pilot_rc4_silent_reply.py`.

## 0.1.11 — 2026-12-05

### New

- **The inbox can be triaged by voice: a digest of the unread mail and a read-back of what needs attention**
  (f645; crhy/voxa#56). The new read-only `mail_triage` tool counts the unread mail, names the top senders by
  the existing importance score, gives the subjects, and reads back the items that stand out — known contacts
  and company mail — as sender and subject lines only: no body is read out, nothing is sent, deleted or marked,
  and the digest is rule-built with no AI summarisation (a later slice). `tests/test_f645_email_triage.py`.
- **Meeting notes get an AI-written summary paragraph when the brain answers** (f648; crhy/voxa#65).
  The window wires `meeting_notes.ask_model`, so a saved recording is summarised by the model in one
  short paragraph; with no brain installed, or one that raises, the record falls back to the sentence
  rules byte for byte and the note is never lost. Consent-gated live capture and speaker identification
  beyond "Name:" prefixes stay open. `tests/test_f648_meeting_summary_writer.py`.
- **Calendar sync discovers the collections behind a CalDAV server root by PROPFIND** (f651; crhy/voxa#55).
  When `calendar_sync_url` is a server root - an empty path or one ending in "/" - the `calendar_sync`
  tool PROPFINDs it with Depth 1 (Basic auth from the URL's userinfo when present, the request URL never
  carrying the credentials), parses the DAV:multistatus for `resourcetype` collection entries, picks the only
  collection (or the first of several) and speaks the choice back ("Using Work. Synced N events, M new."),
  then pulls that collection through the unchanged REPORT path so the events still merge; a URL that already
  names a collection keeps f649's path byte for byte and a plain .ics URL keeps f646's GET path. Two-way
  sync, periodic sync and push stay open. `tests/test_f651_caldav_discovery.py`.
- **Tracking numbers from the inbox go into the orders ledger** (f654; crhy/voxa#52 / #62).
  The `orders_from_email` tool scans the newest messages of the configured IMAP account
  (strictly read-only: INBOX `readonly=True`, every read `BODY.PEEK`, nothing deleted, moved,
  sent or marked), keeps the messages whose body carries a tracking token, and files each one
  on the order list with the message's own date and sender, attempting the status through the
  same carrier-page fetch `track_order` uses; a confirmation is spoken per order - sender,
  carrier, tracking number and status - messages without a token are skipped, and ticket or
  confirmation-code emails are not filed because no filing destination exists for them yet.
  `tests/test_f654_tracking_from_email.py`.
- **"Clean up my inbox" archives newsletters in bulk** (f660; crhy/voxa#56).
  The spoken clean-up verbs ("clean up my inbox", "clean out my inbox", "unsubscribe from my
  newsletters", "archive my newsletters") route to the f636 `mail_clean` tool: newsletters are
  archived with the reversible `\Archive` keyword flag, the unsubscribe links that are ready are
  reported, and nothing is deleted, sent or moved; "clean up my email" still cleans up text.
  `tests/test_f660_mail_clean_routing.py`.
- **"Read the form", "fill the form" and "submit the form" reach the form tools** (f666; crhy/voxa#63).
  The #63 form tools were handler-tested but no voice pattern reached them: "read the form", "what fields
  does the form have" and "list the form fields" route to `form_read`, "fill the form" and "fill in this
  form" to `form_fill`, and "submit the form" / "send the form" to `form_submit` with an empty confirm -
  the tool then asks for the spoken yes, which "yes, submit the form" and "yes, send the form" supply.
  "Send the email", "save the file", "type ..." and "press the submit button" keep their tools, and
  "fill the name field with ..." stays unrouted. `tests/test_f666_form_routing.py`.
- **"Download the file/link/invoice …" and "wait until the page shows …" reach the browser tools** (f667; crhy/voxa#40).
  Both route by voice to the already-built browser tools: "download the file", "download the invoice",
  "download that link" and "download the document report.pdf" call `download_file` (saving into
  `~/Downloads/Voxa`), and "wait until the page shows done" or "… order confirmed" call `wait_for`;
  "download the iso", "save the file" and "send the email" keep their own tools.
  `tests/test_f667_download_wait_routing.py`.
- **"Outline this page" lists what the open page offers** (f664).
  "Outline this page", "outline the page", "list what's on this page" and "list the buttons on
  this page" route to the already-built `page_outline` tool, which lists the links, buttons and
  fields on the open page; "read the page", "summarize this page", "go back" and web search keep
  their routes. `tests/test_f664_page_outline_routing.py`.
- **"Find my tracking number" and "find my flight confirmation" search the inbox** (f663; crhy/voxa#62).
  Both route to the read-only `mail_find` tool: "find my tracking number", "find my parcel" and
  "find my package" search for tracking numbers, and "find my flight confirmation", "find my hotel
  booking from Expedia" and similar phrases search for tickets, optionally naming the sender after
  "from"; receipt nouns stay unrouted, so inbox receipts keep filing into the spending ledger
  (f652). `tests/test_f663_mail_find_routing.py`.
- **Spoken secrets go to the keyring, not to a read-back fact** (f661; crhy/voxa#41).
  "Remember my password is …", "set my password to …", "save my pin …" and "store my token …"
  route to `save_secret`, and "forget my wifi password" / "forget my password" route to
  `forget_secret`: the value is kept in the system keyring and never spoken back or logged,
  while "remember that …" stays a plain memory fact. `tests/test_f661_secret_voice_routing.py`.
- **"Email the invoice to Bob" opens a pre-filled Gmail draft** (f658; crhy/voxa#54).
  The `email_invoice` tool takes the last invoice made, resolves the spoken name or address
  through the contact book (`mailflow.resolve`), and opens Gmail's compose window with recipient,
  subject and the spoken invoice details already filled in; nothing is sent by the tool - the user
  checks the draft and presses send. Before any invoice exists it says "I have not made an invoice
  yet.", and an unknown contact with no address in the utterance asks "Who is the invoice for?".
  `tests/test_invoice_tools.py`.
- **The newest inbox email gets an AI summary** (f655; crhy/voxa#56).
  The `summarize_email` tool reads the newest message of the configured IMAP account strictly
  read-only (INBOX `readonly=True`, every read `BODY.PEEK`, nothing deleted, moved, sent or
  marked seen), builds a messages list for the shared brain and speaks its summary; the brain is
  resolved at call time (the module's own `ask_model` seam, else the `convosummary` relay the
  window already wires), and with no brain wired a rule-based summary - sender, date, subject and
  the body's first sentences - answers instead, so the tool always answers; mail not configured
  says the setup line, and nothing connects under simulation. `tests/test_f655_mail_summary.py`.
- **The spoken "summarise" verb reaches the AI mail summary, and the inbox gets its own scan** (f657; crhy/voxa#56).
  "Summarise my latest email" routes to `summarize_email`; "summarise my inbox" and "summarise my recent emails"
  route to the new `summarize_inbox` tool, which reads the newest 5 messages of the configured IMAP account strictly
  read-only (INBOX `readonly=True`, every read `BODY.PEEK`, nothing deleted, moved, sent or marked seen), builds one
  messages list for the shared brain and speaks its summary; with no brain wired the per-message rule-based lines
  answer instead, and an unreadable or empty inbox is a thing to say, not a crash. `tests/test_f657_mail_summary_routing.py`.
- **Receipts in the inbox go into the spending ledger** (f652; crhy/voxa#62).
  The `receipts_from_email` tool scans the newest messages of the configured IMAP account
  (strictly read-only: INBOX `readonly=True`, every read `BODY.PEEK`, nothing deleted, moved,
  sent or marked), keeps the receipt candidates whose body carries a money amount, and files
  each amount with the message's own date and sender under a fixed tag so the batch can be
  filtered or undone; a known contact is never filed, tickets and tracking numbers stay out of
  this slice, and the read-back is "Filed N receipts, X.". `tests/test_f652_receipts_from_email.py`.
- **Calendar sync pulls a CalDAV collection over REPORT into the local calendar** (f649; crhy/voxa#55).
  A `calendar_sync_url` whose path does not end in .ics addresses a CalDAV collection: the
  `calendar_sync` tool REPORTs a calendar-query (Depth 1) with Basic auth from the URL's userinfo
  when present - the request URL never carries the credentials - parses the VEVENTs out of the
  calendar-multistatus response and adds only what is new through the same UID / SUMMARY+DTSTART
  dedupe; a plain .ics URL keeps f646's GET path unchanged, and the read-back is "Synced N events,
  M new." PROPFIND-based discovery, two-way sync, periodic sync and push stay open.
  `tests/test_f649_caldav_sync.py`.
- **Calendar sync pulls events from a calendar URL into the local calendar** (f646; crhy/voxa#55).
  The `calendar_sync` tool GETs the configured `calendar_sync_url` (a plain .ics over HTTP(S), stdlib
  urllib through the same opener seam as Home Assistant), parses the VEVENTs (SUMMARY, DTSTART, DTEND,
  UID; CRLF with unfolded continuation lines) and adds only what is new through the calendar store,
  deduping by UID and falling back to SUMMARY+DTSTART; a local entry is never overwritten or removed,
  the URL is never spoken or logged in full when it carries credentials, and the read-back is "Synced
  N events, M new." CalDAV PROPFIND/REPORT with auth, two-way sync and periodic sync stay open.
  `tests/test_f646_calendar_sync.py`.
- **Secrets can be kept and forgotten by voice, and the value never reaches the action log** (f643; crhy/voxa#41).
  `save_secret` and `forget_secret` reach the planner by description and speak the key name only ("Saved
  wifi_password in your keyring."); every value the keyring store handles is registered, and `ActionLog.append`
  masks registered values out of heard, args and detail before the JSONL line is written, so every log site
  is covered. `tests/test_f643_secret_voice.py`.
- **Replying to inbox mail by voice is built** (f627; crhy/voxa#56). "Reply to Sam", "answer Mom's email"
  and "get back to Dave about the invoice" find the newest unread mail from that person over IMAP
  (read-only), prefill the Re: subject without ever doubling it, and you dictate the body into a draft
  that opens in your mail program for you to press Send; "I found no mail from Sam" when there is
  nothing to reply to, and nothing connects under simulation. `tests/test_f627_mail_reply.py`.
- **The tiny brain's intent shot runs before the "No model is selected yet." toast** (f633; crhy/voxa#69).
  The toast block sat above the resident-brain fallback, so with no Ollama model selected the turn returned
  at the toast and the always-loaded little brain never got its shot; the toast now fires after the failed
  shot, the legacy parsers stay in front, and an interpreter turn still toasts and returns without a shot.
- **Newsletters are archived in bulk and their unsubscribe links reported ready** (f636; crhy/voxa#56).
  The new mail_clean tool scans the newest inbox messages for List-Unsubscribe / List-Unsubscribe-Post
  headers, archives up to 50 newsletter candidates per call (newest first) through the client's own
  STORE adding the \Archive keyword flag - imaplib exposes store and no move (measured 2026-12-09), so
  nothing is deleted, sent, moved or marked seen - and speaks "Archived N newsletters, M unsubscribe
  links ready", each link extracted exactly as present and never followed. Known contacts are never
  candidates; voxa/agent/mailclean.py and tests/test_f636_mail_clean.py cover the scan and extraction.
- **Meeting notes get an AI-written summary, with the sentence rules as the fallback** (f637; crhy/voxa#65).
  `record()` takes an optional summary caller: when the brain answers with a usable paragraph the note gains a
  `Summary:` section written by the model, while the decisions and the action items still come from the sentence
  rules; no caller, a failing one, an empty or an over-long answer fall back to today's block byte for byte. The
  `meeting_note_from_recording` tool takes the same `ask_model` hook the other brain tools use, which the window
  wires with its own slice; with no model installed the tool behaves exactly as before.
- **mail_find recognises parcel words and carrier-name senders** (f634; crhy/voxa#56). "Your parcel is on
  its way" and "Courier update" are now tracking mail, and a sender or address like
  "FedEx <no-reply@fedex.com>" is recognised without a hint word in the subject; receipts also match
  "billed"/"paid"/"refund". Carrier names match exactly, so "ups" never matches "upside" or "upshot".
- **The pause head start survives a slow early check** (f631; crhy/voxa#69). The tiny early check ran on the
  segmenter thread with no deadline, so on a multi-pause turn a slow read delayed the release and the pause
  pass started after it; the check now reads on its own thread with a deadline tied to the early floor, so the
  hook starts on schedule and the release waits for nothing. Multi-pause endpoints measured 714-1269 ->
  680-700 ms and the first_audio median 1484 -> 1469 ms (docs/notes/latency-breakdown.md, f631).
- **Receipts, tickets and tracking numbers are found in the inbox by voice** (f628; crhy/voxa#56). The new
  READ_ONLY `mail_find` tool scans the newest inbox messages over IMAP for receipt, ticket and tracking hint
  words and speaks the amounts, confirmation codes and tracking numbers it finds - newest first, at most three
  rows, nothing sent, moved or marked read. `voxa/agent/mailfind.py` keeps the pure hint words and
  amount/code/number extraction apart from the thin IMAP walk; `tests/test_f628_mail_find.py` covers both with
  fake mailboxes.
- **Maggie's first audio is fast** (vx28; crhy/voxa#69). The voice server synthesised a whole reply as one
  batch, so the first streamed chunk waited for all of it; batches are now capped at a clause and the ONNX
  provider follows the device the server picked. Measured text-to-first-audio p50: GPU 215 -> 141 ms,
  CPU 765 -> 450 ms.
- **Ollama installs with one click and no password, inside the Flatpak too** (vx23, vx23b; crhy/voxa#132).
  The Install button downloads the official GitHub release, checks it against the SHA-256 that release
  publishes, and installs it into a user-owned folder (the app's data dir in the Flatpak, `~/.local`
  otherwise); no script is piped to a root shell any more. `voxa/server.py` uses the host's `ollama`
  first, then the installed one by absolute path.
- **The fact base answers as his own notes, read out first** (vx21). When `factsdb.context`
  has notes that answer a question, the little brain no longer just gets them as a system
  message (it mostly ignored them): Voxa herself speaks them before answering - "Your notes
  say: ..." - the best two matches, his words, source tags not spoken, never restated as her
  claim or as established fact. The model's answer continues behind the quote exactly as
  today, on the small and the big-brain path alike; a Preferences switch "Read my notes
  aloud when they match" (on by default) turns it off. `tests/test_vx21_factbase_quoted.py`.

- **Her first words land within the small brain's own budget, on every turn** (crhy/voxa#116 §3, vx11).
  `choose_brain` now defaults to the SMALL brain: chit-chat, commands, closed lookups and - once a
  web lookup brought results - the open informational clauses ("tell me about X", "why is Y", "how do
  I Z") are all answered by the little brain, often in a third of a second; the big brain is left to
  genuinely multi-step or hard phrasings (creation, planning, advice, "step by step", "in detail",
  jokes, two questions at once, long turns, big-brain follow-ups). When the router does pick the big
  brain there is no bridge line and no silence any more: the SMALL brain answers first and the big
  brain CONTINUES or corrects that answer, streamed through the same sentence batcher
  (`BIG_CONTINUATION`); a big brain that is down, or thinking past `big_brain_max_think_s`, adds
  nothing and the small answer simply stands. `tools/first_words_bench.py` measures it: 20 everyday
  questions through small/big/routed with the real Ollama client and a fake cloud big brain (0.8 s
  first token, 2.5 s think). Routed first words: 3.3 s on the big path before, 0.35-0.5 s median from
  the small brain now, with the big continuation arriving ~3.8 s into the same stream.
  Before/after tables: `tasks/notes-vx11-voxa-first-words-fast.md` (fleet repo).

- **The small brain's real misses are fixed on the path, not the model** (crhy/voxa#116, vb07).
  Weather questions that name a place plus a time ("the weather in Paris tomorrow") no longer
  geocode "Paris tomorrow" - the time words come off the place, and rain questions ("is it going
  to rain this afternoon") reach the forecast tool directly. Questions the answer would go stale
  on - a current office holder, a price, the weather - force a web lookup before answering
  (`brains.needs_lookup`), and when the small brain answers with an offer to search instead of
  an answer ("I can search for it if you tell me where to look"), Voxa searches and answers
  itself: no question back to the user. The bench gained a fourth mode, `voxa`, that puts every
  fixture question through the real turn path in-process (route -> tool, web lookup, choose_brain,
  QueryController with the real Ollama and big-brain clients) and scores it like the others.
- **The two brains were measured on the real models.** `tools/brains_bench.py` runs 40 spoken
  questions (`tests/fixtures/brains_bench.jsonl`: 20 easy, 20 hard, each graded by "must contain"
  keyword groups) through small-only (spaced:0.8b-rel via Ollama), big-only (Strata at
  `http://127.0.0.1:8080/v1`) and the production router with the 2.5 s hand-back. 2026-12-02 run:
  small 20/40 correct at 218 ms median first token, big 33/40 at 3.95 s, routed 30/40 at 990 ms —
  routing buys 10 questions of correctness over the little brain alone but its escalated turns sit
  1.0–18.6 s deep, so routed never sits within 1.5x of the small path's median; and the 2.5 s
  hand-back only trips when the server sends no SSE line for 2.5 s, not when the first *content*
  token is late. Numbers and decisions: `docs/notes/two-brains-bench.md`. (vb05, #116)
- **The big brain thinks out loud but never shows the scratchpad** (crhy/voxa#116, vb06). The
  big-brain request now asks for thinking by name (`chat_template_kwargs {"enable_thinking": true}`,
  setting `big_brain_thinking`); its `reasoning_content` deltas keep the request alive but never
  reach the answer text or the speech path. The hand-back is now a wall clock from request start
  to the first delta of any kind — thinking lands ~0.9 s in on Strata, so a working big brain is
  never handed back, while a dead one still dies at `big_brain_first_token_s` (2.5 s) — and the
  whole wait for the first *content* delta is capped by `big_brain_max_think_s` (45 s), after
  which the small brain answers. A completion that is all thinking and no content hands the turn
  back instead of speaking silence, and 8 s of thinking earns one "Still working on it." line.
  Re-measured with the bench: routed 31/40 at 1.76 s median first content, reasoning 20/20 hard
  turns at ~0.9 s, zero hand-backs, zero cap trips; `docs/notes/two-brains-bench.md`. (vb06, #116)
- **The brain model now travels over a swarm.** Spaced 0.8b fetches from the BitTorrent swarm published with the crhy release (its .torrent names the GitHub asset as web seed, so it works with zero peers), verifies the release sha256 and then seeds the file back to the swarm at a capped 2 MB/s while Voxa runs — never on a metered connection. `aria2c` does it; if the engine is missing or the swarm stays silent 20 s, the plain release download carries on, no question asked. Settings `p2p_seed` (on) and `p2p_upload_kbps` (2048) control it. (vd02b, #117)
- **Voxa's default brain is now Spaced 0.8b.** The llama.cpp backend's default model, the one the first-run welcome downloads, and the free-reply system prompt are now Spaced 0.8b, fetched from the crhy/spaced-0.8b GitHub release (size and digest pinned, resume + sha256 checked as before). If that download fails (network, 404 or a bad hash) the welcome quietly falls back to the Qwen small brain instead, asking no question; an existing user on the old small-brain default switches over once Spaced is downloaded, and any brain picked by hand is kept. The `spaced:0.8b` tag is documented for the Ollama backend but is not offered there. (vd01)
- **Import a bank statement you already have.** "Import the statement march 2026", "Read the statement called march statement" — Voxa reads the CSV, text or PDF file from your own folders, works out the category of every transaction (known merchants by rule, the rest by the usual spending words) and adds the rows to your spending log, tagged with the statement's name. Summary and balance lines are never counted twice, and importing the same statement again does not double-count it. (#45)
- **Compare months of spending.** "Compare this month with last month", "How much did I spend on groceries last month" — this month against the month before it, per category, with the change spoken out.
- **A spending report you can keep.** "Report on my spending", "What is the biggest charge this month" — totals by category, the largest charges, the merchants you pay most often, anything unusually large and the month-over-month table, written as a document in your Voxa Drafts folder and opened in LibreOffice, with a short spoken summary.
- **Merchant corrections stick.** Once a merchant's category is corrected in Voxa's own local corrections file, every later import files it the same way.
- Nothing about your spending leaves the machine: the statement is read from your own disk, the transactions go into your local spending log, and these commands use no network at all.

- **Read a ride quote by voice.** "Get me a Lyft to the airport", "Call a taxi to O'Hare", "Get an Uber from home to the station at 6am tomorrow" — Voxa opens the Lyft, Uber or taxi page with the pick-up and destination pre-filled and reads the price estimate and arrival time back. Nothing is ordered, scheduled or cancelled until issue #43 decides the spend rule.

- **Two brains: quick answers stay instant, deep ones get the strong model.** A rules router decides per heard question (crhy/voxa#116): commands, quick lookups and small talk answer on today's small brain as before; "explain", "compare", "in detail", long multi-question turns and follow-ups on such answers stream from an OpenAI-compatible big brain (Strata at `http://127.0.0.1:8080/v1` by default) sentence by sentence into the same speech path, so Voxa starts speaking at the first sentence. If the big brain has not said anything within 0.8 s one short bridge line is spoken while it keeps streaming; a big brain that is off, down or too slow hands the turn back to the small brain with no extra words. Which brain answered each turn lands in the opt-in local turn log (`Settings.turn_log`).
- **The big brain now reviews the little brain for real (#116 §6).** After each spoken small-brain answer, and only when the big brain is on and answering, Voxa quietly asks it one fixed question — is that answer right? — and the big brain answers with JSON `{"agree": …, "better": …}`. Real disagreements: at the next quiet moment (never over the user, never mid-reply) Voxa says the "Correction: …" line, and every disagreement is appended to `~/.local/state/voxa/review_cases.jsonl` (or `$XDG_STATE_HOME`) as training data for the little model. Bad or missing JSON counts as agreement; the review runs on its own thread and never delays the reply it reviews.
- **Claude and ChatGPT can be the big brain now (crhy/voxa#137).** Preferences → Big brain picks the provider: local (today's OpenAI-compatible server, default and byte-identical), **Claude** (Anthropic, model `claude-opus-5-5` at effort `medium`, low|medium|high|xhigh|max) or **ChatGPT** (`https://api.openai.com/v1`, model `gpt-5`). The api key is pasted into Preferences once and lives only in the system keyring — it is never shown, logged or written to disk — and Voxa checks it under the keyring's own names (`"anthropic api key"`, `"openai api key"`). Cloud brains get their own liveness budget (20 s to the first delta, `big_brain_cloud_first_token_s`) instead of the local 2.5 s, their `/models` probe waits 3 s instead of 0.3 s and re-checks after a minute, and because every escalated token costs money, the §6 review against a cloud big brain only runs when "Review answers with the paid big brain" is switched on. Nothing about picking Claude or ChatGPT is required: local stays the default.

- **Maggie, and a designed local voice for every character** (vx16, vx16b, vx17, vx19). Maggie is a
  designed voice - built from text, never cloned from a real speaker - that runs offline on Voxa's own
  voice server: the server is supervised (a killed one restarts and warms up), synthesis streams the
  first clause to the audio sink before the sentence ends (text-to-first-audio p50 ~0.8 s on CPU), and
  the render tap and echo reference keep following her local voice, so she still hears herself
  correctly. Every Voxa character ships its own screened local voice (Kokoro blends, Charlotte on
  Qwen3-TTS VoiceDesign), each far enough from every other, each falling back to its own character's
  Edge voice - and then eSpeak - when the server is not installed. `tools/voice_screen.py` screens any
  candidate WAV against its intended text (pitch band, WER, silence, clipping) before it ships.
- **Live dictation types while you talk** (rhY 2026-12-04). Dictation used to show nothing until each
  sentence ended, then typed it all at once. Now the growing utterance goes to Whisper as you speak
  (one pass at a time) and the words two passes agree on are typed immediately; at the pause the final
  pass replaces the typed text from the first differing character. Command words (stop dictating, undo,
  send, the wake word) are never typed early, and a command takes back what its utterance typed.
  `tests/test_livedictation.py`.
- **Websites said out loud open in the browser** (vx20, vx20b, crhy/voxa#139-era routing). Glued
  ("openspacedlinux.com"), spaced ("open, spaced, linux.com"), dot-spoken ("open wikipedia dot org")
  and fuzzy ("rhye music.com" -> rhymusic.com, resolved from history and DNS) site names go to the
  browser instead of the chat; "summarize this website" / "tell me about <site>" fetches the page once
  and speaks a short summary, saying once when the fetch fails.
- **"What is the price of Bitcoin" answers with no exchange account** (vx14). Public tickers - your
  configured exchange first if you have one, then Kraken, Coinbase and Bitstamp, each with a 3 s
  timeout - answer "Bitcoin is 98,450 US dollars right now, according to Kraken." Any named currency
  and the inverse ("one pound in bitcoin") work; when every source is down she says so plainly.
  Trading, balance and orders still need the trade-only key exactly as before.
- **Both brains picked in Preferences** (vx02). The Local AI group is the "Small brain" with its GGUF
  picker; the "Big brain" group sits behind a "Use a big brain" switch and shows Server address,
  Model and Effort per provider - all saved when Preferences closes.
- **Model sizes and the big brain's model list** (vx03). Model rows show their size ("NN GB" or "Size
  unknown") instead of stuck "Calculating size...", and the Local big brain's model entry gained a
  picker fed by the server's own model list ("Server not answering" when it is down).
- **The small brain loads when Voxa starts, not at the first question** (rhY 2026-12-04): the first
  live model list warms the selected model once. barge.log times her replies
  (reply-text / speak-start / speak-end), so the gap between text and voice is measured, not guessed.
- **OFFLINE takes effect at once** (vx13): saying it stops the microphone immediately; a slow stop runs
  off the GTK thread so the window never freezes in the meantime.
- **Voxa's fact base is readable in the Flatpak** (e7b31e82): the sandbox now allows reading
  ~/factbase, so the notes above can be quoted on an installed Voxa.

### New

- **Voxa downloads the smallest model for you at first run.** When Ollama is installed but has no model yet, the welcome now pulls the smallest model itself, so you reach "You're all set" without opening the model screen and clicking Download. (#76)

### Fixed

- **Paused: nothing but the user's addressed wake word wakes her, acts, or exits (vx22,
  crhy/voxa#136).** One decision in `voxa/pausepolicy.py` now gates every paused path: the
  wake-word resume, the request gate, and the exit phrases. Exit phrases must carry the SAME
  addressed wake word as a resume - a sentence that merely opens with a word spelling like the
  wake word ("vox abacus, cancel") stays paused. And with the echo reference honest at last
  (vx09/vx19), the policy rejects what the capture ATTRIBUTES to her own voice
  (`voxa/attribution.py`, source `echo`) whatever it spells and whatever the text share says: a
  misheard echo of her own reply - "Voxa, the timer is set for five minutes", "Voxa, cancel"
  coming back through the speakers - no longer ends the pause. `voxa/bargectl.py` still refuses
  every barge-in while paused, but keeps measuring the source decision on those frames so the
  pause gate has fresh evidence to read. `tests/test_vx22_pause_replay.py` replays the whole
  voxatest paused corpus plus the collected holes (near-misses, partial wake words, noise
  hallucinations, attributed echoes): 87 + 18 utterances, zero false triggers, wake recall 1.0.

- **Hearing: mid-reply she no longer hears and answers herself.** A reference tap that measures
  silence while she is speaking is the missing reference (roadmap task 1), not a near-end turn,
  so the reference is treated as active by definition and the microphone is never credited to the
  user on that reading — attribution abstains (degraded) and the words/joint gate decide.
  (`voxa/attribution.py`, `voxa/window.py`, #72)

- **Hearing her own voice in the Flatpak: the echo reference was silent** (vx09). The render tap
  attached and followed the timeline inside the sandbox, but `reference_level()` was fed only by the
  monitor path - so the barge-in gate always read ref_level 0.000 and heard her own reply as the user.
  The level is now fed from the render timeline in `_mix_or_passthrough`, proven before/after through
  the open microphone with `tools/echo_reference_probe.py` against the installed Flatpak.
- **No long silences inside a spoken reply** (vx10). The ~20 s dead air came from one huge
  markup-laden edge-tts blob: the reply is now cleaned (source tags and stray quotes stripped, blank
  lines collapsed) and split into abbreviation/URL/ellipsis-safe sentences, sent one speakable piece at
  a time - a 173-character ~11.5 s blob became three utterances of at most ~4.2 s. (edge-tts is held
  at 7.4.2 or newer, 80afb323.)
- **One voice per conversation** (vx12). The real sudden switches are fixed: an "answer in French"
  language leaked into every later reply, adjectural "in German cinemas" switched her voice, a failing
  edge-tts start skipped the retry and fell straight to a robot voice, and streamed pieces re-read the
  voice and rate so a mid-answer change switched her voice or pace. Every path that can leave the
  chosen voice logs a `voice-switch` line to barge.log.
- **Lockups on a busy machine** (vx24, crhy/voxa#134). The card gauge polled an idle GPU every 2 s;
  `GpuPollPolicy` now backs off to 10 s when idle (~30 -> ~6 nvidia-smi probes/min) and stays fast
  when busy, and a GTK main-loop watchdog (`voxa/watchdog.py`) logs any main-thread block over 200 ms
  with its stack - it caught a real 0.7 s block in a live run.
- **A small brain the GPU cannot hold** (vx04, vx06). Ollama asks for `keep_alive 30m`, and when no
  card can hold the brain (weights x 1.3 + 768 MiB free) it runs CPU-only (`num_gpu 0`,
  `-ngl 0`), with the Local AI dot reading "CPU (GPUs full)"; Whisper and the small brain now pick the
  card with the most free VRAM instead of the busiest one.
- **The barge-in buffer spent its audio** (vx07). A request never marked the frames it consumed, so
  the next span kept everything until the 120 s cap and the candidate check re-transcribed 120 s each
  time. `consume_request` now spends the frames each request queued; the next span starts at the first
  speech after the request, and her own reply and an undecided span are never spent.
- **Ollama's dot follows its own answer** (4930ebc2): a live model list means the server is online.
- **The task rail sat over the controls** (crhy/voxa#139, 10d25a73, vx05b). Tips, the task rail and
  the bottom-left controls are one vertical box now: GTK lays them out one under another, a capped
  rail scrolls inside its own space, and nothing spills at 850x620 or larger
  (`tests/test_task_panel_vx05.py`, `tests/test_task_panel_139.py`).
- **CI lint is green** (98f80ebe, vx18): the real bugs ruff found are fixed and the tools/ scripts the
  gate lints are clean.

## 0.1.10 — 2026-11-26

Voxa always answers: restarts its model backend when it is down and says so out loud instead of staying silent.

### Changed

- Voxa does what you ask without confirmation prompts: no blocked buttons, no "are you sure".

### Fixed

- A heard question restarts a stopped Ollama or llama.cpp backend, waits briefly and answers, instead of ending with empty speech (issue #72).
- A failed hands-free request is spoken out loud instead of leaving the user with only a toast no one could hear.
- Every model request now writes a final action record with ok/speech/ms, so the log shows the answer rather than only the pre-call line.
- The Local AI picker always shows the model actually in use, refreshes when the backend becomes reachable (started late or restarted), and names an unreachable backend ("Ollama not running") instead of showing nothing.
- A configured model missing from a reachable backend's list is shown with "(not installed)" instead of being silently dropped.
- Spoken replies drop emoji and Markdown, so text-to-speech never reads markup or emoji aloud.
- Voxa logs one line per reply naming the output audio device, its mute state and stream volume, so a silent Voxa can be diagnosed from the log.

## 0.1.9 — 2026-11-23

### New

- **Hearing chain: device, headphone and Bluetooth changes are explicit epochs.** The
  canceller, the reference history and the latency measurement all restart together when the
  output device changes, because the acoustic path (and its codec buffering) is a different
  one. Never per sentence. (`voxa/audio.py`, `voxa/echo.py`, `voxa/align.py`, #72)
- **Hearing chain: the exact-delay lock drives the canceller reference.** The render timeline's
  ExactAligner lock drives the canceller's reference while it is proven, and task-3's estimate
  keeps it pointed while it is not; degraded is visible, never silent. (`voxa/align.py`,
  `voxa/timeline.py`, #72)
- **Hearing chain: the joint double-talk gate.** The capture thread parks one cleaned frame per
  window for the barge-in joint gate; the hearing worker drains the ring, runs the cleaned-stream
  Silero and the gate, and hands the joint verdicts back to the window. No model runs on the
  capture thread. (`voxa/audio.py`, `voxa/bargectl.py`, `voxa/bench/*`, #72)
- **Hearing chain: the locked residual mask.** A spectral-gain residual stage rides on the
  canceller's output; it estimates its own lag until the exact lock proves one and hands it over,
  then predicts per band from that delay. (`voxa/refmask.py`, `voxa/audio.py`, #72)
- **Hearing chain: the endpoint arbitrator.** Smart Turn completeness is gated on the shipped
  joint suspect, not the probability alone; the last premature cut is withheld while gated speech
  is still arriving at the probe's own gate. (`voxa/endpoint.py`, `voxa/window.py`, #72)
- **Hearing: VoxaTest scores what Voxa heard against what was said, runs offline (no speakers,
  no microphone), and keeps its soak runs from tripping over each other.** (`voxa/voxt.py`, #72)
- **Hearing: with the microphone paused she no longer hears things that are not there.** No
  false triggers and no wake-word misses in the paused suite. (`voxa/hearing.py`, #136)
- **Hearing: test references are rendered from the exact TTS audio**, and the echo delay keeps
  tracking through drift between the microphone and speaker clocks. (`voxa/timeline.py`,
  `voxa/anc.py`, #72)
- **Hearing: per speaker and microphone profile.** The saved filter for the pair you talk through
  is her starting point, and what she learns during use is saved back under it.
  (`voxa/anccal.py`, `voxa/audio.py`, #72)
- **Hearing: clip renderer, pipeline runner, metrics report and baseline ratchet** for the hearing
  roadmap are in the tree; the GPU/percent widgets report the exact echo delay.
  (`voxa/bench/*`, `voxa/hardware.py`, #72)

## 0.1.8 — 2026-10-26

### New

- **Your name, home address and phone number by voice.** “My address is 12 oak street”,
  “what address do you have?”, “forget my address” — the same three for your name and your
  phone number. They are saved in the settings file with the other preferences and read back
  out loud. (`voxa/agent/profile.py`, `voxa/agent/tools/profile.py`, `voxa/config.py`,
  `voxa/agent/intents.py`) (#41) 🧪
- **Secrets live in the system keyring.** libsecret's `secret-tool` is used when it is there,
  otherwise the `keyring` command; a machine with neither is told so and nothing is kept. Keys
  are namespaced `voxa/<name>` and labelled “Voxa <name>”. A secret's value appears in no file
  Voxa writes — not the settings, not the action log — and only its name is ever read back.
  (`voxa/agent/secrets.py`) (#41) 🧪
- **An invoice from one sentence.** "Make me an invoice for two office chairs to Acme, net 40 dollars freight 6 taxes 2, terms 15 days" — Voxa works out the client, what is being delivered, the net, freight and taxes, numbers the invoice, writes it as a document in your Voxa Drafts folder and opens it in LibreOffice; "read me the invoice back" repeats the client, the total and when it is due. (#54) 🧪

### Fixed

- A source-only install without `aiohttp` no longer fails on import: only the browser tools
  need it, and they say so when it is missing.
- Follow-up questions keep the earlier question and answer as context for both typed and spoken conversations.
- Plain music requests search the Music folder before opening an online stream, and named desktop players still receive the requested local tracks.
- “Play the currently loaded playlist in Audacious” resumes that player instead of searching for a file named “currently loaded playlist”.
- “What song is playing?” reports the title and artist supplied by VLC, Audacious, the built-in player, or the current radio station.
- Ollama suggestions no longer offer an already installed model, and the no-GPU list contains only valid Ollama tags.
- Preferences exposes the bundled llama.cpp brain manager, including download, selection, and removal, without an Ollama installation or password prompt.
- Preferences keeps llama.cpp and Ollama model choices separate, and recognizes Intel integrated graphics as shared-memory acceleration.
- The desktop launcher uses the `voxa` icon name and the Flatpak installs the matching icon alias.
- Panels and menus draw Voxa as a two-tone symbolic icon that takes the desktop theme's colours; the app grid keeps the colour medallion.

## 0.1.7 — 2026-10-25

Plain-language notes for what people can now do.

### New

- **Voxa brings its own small brain.** You no longer have to install Ollama first: Voxa downloads a small AI brain (about 530 MB) and runs it on the CPU, so it works on a machine with no graphics card.
- **Install the High face from inside Voxa.** Pick High facial quality and Voxa downloads the face for you, instead of you having to set up a developer service by hand.
- **Play a song on the app you name.** "Play UFO on my Audacious player", "Play Boz Skaggs in Audacious" — the player you say is the one used.
- **Change the desktop theme by voice.** "Change to Windows 7 dark theme" switches the Spaced theme.
- **Summarize the conversation.** "Summarize our conversation" gives a short recap of what has been said.
- **Break a job into steps.** "Break down painting the hallway into steps", "Make a plan for painting" — Voxa lists the steps and keeps them.
- **Plan a trip and read it back.** "Plan a three day trip to Rome", then "Read my trip to Rome"; "Forget my trip to Rome" clears it.
- **Remember your travel documents.** "Remember my passport expires on June 5 2028", then "When does my passport expire", "What travel documents do I have".
- **Handle a changed itinerary.** "My flight to Denver was cancelled", "I missed my connection to Chicago" — Voxa reworks the plan.
- **Organize financial documents.** "Organize my financial documents" files invoices and receipts; "How many invoices do I have"; "Undo the filing" puts them back.
- **Keep a family schedule.** "Add soccer practice for Emma on Tuesday at 5 pm", "What does Emma have this week", "What's on for the family this week".
- **Plan an event.** "Plan a wedding for Saturday", "Plan a barbecue" — Voxa builds a plan you can edit.
- **Make a presentation.** "Make me a presentation about solar power", "Create a slide deck about the water cycle".
- **Read the figures out of a document.** "What are the dates and amounts in invoice-sample.txt" — Voxa reads the numbers and dates from a file.
- **Read a text file aloud.** "Read the file called meeting notes" finds it in your usual folders and speaks it.
- **Recite whole poems.** "Recite a poem by Edgar Allan Poe" reads the full poem from an online library, and "Voxa, stop" ends it like any other reply.
- **Fix a misheard name and try again.** "Rhy is spelled R-H-Y" corrects the name in the request you just made and runs it again; the spelling is remembered for later.

- **Computers without a graphics card get the right brain.** Only the small 0.5B and 0.8B brains are offered there, never models
  too big to answer quickly; "Voxa's brains" lets you download, switch or remove them.

### Fixed

- **The Medium face moves again.** The face packs now carry each portrait's checksum, so they load and the lips move for everyone.
- **Models load on a new install.** After Voxa installs Ollama it now starts the server itself, so the first model download and the model list work instead of waiting for a server that never came.
- **The character's voice is kept in the backup voice.** When the online voice service is unavailable, the spoken voice still matches the character's accent and gender instead of a generic one.
- **Installing the High face checks disk space first** and stops the download cleanly if you cancel.
- **Changing the theme no longer times out.** It starts without waiting, since it can take longer than the command limit allows.
- **Interrupted brain downloads recover cleanly.** A fully downloaded file is verified and installed on retry; damaged complete files restart, cancelled downloads do not connect, and stalled connections time out.

- **Spoken sums go to the calculator.** "Divide 100 by 4", "Add 15 and 20", "Subtract 10 from 50" are worked out exactly instead
  of by the AI brain.
- **She repeats back what she remembers.** "Remember that my cat is named Mittens" -> "I'll remember that your cat is named Mittens."
- **No web browser? She says so.** On a computer without a browser she tells you instead of opening pages in a text editor.
- **Commands are not cut off.** "Play UFO… on my Audacious player" waits for the end of the sentence.
- **Many requests understood in more ways,** and dozens of fixes found by testing every capability on a fresh Spaced Linux install.

### Under the hood

- **The small brain is checked before use.** Voxa verifies the downloaded brain against a known size and checksum, so a partial or wrong download is caught and can be resumed.
- **The window tests now draw with the software renderer**, so they use far less memory and no longer risk locking up the machine.
- Simplified duplicate branches and shared word lists. Release publication now waits for the GTK tests and the update repository deployment.

## 0.1.6 — 2026-10-14

Everything below is on `main` after the 0.1.5 release. Items marked 🧪 pass their automated tests and still need
checking by ear and eye on a real desktop; `docs/CAPABILITIES.md` is the checklist with a phrase to try for each.

### Changes from the second hands-on test round (13–14 October)

Found in a real desktop session; each traced in Voxa's own logs before it was changed.

- **Dictation starts typing within seconds.** After “start dictation”, the first thing said was collected with the
  20-second command limit (the listener had already begun that utterance before dictation mode switched on), so
  nothing was typed until 20 seconds of speech had piled up. The utterance in progress now switches to dictation's
  6-second limit at once. Traced in the 13 October Writer and Pluma tests (first text after 19 s and 10 s).
- **High facial quality uses less GPU.** The face server's warp and decode passes run in fp16 with the portrait's
  features kept on the GPU and are compiled once (cached on disk): about 22 ms a frame instead of 32 ms. Measured
  while talking at 12 fps: whole-GPU use fell from about 50% to 36–41% (the idle desktop is about 9%).
- **She no longer interrupts herself when her own sentence is misheard with “stop” or “Voxa” in it.** Traced on
  14 October: “3. Do not steal” heard as “3. Do not stop”, and “Voxa.” added three times to her own line by the
  transcription hint. Replaying all 485 recorded barge-in checks, only those two decisions change.
- **High's face no longer falls behind the voice on long replies.** The face server drew every frame on a fixed
  schedule from its first frame, so a late start or a slow moment (the GPU shared with the language model) kept the
  face late for the rest of the reply, and each sentence inherited the last one's delay. Frames whose moment has
  already played are now skipped so the face catches up, and the next sentence's audio is prepared while the
  current one is drawn. Simulated five-sentence reply with the GPU shared: median lag 2.0 s growing to 4.5 s before,
  0.03 s for every sentence after.
- **High animates at 15 frames per second instead of 12**, at less GPU than 12 used to take.
- **The High face server is in the repository** (`face-server/`), with Voxa's patch to Ditto and an installer that
  links it into `~/voxa-neural`. It was previously only on one machine.

### Changes from the first hands-on test round (8 October)

Found by using a local build on a real desktop, each traced to a cause before it was changed.

- **WebRTC echo cancellation is now the default echo setting** (it was opt-in). With music playing, Voxa's own
  canceller left so much sound that the end of a sentence was never detected. The mode's pipeline was rebuilt with
  the correct GStreamer calls and checked inside the Flatpak; a missing loopback falls back to the plain microphone.
- **A real voice detector finds pauses** instead of loudness alone, with the loudness rule as the fallback. On a
  recording of speech over music the loudness rule marked 36% of the non-speech time as voice; the detector, 0%.
- **Interrupting her works again, and she no longer interrupts herself.** The check now waits for a word or two
  before judging (it used to look after a third of a second, when there was nothing to read); the loudness gate
  tolerates the dips between syllables; a lone “stop” is no longer thrown away as echo; and her own voice misheard
  into different words (“BLC doesn't seem” heard as “Bmc, done, themes”) is recognised by its letters.
- **Wake word in one breath.** “Voxa open Pluma” said without a pause is matched when Whisper gets the first
  consonant wrong (“Box open Pluma”). On 59 recorded lines: 55 woke her before, 57 now, no false wake on 43 others.
- **“Close Brave” closes only the browser window Voxa opened.** It used to close every matching window and then
  kill the whole app, taking the user's own windows with it. No program is force-killed after being asked to
  close any more, so unsaved work is not thrown away.
- **Save by voice.** “Save file” on a new document asks “What should I save the file as?”, types the answer into
  the save window and saves; an existing name asks before replacing; “never mind” cancels. New documents go to
  Documents. She no longer says “Saved the file” after merely opening the save window.
- **“Clean up the text” works on long documents.** Text is edited in pieces of up to 500 characters; a piece whose
  edit looks wrong is left as it was. (Sent whole, a 7,000-character document made the small model return 110,000.)
- **Honest “Listening”.** The caption also covers the follow-up window, which has one length (the setting, default
  now 10 s) instead of two timers. After the wake word alone she waits 12 s.
- **Smaller fixes:** the dictation reminder is spoken only the first two times and dictation ends with “Stopping
  dictation”; a character change answers “Jack here!”; turning the cube is silent; “maximize yourself”,
  “minimize all apps”, “show desktop” and “restore everything”; folders open in the file manager; a web address
  said as words (“open air ships dot com”) opens; walking, biking and transit directions; “open the website” after a
  search; “open CNN” opens the site when no app matches, and a weak match no longer opens the wrong app; answers
  after a web search are taken from the results; VLC keeps a window smaller than Voxa's; the main window no longer
  changes size on ACTIVE; the keyboard goes to a new document so dictation types into it; a slow cube spin.
- **Start-up noise removed:** the GTK theme warning about `overflow`, and the “Unclosed client session” messages
  when the app closed during a voice download.
- **Per-stage timings** (hearing, routing, acting, first audio) are written to the action log, to find lag.
- 🧪 Not yet confirmed on a desktop: the voice detector in daily use, the slow cube spin (needs Compiz), new-document
  focus in LibreOffice, and save-by-voice in LibreOffice.

### Hearing and turn-taking

- **WebRTC echo cancellation as a new echo mode "webrtc"** (now the default; see above): one capture pipeline
  where the loopback monitor of the default output feeds a `webrtcechoprobe` and the microphone branch runs
  `webrtcdsp` inside the app; falls back to the plain capture pipeline if the monitor or pipeline fails, and to
  "off" when the elements are missing. (`voxa/audio.py`, `voxa/config.py`, `voxa/window.py`) (#88) 🧪

- **Voxa picks a Whisper model that fits this computer** at the first-run welcome and in Preferences: Turbo only when
  a graphics card is usable, otherwise Base (Tiny on small machines); a heavy manual choice still loads but warns.
  (`voxa/speechfit.py`) (#94)
- **Voxa watches how fast dictation really runs** and, when a Whisper model can't keep up on a machine with no
  usable graphics card, offers a lighter model with a "Switch" toast; the median real-time factor is remembered
  per model and saved at most once a minute. (`voxa/speechfit.py`, `voxa/conversation.py`, `voxa/window.py`) (#94) 🧪
- **Voxa no longer interrupts herself.** A barge-in now needs two things: the microphone must be clearly louder
  than Voxa's own voice for six frames in a row (the level is learned while she speaks), and the words that were
  heard must not be her own sentence. The first 400 ms of every spoken piece ignore barge-in altogether, because
  the speaker onset is the loudest moment. (`voxa/bargein.py`)
- **A single "stop", "wait" or "Voxa" always counts as you interrupting**, unless she is saying that very word
  herself.
- **Voxa throws away echoes of her own voice** (`voxa/ownspeech.py`): she knows the sentence she is saying, so a
  mic transcript that is (part of) that sentence is dropped before it reaches the wake check, a prompt or a barge-in
  candidate; a real sentence spoken over her voice keeps its own words. (#88) 🧪
- **"Say …" is no longer typed into the focused window.** "Say hello to Bob" is spoken; only "type …", "write …",
  "dictate …" and "enter …" type.
- **Voxa's own echo canceller** (`voxa/anc.py`): estimates the delay between what the computer plays and what the
  microphone hears, then subtracts the played sound with an adaptive (NLMS) filter. It stays stable through silent
  pauses and never outputs louder than the microphone. A calibration routine (`voxa/anccal.py`) measures how many
  decibels of the computer's own sound are removed. (#72) 🧪
- Echo cancellation follows the microphone chosen in Voxa rather than the system default.
- A request may now be up to 20 seconds long.

### Conversation

- **The caption says what she is doing** while a command runs — "Looking for budget…", "Copying report to
  Documents…", "Searching for Hawaii…" — in the main window and under the floating head. (#39) 🧪
- **"Again" / "do that again"** repeats the last command ("volume up" … "again" … "again"). It never repeats a
  delete, a send, a lock or typed text. (#69) 🧪
- While you are dictating into a document, nothing you say can start another command by accident.
- **"What can you do?"** is answered from a fixed, true list instead of the AI model improvising, with phrases to
  try; "what can you do with files?", "help with music" and so on go into one area. 🧪
- **Read-back**: "read the selection to me", "what's on my clipboard?", "summarize this" (three sentences, from the
  text you selected), "what's open?", "what window is this?". (#68) 🧪

### New commands (quick wins)

- Internet radio by name or genre: "play Groove Salad", "play some ska radio", "what stations do you have?". (#91) 🧪
- "Spin cube" keeps the desktop cube turning until you stop it, then returns to the starting desktop. (#90) 🧪
- "Take a picture" with the webcam; "show me the picture". (#92) 🧪
- "How do I say … in Japanese?" — translated and spoken in that language's voice. (#66) 🧪
- "Good morning" / "brief me": date, weather and today's reminders. (#57) 🧪
- The hints, tips, welcome and help text name your own wake word after you change it. (#93) 🧪
- A status indicator beside the backend selector: Online, Starting… or Offline. (#27) 🧪

### Sound devices

- **Voxa no longer adds a sound device or changes your audio output.** Through 0.1.5, the "system" echo
  mode loaded PulseAudio's echo-cancel module, which showed up in Sound Preferences as "Voxa-echo-cancelled-output"
  (mono, 32 kHz), became the default output and could be left behind after Voxa exited. That mode is removed; Voxa
  only listens to the output's monitor. On start, a device left behind by an older build is removed and the real
  output is restored. The automated tests are now also barred from the real sound server: test runs during
  development were the reason the output "kept switching". 🧪

### On the screen

- **The talking head follows you out of the window.** When Voxa is not the focused window, a round cut-out of the
  character (Medium lip movement) floats in the top-right corner of the monitor, above the program you are using,
  with a one-line status underneath. It never takes the keyboard focus; clicking it brings Voxa back. X11 only.
  (#86) 🧪 — checked in the real app on a private test display; not yet seen on the Compiz desktop.
- **Tips in the top-left corner** that change with what you are doing: dictating, paused, music playing and so on.
  (#85) 🧪
- The caption reads **Dictating** while dictation is on, instead of Listening. (#84) 🧪

### Apps, windows and the desktop

- "Minimize Pluma", "maximize Pluma", "restore Pluma", "show the desktop". (#74) 🧪
- "Lock the screen" — Voxa pauses herself first, so she does not react to the room while locked. (#82) 🧪
- "Volume up", "volume down", "mute", "unmute", "set the volume to 40 percent". (#80) 🧪
- Compiz by voice: "rotate cube left/right", "zoom in", "zoom in more", "zoom out", "reset zoom", "zoom left/right".
  Voxa reads your own Compiz key bindings (from the host when sandboxed) and presses those. (#81) 🧪

### Writing and files

- "Dictation" on its own starts dictation, as do "start dictation", "take dictation" and "dictate this". (#87) 🧪
- "Save file", "load file", "close file", "new document": sends the application's own shortcuts and asks for a file
  name. (#78) 🧪
- "Clean up the text": selects the text in the foreground window, has the model fix spelling, punctuation, grammar
  and clarity, pastes it back and says "Text edited for clarity." An edit that looks wrong (far longer or shorter,
  or chatty) is discarded and your text is left untouched. It works on **the selection** when something is
  selected ("clean this up", "fix this paragraph") and on the whole text otherwise, and it uses Voxa's own clipboard
  instead of the `xclip` tool, which is not installed by default; your clipboard contents are put back afterwards.
  (#77) 🧪
- **File management by voice**: "copy report from Downloads to Documents", "move holiday video from Downloads to
  Videos", "delete old notes from Documents" (goes to the trash, no confirmation — it can be taken back out),
  "empty trash", "find the file called budget", "find files bigger than 2 gigabytes", "open the Downloads folder",
  "what's in my Documents?", "rename report in Documents to final report", "create a folder called Taxes in
  Documents". File names are matched by how they sound, so "report final" finds `Report_Final.pdf`. Works on
  machines without an XDG user-dirs file, and the search skips hidden folders so it finishes in seconds. (#79) 🧪
- **"Undo that" / "put it back"** reverses the last file command: a move goes back, a copy is removed, a rename is
  reversed, a deleted file comes back out of the trash, a new (empty) folder is removed. With no file command
  behind it, "undo that" is the focused program's own undo. (#79) 🧪
- **Post a GitHub issue by voice**: "post an issue to GitHub for Spaced Linux" — Voxa asks for the title, then the
  description (say "stop dictation" to finish; "scratch that" removes the last sentence; "cancel" drops it), then
  opens GitHub's new-issue page already filled in for you to check and submit. The project is looked up among your
  own GitHub repositories by name or description; a stranger's project is never opened on a loose match. She says
  which project it will go to before asking for the title. Your account is read from the `gh` tool, or tell her:
  "my GitHub name is …". (#83) 🧪
- **A dictated email**: "send an email to my mom" — Voxa asks for the address the first time and remembers it,
  asks for the subject, then you dictate the message ("scratch that" removes a sentence, "stop dictation" finishes,
  "cancel" drops it). The draft opens in your mail program for you to press Send; she no longer writes the message
  herself or claims to have sent it. "Email Bob about the meeting" (with a topic) still gets an AI-written draft.
  "Mom's email is mom at example dot com", "what is Bob's email?" and "forget Bob's email" manage the addresses
  she knows. (#31) 🧪
- "Close file" now closes the document (Ctrl+W). It used to send Ctrl+Q, which quits the whole application.

### Music and video

- **"Play the latest video from my channel"** now works: say "my YouTube channel is …" once (spelling it out letter
  by letter is fine) and Voxa remembers it. Before, "my YouTube channel" was searched as if it were a channel's
  name. A channel that cannot be found is said out loud instead of failing silently. (#32) 🧪

### First start

- **A welcome on the very first start**: Voxa greets you by her character's name, out loud and in a small dialog,
  and offers the one thing that is missing — installing Ollama, or downloading the smallest model
  (`qwen2.5:0.5b`) — then tells you how to talk to her. After the install she goes straight on to the model
  download, and says "You're all set" when the first model is in. A tutorial link appears once the video exists.
  Still to come: the microphone and noise-cancellation check. (#76) 🧪

### Documentation

- `docs/CAPABILITIES.md`: a living list of everything Voxa can do, with a phrase to try and a tested / untested /
  not-working mark for each.
- This changelog.
- The website link in the app's store and About information points to voxaai.me. (#33)

### Under the hood

- The command bench (`python3 -m voxatest commands`) grew from 296 to 379 phrasings and must stay at 100%.
- Test suite: about 2,060 test cases at the time of writing; 370 new test functions since 0.1.5 (1,150 to 1,520).
