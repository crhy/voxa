"""Everyday ways to ask for something (#234): "it's way too loud in here", "we're out of milk", "what's new in the world".

Each line of ``_ASKS`` turns one way of saying it into a plain command that Voxa's own rules know ("turn it down"), or
into a tool and its arguments. The rules read it only when nothing else matched. The whole sentence has to fit, or
exactly one part of it beside a remark ("I'm hungry, where's the closest pizza place"), so ordinary talk stays talk.

Nothing here deletes, sends or buys anything: a guess may only do what is easily undone.
"""

from __future__ import annotations

import re
from itertools import count

_LEAD = re.compile(
    r"^(?:(?:hey|hi|okay|ok|so|well|oh|um|uh|hmm|please|voxa|sorry|and|but|now|actually|maybe|listen)\b[\s,]*"
    r"|(?:can|could|would|will) you (?:(?:please|just|maybe|quickly) )?|you (?:can|could) |do me a favou?r and )+",
    re.IGNORECASE,
)
_TAIL = re.compile(
    r"[\s,]+(?:please|for me|thanks|thank you|right now|now|real quick|quickly|if you can|will you|would you|could you|can you|okay|ok|then|voxa)$",
    re.IGNORECASE,
)
_PARTS = re.compile(r"\s*[,;.!?]\s+|\s+(?:and|because|but)\s+|\s+so\s+(?=(?:i|we|it|you|can|could|please|let)\b)", re.IGNORECASE)
# What may stand beside the request: a remark about the speaker or the situation, never another question or order.
_REMARK = re.compile(
    r"^(?:i|i'm|i've|i'd|it|it's|my|the|this|that|that's|there's|we|we're|we've|he|she|they|you're|hey|hi|sorry|oh|wow|ugh|damn|god)\b", re.IGNORECASE
)

_TOO = r"(?:way |much |far |a bit |a little |just |really )*too"
_SOUND = r"(?:it|that|this|the (?:music|sound|volume|song|video|tv|radio))"
_SOME = r"(?:(?:i'?d|i would) (?:love|like)(?: to (?:hear|listen to))?|i (?:want|need|feel like|could use|wanna)(?: to (?:hear|listen to))?|let me hear|let's (?:hear|have|listen to)|how about|give me)"
_DAY = r"(?P<day>today|tomorrow|tonight|(?:on )?(?:this |next )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
_PART = r"(?: (?:in the )?(?:morning|afternoon|evening|night))?"
_SPAN = r"(?:an? |half an? |\w+(?:[ -]\w+)? )(?:hours?|minutes?|mins?|seconds?)"
_FOOD = r"(?:pasta|spaghetti|noodles|rice|eggs?|potatoes|pizza|cake|cookies|bread|chicken|oven|tea|soup|vegetables|roast|fish|steak)"
_WEAR = r"(?:an? )?(?:umbrella|coat|jacket|raincoat|scarf|sweater|jumper|hat|gloves|sunglasses|sun ?cream|sunscreen)"

Target = str | tuple[str, dict[str, str]]


def _switch(names: str) -> tuple[str, str, str, str]:
    """The ways to turn something on, to turn it off, to say either, and to ask whether it is on."""
    it = rf"(?:the |my |your |all )*(?:{names})"
    return (
        rf"(?:enable|activate|start) {it}", rf"(?:disable|deactivate) {it}",
        rf"(?:turn|switch|put) (?:back )?(?P<s>on|off) {it}|(?:turn|switch|put) {it} (?:back )?(?P<s>on|off)(?: again)?",
        rf"(?:is|are) {it} (?:turned |switched )?(?:on|off|enabled|disabled|working|down|connected)",
    )


_MUCH = r"(?P<m>(?:just )?a (?:bit|little|tad|little bit)|much|a lot|way|far)"
_SCREEN = r"(?:(?:the|my|this) )?(?:(?:computer|laptop|pc)(?:'s)? )?(?:screen|display|monitor)"
_BRIGHTNESS = rf"(?:(?:the|my) )?(?:(?:screen|display|monitor|laptop|computer)(?:'s)? )?brightness(?: of {_SCREEN})?"


def _light(brighter: str, up: str, more: str, too: str) -> str:
    """"Dim the screen", "make it a bit brighter" with the word screen in it, "turn the brightness up", "the screen is too dark" (#249)."""
    return (
        rf"(?:{more}) (?:{_SCREEN}|{_BRIGHTNESS})(?: {_MUCH})?|(?:make|turn) {_SCREEN} (?:{_MUCH} )?(?:{brighter})(?: {_MUCH})?"
        rf"|(?:turn|bring|put) (?:{up} {_BRIGHTNESS}|{_BRIGHTNESS} {up})(?: {_MUCH})?|brightness {up}(?: {_MUCH})?|{_SCREEN} is (?:{_MUCH} |so |really |very )*(?:too |so )(?:{too})(?: for me)?"
    )


def _pace(how: str, also: str, too: str) -> str:
    """"Speak a bit slower", "slow down a little", "you're talking way too fast"."""
    much = _MUCH
    return (
        rf"(?:(?:speak|talk|go|read)(?: to me)? )?(?:{much} )?(?:{how})(?: {much})?(?: from now on)?|(?:{also})(?: {much})?"
        rf"|(?:you|(?:you're|you are|you were|that's|that was|it's)(?: talking| speaking| going| reading)?)(?: talk| speak| go| read)? (?:{much} )?too (?:{too})(?: for me)?|not so (?:{too})"
    )


# Parts of the computer (tools/switches.py). Without these lines "turn on Bluetooth" looks for a lamp of that name (#241).
_PARTS_OF_THE_COMPUTER = {
    "wifi": r"wi-?fi|wi fi|wireless(?: network)?", "bluetooth": r"blue ?tooth", "internet": r"internet(?: connection)?|network(?: connection)?",
    "airplane mode": r"(?:air|aero)plane mode|flight mode", "do not disturb": r"do not disturb(?: mode)?|don't disturb(?: mode)?|quiet mode|dnd",
    "notifications": r"(?:desktop )?notifications", "screen": r"(?:computer )?(?:screen|monitor|display)",
    "power saving": r"(?:power|battery|energy)[ -]sav(?:ing|er)(?: mode)?|low power mode",
    "microphone": r"(?:computer )?(?:microphone|mic|mike)", "camera": r"(?:computer |laptop )?(?:camera|webcam)",
}
_SWITCHED: tuple[tuple[str, Target], ...] = tuple(
    (pattern, ("computer_switch", {"name": name, "state": state}))
    for name, spoken in _PARTS_OF_THE_COMPUTER.items() for pattern, state in zip(_switch(spoken), ("on", "off", "{s}", "ask"), strict=True)
)
_ASKS: tuple[tuple[str, Target], ...] = (
    *_SWITCHED,
    (r"(?:connect|reconnect) (?:me )?to (?:the )?(?P<q>internet|wi-?fi)", "turn on the {q}"),
    (r"disconnect (?:me )?from (?:the )?(?P<q>internet|wi-?fi)", "turn off the {q}"),
    (r"(?:turn|switch) (?:off (?:the |my )?(?:sound|volume|audio)|(?:the |my )?(?:sound|volume|audio) off)", "mute the computer"),
    (r"(?:turn|switch) (?:(?:back )?on (?:the |my )?(?:sound|volume|audio)|(?:the |my )?(?:sound|volume|audio) (?:back )?on)", "unmute the computer"),
    (r"(?:turn|switch) (?:off (?:the |this |that |my )?(?:music|radio|song)|(?:the |this |that |my )?(?:music|radio|song) off)", "stop the music"),
    (r"(?:turn|switch) (?:on (?:the |some |my )?music|(?:the |my )?music (?:back )?on)", "play some music"),
    (r"(?:turn|switch) (?:on (?:the )?focus mode|(?:the )?focus mode on)|(?:enable|activate|start) focus mode", ("focus_start", {"duration": "", "what": ""})),
    (r"(?:turn|switch) (?:off (?:the )?focus mode|(?:the )?focus mode off)|(?:disable|deactivate|end|stop) focus mode", "stop the focus session"),
    # -- microphone, camera and television (#249)
    (r"mute (?:the |my )?(?:microphone|mic|mike)", ("computer_switch", {"name": "microphone", "state": "off"})),
    (r"unmute (?:the |my )?(?:microphone|mic|mike)", ("computer_switch", {"name": "microphone", "state": "on"})),
    (r"(?:is )?(?:the |my )?(?:microphone|mic|mike) (?:is )?(?:muted|unmuted|working)", ("computer_switch", {"name": "microphone", "state": "ask"})),
    (r"(?:is )?(?:the |my )?(?:camera|webcam) (?:is )?(?:running|active|recording|in use|being used)|(?:is |what(?:'s| is) |who(?:'s| is) |which program is )?(?:(?:something|anything|someone|somebody|anyone|anybody|any program|a program) )?(?:using|watching me (?:through|with|on)) (?:the |my )?(?:camera|webcam)",
     ("computer_switch", {"name": "camera", "state": "ask"})),
    (r"(?:(?:turn|switch|shut) (?:off (?:the |my )?(?:tv|television|telly)|(?:the |my )?(?:tv|television|telly) off)|(?:stop|close|quit|end) (?:the )?(?:tv|television|telly|live tv)|(?:stop|quit) (?:watching|playing) (?:the )?(?:tv|television))", ("stop_tv", {})),
    # -- the light of the screen (#249)
    (_light(r"dimmer|darker|less bright", "down", r"dim|lower|reduce|decrease|darken", r"bright") + r"|my eyes hurt", ("screen_brightness", {"action": "down", "how_much": "{m}"})),
    (_light(r"brighter|lighter|less dark|less dim", "up", r"brighten|brighten up|raise|increase|boost", r"dark|dim") + rf"|i (?:can't|cannot|can hardly|can barely) see (?:anything|much|a thing) on {_SCREEN}",
     ("screen_brightness", {"action": "up", "how_much": "{m}"})),
    (rf"(?:(?:set|turn|put|change|bring|dim|brighten|make|lower|raise|reduce|increase) )?(?:{_SCREEN}|{_BRIGHTNESS}) (?:up |down )?(?:(?:to|at) )?(?P<p>\d{{1,3}})(?: ?percent| ?%)(?: brightness)?"
     rf"|(?:set|turn|put|change|bring|lower|raise) {_BRIGHTNESS} (?:up |down )?(?:to|at) (?P<p>\d{{1,3}})", ("screen_brightness", {"action": "set", "percent": "{p}"})),
    *((rf"(?:{words}) {_BRIGHTNESS}|(?:(?:set|turn|put|change|bring|dim|brighten) )?(?:{_SCREEN}|{_BRIGHTNESS}) (?:up |down )?(?:to|at) (?:the )?(?:{words})(?: brightness)?|(?:turn|put|bring|set) (?:{_SCREEN}|{_BRIGHTNESS}) {all_the_way}",
       ("screen_brightness", {"action": "set", "percent": percent}))
      for words, all_the_way, percent in ((r"full|max|maximum|highest", "all the way up", "100"), (r"half|halfway", "halfway(?: up| down)?", "50"), (r"min|minimum|lowest", "all the way down", "0"))),
    (rf"how bright is {_SCREEN}|(?:what(?:'s| is)|tell me) {_BRIGHTNESS}(?: level| set to| at)?", ("screen_brightness", {"action": "ask"})),
    # -- how she speaks (#245)
    (_pace(r"slower|more slowly|slowly|less quickly", r"slow down", r"fast|quick|quickly"), ("speaking_speed", {"change": "slower", "how_much": "{m}"})),
    (_pace(r"faster|more quickly|quicker", r"speed up", r"slow|slowly"), ("speaking_speed", {"change": "faster", "how_much": "{m}"})),
    (r"(?:speak|talk|go back to|back to|use)(?: at| with| in)?(?: your| the)? (?:normal|usual|regular)(?: speaking)?(?: speed| pace)(?: again)?|(?:speak|talk) normally(?: again)?|(?:normal|usual) speed(?: again)?(?: please)?",
     ("speaking_speed", {"change": "normal", "how_much": ""})),
    (r"(?:speak|talk) (?:up|(?:a (?:bit|little) |much )?(?:louder|more loudly))(?: a (?:bit|little))?|raise your voice(?: a (?:bit|little))?|(?:you're|you are) (?:talking |speaking )?(?:way |much |a bit |a little )?too (?:quiet|soft|quietly|softly)", "turn it up"),
    (r"(?:speak|talk) (?:a (?:bit|little) |much )?(?:quieter|softer|more quietly|more softly|quietly|softly)(?: a (?:bit|little))?|(?:lower your voice|keep your voice down)(?: a (?:bit|little))?|(?:you're|you are) (?:talking |speaking )?(?:way |much |a bit |a little )?too (?:loud|loudly)|not so loud", "turn it down"),
    # -- sound and music
    (rf"{_SOUND}(?:'s| is) {_TOO} loud(?: in here)?|(?:turn|put|bring) {_SOUND} down(?: a (?:bit|little))?|not so loud", "turn it down"),
    (rf"{_SOUND}(?:'s| is) {_TOO} (?:quiet|low|soft)|i (?:can't|cannot|can barely|can hardly|can't really) hear (?:you|{_SOUND})(?: (?:very )?well)?"
     rf"|(?:turn|put|bring) {_SOUND} up(?: a (?:bit|little))?|speak up", "turn it up"),
    (rf"make {_SOUND} (?:a (?:bit|little) )?louder(?: a (?:bit|little))?", "turn it up"),
    (rf"make {_SOUND} (?:a (?:bit|little) )?(?:quieter|softer)", "turn it down"),
    (r"(?:make|keep) (?:my|the|this) (?:computer|laptop|pc) (?:quiet|silent)|silence (?:my|the|this) (?:computer|laptop|pc)", "mute the computer"),
    (rf"{_SOME} (?:some |a (?:bit|little) of )?music|(?:put|play) (?:me )?(?:some )?music(?: on)?|i need music", "play some music"),
    (rf"{_SOME} (?:some |a (?:bit|little) of |a (?:bit|little) )(?!time\b|help\b|advice\b|sleep\b|space\b|rest\b|food\b|water\b|coffee\b|peace\b|company\b|good news\b)"
     r"(?P<q>jazz|rock|blues|classical|pop|soul|funk|reggae|techno|house|folk|country|metal|hip ?hop|piano|guitar|opera|disco|ambient|lo-?fi)(?: music)?", "play some {q}"),
    (r"skip (?:this|the|that) (?:song|track|one)|(?:play )?(?:the )?next (?:song|track)", "next song"),
    (r"some (?P<q>jazz|rock|blues|classical|pop|soul|funk|reggae|techno|folk|country|metal|hip ?hop|piano|opera|disco)(?: music)? would be (?:nice|good|great|lovely)", "play some {q}"),
    (r"(?:let me hear|play me) (?:some |something (?:by|from) )(?P<q>.+)", "play {q}"),
    (rf"{_SOME} (?:to )?the radio|(?:put|turn) (?:on )?the radio(?: on)?", "play the radio"),
    (r"(?:what|which) (?:song|track|tune) is (?:this|that)|what(?:'s| is) (?:this|that) (?:song|track|tune)(?: called)?|who(?:'s| is) (?:singing|playing)(?: this)?"
     r"|who sings (?:this|that)(?: song)?|name (?:this|that) (?:song|tune)", "what song is playing"),
    (r"(?:i (?:want|would like|need|wanna)|i'd (?:like|love)) to (?:watch|see) (?:a |some )?videos? (?:about|on|of) (?P<q>.+)|(?:show|find) me (?:a |some )?videos? (?:about|on|of) (?P<q>.+)",
     "search youtube for {q}"),
    (r"there(?:'s| is) (?:way |far )?too much background noise|it(?:'s| is) (?:way |far )?too noisy(?: in here| around here)", "turn noise cancellation on"),
    # -- what she said
    (r"(?:repeat yourself|i (?:didn't|did not) (?:catch|get|hear) (?:that|you|what you said)|say (?:that|it) (?:one more time|once more|again)|what (?:did you just say|was that)"
     r"|come again|one more time|pardon(?: me)?)", "repeat that"),
    # -- alarms, reminders and timers
    # Alarms and reminders have their own reader, which knows what is a time (reminders.parse_request).
    (r"(?:give me a (?:shout|nudge|heads up|reminder)|let me know|tell me) (?P<q>(?:in|at|on|by|today|tomorrow|tonight|this|next) .+ (?:to|about) .+)", "remind me {q}"),
    (rf"(?:the |my )?(?P<q>{_FOOD}) (?:needs?|takes?|has to cook(?: for)?) (?P<when>{_SPAN})", "set a {q} timer for {when}"),
    (rf"(?:set|start) (?:a |the )?timer for (?:the |my )?(?P<q>{_FOOD})[, ]+(?P<when>{_SPAN})", "set a {q} timer for {when}"),
    (rf"time (?P<when>{_SPAN})|count down (?P<when>{_SPAN})", "set a timer for {when}"),
    (r"how (?:long|much time) (?:is (?:left|there)|until (?:my|the) timer (?:goes off|is done|ends|rings))(?: on (?:my|the) timer)?|when does (?:my|the) timer (?:go off|end|ring)",
     "how much time is left on the timer"),
    (r"give me (?P<n>\w+) more (?P<u>minutes?|seconds?|hours?)(?: on (?:that|the|my) timer)?|(?P<n>\w+) more (?P<u>minutes?|seconds?)", "add {n} {u} to the timer"),
    # -- lists and notes
    (r"(?:we're|we are|i'm|i am|we've run|i've run|we have run|i have run) (?:all )?out of (?!time|here|town|breath|ideas|luck|work|money|patience|touch|control|bed|order|energy|options|space|memory)"
     r"(?P<q>[\w' -]{2,30})", "add {q} to my shopping list"),
    (r"(?:we|i) need (?P<q>(?:(?:some |more |a (?:loaf|carton|bottle|pack|bag|box) of )?(?:milk|bread|eggs?|butter|cheese|sugar|flour|salt|pepper|coffee|tea|rice|pasta|apples|bananas|onions|garlic"
     r"|tomatoes|potatoes|batteries|toilet paper|paper towels|soap|shampoo|toothpaste|detergent|juice|yogh?urt|cereal|chicken|oil|cat food|dog food)(?:,? and |, )?){1,5})", "add {q} to my shopping list"),
    (r"don't let me forget (?:the |to buy |to get )(?P<q>[\w' -]{2,30})|(?:i need to remember|remind me) to (?:buy|get|pick up) (?P<q>[\w' -]{2,30})", "add {q} to my shopping list"),
    (r"(?:cross|tick|strike|take) (?P<q>.+?) off (?:my|the|our) (?P<l>shopping|grocery|to-?do) list", "check off {q} from my {l} list"),
    (r"what do (?:we|i) (?:still )?(?:need|have) (?:to (?:buy|get)|from the (?:shop|store|supermarket))|what(?:'s| is|'s left| is left) (?:still )?(?:to buy|on (?:the|our) shopping list)",
     "what is on my shopping list"),
    (r"what (?:do i (?:still )?have to do|was on my to-?do list)(?: again| today)?|what(?:'s| is) (?:still )?left to do", "what is on my to-do list"),
    (r"(?:jot|write|note|get) (?:this |it )?down (?:that )?(?P<q>(?!\b(?:to|from|on|off|here|there)\b).+)|make a (?:quick )?note (?:that |saying |of )?(?P<q>.+)", "take a note {q}"),
    (r"what (?:are|do) my notes (?:about|say)|what did i (?:write|note) down|what(?:'s| is) in my notes", "read my notes"),
    # -- weather, news, day
    (rf"(?:do|will|should|would) i (?:need|want|take|bring|wear) {_WEAR}{_PART}(?: (?:today|tonight|tomorrow|with me|outside|out there|there))*"
     r"|(?:is|will) it (?:going to |gonna )?(?:be |get )?(?:really |very |too )?(?:cold|hot|warm|nice|sunny|windy|freezing|cloudy|chilly|humid|dry|wet)(?: (?:outside|out|out there|today|tonight|tomorrow|this \w+))*"
     r"|how (?:cold|hot|warm|windy) is it(?: (?:outside|out|out there|today|right now))?|what(?:'s| is) (?:it|the weather) like (?:outside|out|out there)(?: today)?", "what's the weather"),
    (r"(?:what(?:'s| is|'s been) (?:happening|going on|new) in the (?:world|news)|what(?:'s| is| are) (?:the|today's) (?:latest )?(?:news|headlines)|(?:tell|read|give) me (?:the|some) (?:latest )?(?:news|headlines)"
     r"|(?:is there )?any (?:interesting |big )?news|anything (?:new |interesting )?in the news)(?: today| this morning| tonight)?", "what's the local news"),
    (rf"(?:do i have|have i got|is there|are there|did i have) (?:anything|something|any (?:plans|meetings|appointments|events)|a meeting|an appointment)(?: (?:on|planned|scheduled))?(?: for)? {_DAY}{_PART}"
     rf"|what(?:'s| is| am i) (?:doing|on|happening|planned|on my plate|going on)(?: for)? {_DAY}{_PART}|what does (?:my day|today) look like|am i (?:busy|free) {_DAY}{_PART}",
     ("calendar_day", {"day": "{day|today}"})),
    (r"when(?:'s| is) my next (?:appointment|meeting|event)", "what is my next appointment"),
    # -- mail
    (r"(?:did|do|have) i (?:get|got|have|receive|received) (?:any )?(?:new )?(?:e-?mails?|mail)(?: today)?|has (?:anyone|anybody|somebody) (?:e-?mailed|written to|mailed) me(?: today)?"
     r"|who (?:wrote|e-?mailed|has written)(?: to)? me(?: today)?|did (?:anyone|anybody) (?:write|e-?mail)(?: to)? me(?: today)?|(?:is there )?anything (?:new|important|urgent) in my (?:inbox|mail|e-?mail)"
     r"|did (?:anything|something) (?:important|urgent|new) come in(?: the)? (?:mail|e-?mail)|any (?:new )?(?:e-?mails?|mail)(?: today)?", "any unread emails"),
    # -- this computer
    (r"how much (?:battery|juice|power|charge) (?:do i have|is|does (?:my|the|this) (?:laptop|computer|battery) have)(?: left| remaining)?(?: left)?|do i (?:need|have) to (?:charge|plug in) (?:this(?: thing)?|my (?:laptop|computer)|the (?:laptop|computer|battery))"
     r"|is (?:my|the) battery (?:okay|ok|low|full|charged|good|alright)", "what's the battery level"),
    (r"(?:am i|are we|is (?:my|the|this) (?:computer|laptop|disk)) (?:running )?(?:out of|low on) (?:disk )?(?:space|storage)|is there (?:enough|any|still) (?:free )?(?:space|room)(?: left)? on (?:my|the|this) (?:disk|computer|laptop|drive)"
     r"|(?:i wonder )?how much (?:space|room|storage) (?:is (?:left|there|free)|do i have(?: left)?)(?: (?:left )?on (?:my|the|this) (?:disk|computer|laptop|drive))?", "how much disk space is left"),
    (r"is (?:my|the|this) (?:computer|laptop|pc) (?:running |getting )?(?:too )?(?:hot|warm|overheating)|(?:my|the|this) (?:computer|laptop|pc) (?:is|feels|gets) (?:really |very |so |too )?hot", "how hot is my computer"),
    (r"(?:why is )?(?:my|the|this) (?:computer|laptop|pc) (?:is )?(?:so |really |very |too |being )*(?:slow|sluggish|laggy)(?: today)?|what(?:'s| is) (?:eating it|slowing (?:it|this|my computer|the computer) down|making (?:it|this|my computer) (?:so )?slow)",
      "what is using my cpu"),
    # -- why her last answer was slow (#196): the measured stages of that turn, not the computer
    (r"(?:why|how|what)(?:'s| is| was| were| did| does| took)? ?(?:that|it|this|your|my|the)? ?(?:answer|reply|response|speech|voice|words)? ?(?:take|took|be|was|is)? ?(?:so |that |really |very )?(?:long|slow)(?: to (?:answer|reply|respond|speak|get back))?"
     r"|how long did (?:that|it|this|your|my|the)? ?(?:answer|reply|response|speech|voice|words)? ?take"
     r"|(?:that|it) took (?:ages|forever|so long|a long time|for ever|forever and a day)"
     r"|(?:why|how)(?: are| is| were)? you so slow(?: to (?:answer|reply|respond|speak|get back))?",
     ("explain_delay", {})),
    (r"(?:get rid of|shut|close|dismiss) (?:this|that)(?: window)?|i(?: want| need|'d like)? to get rid of this window", "close this window"),
    (r"(?:i(?: want|'d like| need) to|let me) see (?:my|the) desktop|(?:hide|clear|minimi[sz]e) (?:all )?(?:of )?(?:the|my|these) windows|there are too many windows(?: open| in my way| here)*|clear (?:my|the) (?:screen|desktop)",
     "show the desktop"),
    (r"what (?:have i got|do i have|is|programs are|apps are) (?:currently )?open(?: right now)?", "what windows are open"),
    (r"lock (?:up )?(?:my|the|this) (?:computer|laptop|pc)|lock (?:it|everything) up", "lock the screen"),
    (r"(?:i need|take|get|make|grab|give me) (?:me )?an? (?:photo|picture|image|snapshot|screen ?grab) of (?:my|the|this) (?:screen|desktop)|screenshot(?: this)?", "take a screenshot"),
    (r"shut (?:the |my )?(?P<q>browser|firefox|chrome|editor|terminal) down|shut down (?:the |my )?(?P<q>browser|firefox|chrome|editor|terminal)", "close {q}"),
    (r"(?:(?:turn on|switch on|use|enable|i want|switch to|go to|give me) (?:the )?dark (?:mode|theme)|dark (?:mode|theme)(?: on)?|(?:turn|switch) (?:the )?dark (?:mode|theme) on"
     r"|(?:make|switch|turn) (?:it|everything|the (?:screen|desktop)|my (?:screen|desktop)) (?:to )?dark(?:er)?|i want it easier on my eyes)", "switch to the dark theme"),
    (r"(?:turn on|switch on|use|enable|switch to|go to) (?:the )?light (?:mode|theme)|(?:turn|switch) (?:off (?:the )?dark (?:mode|theme)|(?:the )?dark (?:mode|theme) off)|(?:make|switch|turn) (?:it|everything|the (?:screen|desktop)) (?:to )?light", "switch to the light theme"),
    (r"(?:turn|switch) on (?:the )?noise cancell?(?:ation|ing)", "turn noise cancellation on"),
    (r"(?:turn|switch) off (?:the )?noise cancell?(?:ation|ing)", "turn noise cancellation off"),
    (r"(?:tell me |what(?:'s| is) (?:that|the) thing i |what (?:was that thing |did )i )(?:what(?:'s| is) on my clipboard|(?:just |last )?(?:copied|copy)(?: earlier| last| before)?)|what was (?:that|the last) thing i copied(?: earlier)?",
     "read my clipboard"),
    (r"(?:take me|go|bring me|i want to go|get me) back(?: to)?(?: the)? (?:previous|last)? ?(?:page|site|one)(?: before| i was on)?", "go back"),
    (r"(?:where did i (?:save|put)|i can't find|i cannot find|where(?:'s| is)) my (?P<q>report|tax return|resume|cv|essay|invoice|presentation|spreadsheet|letter|homework|thesis|contract|budget|photos?)(?: file| document)?(?: anywhere)?",
     "find the file {q}"),
    (r"(?:tidy|clean|fix) up (?:the text|what|the words|the sentence|the paragraph) i(?:'ve| have)? (?:selected|highlighted|marked)|(?:tidy|clean) up (?:the|my) (?:selected|highlighted) text", "clean up the selection"),
    # -- home
    (r"it(?:'s| is) (?:too |so |really |very |getting )*dark in (?:the |my )?(?P<q>(?!here\b)[\w ]{3,20})", "turn on the {q} lights"),
    (r"(?:the |my )?(?P<q>(?!the |my )[\w ]{3,20}?) lights? (?:is|are) (?:way |much |a bit |far )*too bright|dim (?:the |my )?(?P<q>(?!the |my )[\w ]{3,20}?) lights?(?: a (?:bit|little))?", "set the {q} lights to 30 percent"),
    (r"dim (?:the |my |all the )?lights?(?: a (?:bit|little))?|(?:the |my )?lights? (?:is|are) (?:way |much |a bit |far )*too bright", "set the lights to 30 percent"),
    (r"(?:switch|turn) (?:the |my )?(?P<q>(?!the |my )[\w ]{3,25}? (?:light|lights|lamp|fan)) (?P<s>on|off)", "turn {s} the {q}"),
    # -- the world
    (r"what(?:'s| is) the time (?:over |right now )?in (?P<q>[\w .-]+)|what time (?:is it|do they have) (?:over |right now )?in (?P<q>[\w .-]+?)", "what time is it in {q}"),
    (r"(?:where(?:'s| is) (?:the|a)|find me (?:the|a)|i need (?:the|a)|is there an?|how far is the) (?:nearest|closest|nearby|good)? ?(?P<q>pizza|coffee|petrol|gas|pharmacy|atm|supermarket|hospital|restaurant|cafe|bank|bakery|hotel|parking|toilet|bus|train)"
     r"(?P<k>(?: (?:place|station|stop|shop|machine|garage|lot))?)(?: (?:near me|nearby|around here|near here|close by))?", "nearest {q} {k}"),
    (r"(?:get|bring|drive|guide) me to (?P<q>(?:the |my )?(?:airport|station|train station|bus station|hospital|beach|mall|office|city cent(?:er|re)|downtown|centre|center|harbou?r|museum|zoo|stadium|university|school|work|hotel))", "directions to {q}"),
    (r"(?:where(?:'s| is)|when (?:does|will|is)) my (?:package|parcel|delivery)(?: (?:come|arrive|arriving|coming|get here))?|what orders are arriving soon", "what is arriving this week"),
    (r"what(?:'s| is) for (?:dinner|supper|lunch)(?: tonight| today)?|what (?:should|can|could) (?:i|we) (?:cook|eat|make for dinner|have for dinner)(?: tonight| today)?|i don't know what to (?:cook|eat)(?: tonight| today)?",
     "what should i cook tonight"),
    (r"i (?:want|need|have) to (?:concentrate|focus)(?: for (?P<when>an? (?:hour|while)|\w+ minutes))?|help me (?:concentrate|focus)", ("focus_start", {"duration": "{when}", "what": ""})),
    (r"i (?:just )?(?:deleted|moved|renamed) (?:that|the|a|my) (?:file|folder) by (?:mistake|accident)", "undo that"),
)
_COMPILED: list[tuple[re.Pattern[str], Target]] = []


def _compile(pattern: str) -> re.Pattern[str]:
    """Every way of saying it may use the same group name: they are numbered here."""
    numbers = count()
    return re.compile(re.sub(r"\(\?P<(\w+)>", lambda group: f"(?P<{group[1]}_{next(numbers)}>", pattern), re.IGNORECASE)


def _tidy(text: str) -> str:
    said = " ".join(text.replace("\u2019", "'").split()).strip(" .!?,\u2026")
    while True:
        shorter = _TAIL.sub("", _LEAD.sub("", said)).strip(" .!?,")
        if shorter == said or not shorter:
            return said
        said = shorter


def _match(said: str) -> Target | None:
    if not _COMPILED:
        _COMPILED.extend((_compile(pattern), target) for pattern, target in _ASKS)
    for pattern, target in _COMPILED:
        found = pattern.fullmatch(said)
        if found is None:
            continue
        words = {name.partition("_")[0]: value.strip() for name, value in found.groupdict().items() if value is not None}

        def fill(template: str, words: dict[str, str] = words) -> str:
            return re.sub(r"\{(\w+)(?:\|(\w*))?\}", lambda slot: words.get(slot[1], slot[2] or ""), template).strip()

        return fill(target) if isinstance(target, str) else (target[0], {key: fill(value) for key, value in target[1].items()})
    return None


def plain_request(text: str) -> Target | None:
    """The plain command, or the tool and its arguments, that an everyday sentence asks for; None for anything else."""
    said = _tidy(text)
    target = _match(said) or _match(" ".join(text.split()).strip(" .!?"))  # "Is my battery okay?" ends in a word that _tidy drops
    if target is None:
        parts = [part for part in (_tidy(part) for part in _PARTS.split(said)) if part]
        if 2 <= len(parts) <= 3:
            found = [(part, target) for part in parts if (target := _match(part)) is not None]
            rest = [part for part in parts if part not in [part for part, _target in found]]
            if len({str(target) for _part, target in found}) == 1 and all(_REMARK.match(part) for part in rest):
                target = found[0][1]
    return target
