""""Do that again": which sentences mean it, and which command it may repeat."""

# Tool -> the actions that are one small step, harmless and easily reversed (None: every call of that tool).
# Anything not listed is never repeated (issue #191): deleting, sending, buying and typing need the words again.
REPEATABLE = {
    "system_volume": frozenset({"louder", "quieter"}),
    "media_control": frozenset({"next", "previous", "forward", "back"}),
    "compiz_control": frozenset({
        "zoom_in", "zoom_in_more", "zoom_out", "zoom_left", "zoom_right", "cube_left", "cube_right",
    }),
    "scroll": None,
}
EXPIRES_SECONDS = 120.0

REPEAT_PHRASES = frozenset({
    "again", "do that again", "do it again", "do that once more", "once more",
    "one more time", "same again", "and again", "repeat that action",
    "do the same again", "more",
})


def _normalize(text: str) -> str:
    t = text.lower()
    for ch in ".,!?\u2014":
        t = t.replace(ch, " ")
    words = t.split()
    if words and words[0] in ("voxa", "and"):
        words = words[1:]
    if words and words[-1] == "please":
        words = words[:-1]
    return " ".join(words)


def is_repeat_action(text: str) -> bool:
    return _normalize(text) in REPEAT_PHRASES


def repeatable(call) -> bool:
    if call.tool not in REPEATABLE:
        return False
    actions = REPEATABLE[call.tool]
    return actions is None or call.args.get("action") in actions


class LastAction:
    """The one action "again" may repeat: the newest, once it has succeeded, for a short while.

    begin() forgets the previous action and returns a ticket. Only the newest ticket is honoured, so a slow
    action that ends after another command, a pause or going offline is never remembered.
    """

    def __init__(self) -> None:
        self._ticket = 0
        self._call = None
        self._at = 0.0

    def begin(self) -> int:
        self._ticket += 1
        self._call = None
        return self._ticket

    clear = begin

    def succeeded(self, ticket: int, call, now: float) -> None:
        if ticket == self._ticket and repeatable(call):
            self._call, self._at = call, now

    def take(self, now: float):
        """The action to repeat, or None. Either way it is forgotten: it has to succeed again to count again."""
        call = self._call if now - self._at < EXPIRES_SECONDS else None
        self.clear()
        return call
