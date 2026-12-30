"""Centered assistant shell: a true-center stage with floating overlays.

Every secondary element (task rail, choice card, attachment button, model
picker, status controls) is an ``Gtk.Overlay`` child, so none of them steals
space from the stage and the assistant stays at the physical center of the
window. Model mutations arrive from worker threads and are marshalled into the
GTK thread with ``GLib.idle_add`` before any widget is touched.
"""

from __future__ import annotations

from collections.abc import Callable

import gi

gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

from voxa.agent.tools import transcribe_file as transcribe_tools  # noqa: E402
from voxa.config import Settings  # noqa: E402
from voxa.tips import tips_for  # noqa: E402

from .assistant_view import BADGE_PATH, AssistantView  # noqa: E402
from .character_picker import PortraitPicker  # noqa: E402
from .choice_overlay import ChoiceOverlay  # noqa: E402
from .exchange_panel import ExchangePanel  # noqa: E402
from .face_quality import FaceQualitySwitch  # noqa: E402
from .focus_popup import FocusPopup  # noqa: E402
from .focus_window import FocusWindow  # noqa: E402
from .model_selector import ModelSelector  # noqa: E402
from .notice import NoticeBar  # noqa: E402
from .state import AssistantModel, AssistantState  # noqa: E402
from .status_controls import StatusControls  # noqa: E402
from .task_panel import TaskPanel  # noqa: E402
from .tips_panel import TipsPanel  # noqa: E402

BADGE_SIZE = 24
EDGE_MARGIN = 24
TIPS_ROTATE_MS = 8000


class AssistantShell(Gtk.Overlay):
    """The whole application body: centered assistant plus floating overlays."""

    def __init__(self, model: AssistantModel, settings: Settings | None = None) -> None:
        super().__init__()
        self.model = model
        self.settings = settings
        self._tips_tick = 0
        self._tips_timer = 0

        self.on_active: Callable[[], None] | None = None
        self.on_offline: Callable[[], None] | None = None
        self.on_pause: Callable[[], None] | None = None
        self.on_attach: Callable[[], None] | None = None
        self.on_model_selected: Callable[[str], None] | None = None
        self.on_backend_selected: Callable[[str], None] | None = None
        self.on_status_clicked: Callable[[], None] | None = None
        self.on_character_selected: Callable[[str], None] | None = None
        self.on_face_mode_selected: Callable[[str], None] | None = None
        self.on_present: Callable[[], None] | None = None
        # Task vconv1: set by the window to True while a follow-up window is open, so the READY
        # standby tip can say the wake word is not required. Defaults to False (wake word required).
        self.followup_open: Callable[[], bool] | None = None
        self.focus_window: FocusWindow | None = None

        self.set_hexpand(True)
        self.set_vexpand(True)

        # The stage owns the full dimensions of the shell. Spacers take the
        # slack so the assistant is centered both horizontally and vertically.
        stage = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        stage.set_halign(Gtk.Align.FILL)
        stage.set_valign(Gtk.Align.FILL)
        stage.set_hexpand(True)
        stage.set_vexpand(True)

        top_spacer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        # The face takes all the height there is; the spacers only keep it clear of the header and of the
        # two control rows that float over the bottom of the window.
        top_spacer.set_size_request(-1, 6)
        bottom_spacer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        bottom_spacer.set_size_request(-1, 112)

        character_id = "" if settings is None else settings.character_id
        face_mode = "prerendered" if settings is None else settings.face_mode
        self.assistant_view = AssistantView(character_id, face_mode=face_mode)
        self.assistant_view.set_halign(Gtk.Align.FILL)
        self.assistant_view.set_valign(Gtk.Align.FILL)
        self.assistant_view.set_vexpand(True)

        stage.append(top_spacer)
        stage.append(self.assistant_view)
        stage.append(bottom_spacer)
        self.set_child(stage)

        # Task rail: part of the left column built below, between the tips and the
        # bottom-left controls, so it can never be drawn over them (crhy/voxa#139).
        self.task_panel = TaskPanel(on_cancel=self._cancel_task)
        self.task_panel.set_halign(Gtk.Align.START)
        self.task_panel.set_valign(Gtk.Align.START)

        # Latest question and answer, kept on screen until the next question.
        self.exchange_panel = ExchangePanel()
        self.exchange_panel.set_halign(Gtk.Align.END)
        self.exchange_panel.set_valign(Gtk.Align.START)
        self.exchange_panel.set_margin_end(EDGE_MARGIN)
        self.exchange_panel.set_margin_top(EDGE_MARGIN)
        self.add_overlay(self.exchange_panel)

        # Notification pop-up (crhy/voxa#139): it joins the left column below, right
        # above the FACIAL QUALITY / Local AI controls, so GTK itself lays it out clear
        # of the menu at every window size.
        self.notice_bar = NoticeBar()

        # Contextual choice card: in the left column (below), under the tips and above
        # the task rail, so it can never overlap the rail or the bottom-left controls.
        self.choice_overlay = ChoiceOverlay(on_choice=self._answer_choice)
        self.choice_overlay.set_halign(Gtk.Align.START)
        self.choice_overlay.set_valign(Gtk.Align.START)

        # Contextual tips for whatever the user is doing: the top of the left column.
        self.tips_panel = TipsPanel()
        self.tips_panel.set_halign(Gtk.Align.START)
        self.tips_panel.set_valign(Gtk.Align.START)

        # Focus pop-up: the talking head plus a status caption, top-right, shown only
        # while the window is not focused (the user is working elsewhere).
        self.focus_popup = FocusPopup()
        self.focus_popup.set_halign(Gtk.Align.END)
        self.focus_popup.set_valign(Gtk.Align.START)
        self.focus_popup.set_margin_end(EDGE_MARGIN)
        self.focus_popup.set_margin_top(EDGE_MARGIN)
        self.focus_popup.set_click_callback(self._popup_clicked)
        self.add_overlay(self.focus_popup)

        # Bottom row: attachment, model picker, status controls.
        self.attachment_button = Gtk.Button(icon_name="mail-attachment-symbolic")
        self.attachment_button.add_css_class("flat")
        self.attachment_button.set_tooltip_text("Attach files")
        self.attachment_button.update_property(
            [Gtk.AccessibleProperty.LABEL], ["Attach files"]
        )
        self.attachment_button.set_halign(Gtk.Align.START)
        self.attachment_button.set_valign(Gtk.Align.END)
        self.attachment_button.set_margin_start(EDGE_MARGIN)
        self.attachment_button.set_margin_bottom(EDGE_MARGIN)
        self.attachment_button.connect("clicked", lambda *_: self._fire(self.on_attach))
        self.add_overlay(self.attachment_button)

        self.model_selector = ModelSelector(
            on_model_selected=self._model_selected,
            on_backend_selected=self._backend_selected,
            on_status_clicked=self._status_clicked,
            stacked=True,
        )
        self.character_picker = PortraitPicker(
            on_character_selected=self._character_selected,
        )
        # Two narrow blocks in the bottom-left corner, above the attachment button: the middle of the
        # window belongs to the face and its caption, the right to the ACTIVE / PAUSE / OFFLINE buttons.
        self._bottom_controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        self.face_quality = FaceQualitySwitch(on_selected=self._face_mode_selected, stacked=True)
        self.face_quality.set_halign(Gtk.Align.START)
        self.model_selector.set_halign(Gtk.Align.START)
        self._bottom_controls.append(self.face_quality)
        self._bottom_controls.append(self.model_selector)
        self.level_bar = Gtk.LevelBar()
        self.level_bar.set_min_value(0)
        self.level_bar.set_max_value(4000)
        self.level_bar.set_value(0)
        self.level_bar.set_size_request(150, -1)
        self.level_bar.set_tooltip_text("Microphone level")
        self.level_bar.add_css_class("mic-level")
        self._bottom_controls.append(self.level_bar)
        self.level_label = Gtk.Label(label="0", xalign=0)
        self.level_label.add_css_class("dim-label")
        self._bottom_controls.append(self.level_label)
        self._bottom_controls.set_halign(Gtk.Align.START)
        self._bottom_controls.set_valign(Gtk.Align.END)
        # crhy/voxa#139: the notification pop-up, tips, task rail and these controls
        # share ONE vertical column, so GTK lays them out one under another: a long
        # task list shrinks and scrolls inside its rail instead of being drawn over
        # FACIAL QUALITY / Local AI. (They used to be three independent overlays, and
        # the rail was centred on top of the controls.)
        self._left_column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self._left_column.set_halign(Gtk.Align.START)
        self._left_column.set_valign(Gtk.Align.FILL)
        self._left_column.set_margin_start(EDGE_MARGIN)
        self._left_column.set_margin_top(EDGE_MARGIN)
        self._left_column.set_margin_bottom(EDGE_MARGIN + 44)
        self._left_column.append(self.tips_panel)
        self._left_column.append(self.choice_overlay)
        self._left_column.append(self.task_panel)
        column_spacer = Gtk.Box()
        column_spacer.set_vexpand(True)
        self._left_column.append(column_spacer)
        self._left_column.append(self.notice_bar)
        self._left_column.append(self._bottom_controls)
        self.add_overlay(self._left_column)
        self._level_css_provider = self._install_level_css()

        self.status_controls = StatusControls(
            on_active=self._activate,
            on_offline=self._go_offline,
            on_pause=self._pause,
        )
        self.status_controls.set_halign(Gtk.Align.END)
        self.status_controls.set_valign(Gtk.Align.END)
        self.status_controls.set_margin_end(EDGE_MARGIN)
        self.status_controls.set_margin_bottom(EDGE_MARGIN)
        self.add_overlay(self.status_controls)

        self.model.on_state_changed = self._on_state_changed
        self.model.on_tasks_changed = self._on_tasks_changed

        # Render whatever the model already holds.
        self._apply_state(self.model.state, self.model.detail)
        self._apply_tasks(list(self.model.tasks.values()))
        self._tips_timer = GLib.timeout_add(TIPS_ROTATE_MS, self._rotate_tips)

    # ------------------------------------------------------------ public API

    def set_models(
        self, models: list[str], selected: str = "", backend: str = "llamacpp", reachable: bool = True
    ) -> None:
        """Fill the model dropdown and select the active backend."""
        self.model_selector.set_models(models, selected, reachable, backend)
        self.model_selector.set_backend(backend)

    def set_backend(self, backend: str) -> None:
        """Select the backend in the main-shell picker without firing the callback."""
        self.model_selector.set_backend(backend)

    def set_characters(self, selected: str = "") -> None:
        """Fill the character dropdown and select the active character."""
        self.character_picker.refresh()
        if selected:
            self.character_picker.set_selected(selected)

    def show_notice(self, text: str) -> None:
        self.notice_bar.show_text(text)

    def set_window_focus(self, focused: bool) -> None:
        """Show the focus pop-up when the window is not focused."""
        if self.focus_window is None:
            self.focus_popup.set_window_focus(focused)
            return
        self.focus_popup.set_visible(False)
        if focused:
            self.focus_window.hide_window()
        else:
            self.focus_window.set_character(self.assistant_view._character_id)
            self.sync_focus_face()
            if not self.focus_window.get_visible():
                self.focus_window.show_at_corner(self._focus_monitor())
            else:
                self.focus_window.keep_on_top()

    def sync_focus_face(self) -> None:
        """Give the floating head the main face's quality mode and the frames it is showing now."""
        if self.focus_window is None:
            return
        self.focus_window.set_face_mode(self.assistant_view.get_face_mode())
        photo = getattr(self.assistant_view, "_photo_renderer", None)
        self.focus_window.set_live_frames(getattr(photo, "_live_buffer", None))
        self.focus_window.set_idle_clip(getattr(photo, "_idle_clip", None))

    def show_live_frames(self, buffer) -> None:
        """Neural-face frames for the utterance about to play: the main face and the floating head."""
        photo = getattr(self.assistant_view, "_photo_renderer", None)
        if photo is not None:
            photo.set_live_frames(buffer)
        if self.focus_window is not None:
            self.focus_window.set_live_frames(buffer)

    def show_idle_clip(self, clip) -> None:
        """Looped idle clip for the silent High face: the main face and the floating head.

        ``None`` stops the loop and returns both to the still portrait.  The clip is
        pre-rendered once by the face server, so replaying it costs no GPU.
        """
        photo = getattr(self.assistant_view, "_photo_renderer", None)
        if photo is not None:
            photo.set_idle_clip(clip)
        if self.focus_window is not None:
            self.focus_window.set_idle_clip(clip)

    def _install_level_css(self) -> Gtk.CssProvider | None:
        """Give the microphone level bar a visible fill on any theme."""
        display = Gdk.Display.get_default()
        if display is None:
            return None
        provider = Gtk.CssProvider()
        provider.load_from_data(
            b"""
            levelbar.mic-level > trough { background-color: #c8c8c8; }
            levelbar.mic-level > trough > fill { background-color: #2e8b57; }
            """
        )
        Gtk.StyleContext.add_provider_for_display(
            display,
            provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )
        return provider

    def set_audio_level(self, level: float) -> None:
        """Forward the microphone level to the assistant view and the level bar."""
        self.level_bar.set_value(level * 4000.0)
        self.level_label.set_text(str(int(level * 4000.0)))
        self.assistant_view.set_audio_level(level)
        if self.focus_window is not None:
            self.focus_window.set_audio_level(level)

    def set_word_timeline(self, words: list[tuple[str, float, float]]) -> None:
        """Forward Edge TTS word boundaries to the assistant view."""
        self.assistant_view.set_word_timeline(words)
        if self.focus_window is not None:
            self.focus_window.set_word_timeline(words)

    def set_speech_clock(self, clock) -> None:
        """Forward the playback clock to the assistant view."""
        self.assistant_view.set_speech_clock(clock)
        if self.focus_window is not None:
            self.focus_window.set_speech_clock(clock)

    def enable_focus_window(self, on_activate=None) -> None:
        """Use the floating head (a separate window) instead of the badge inside this window."""
        if self.focus_window is None:
            self.focus_window = FocusWindow(on_activate=on_activate)
            self.focus_window.set_state(self.model.state, "")
        self.focus_popup.set_visible(False)

    def close_focus_window(self) -> None:
        if self.focus_window is not None:
            self.focus_window.destroy()
            self.focus_window = None

    def reset_word_timeline(self) -> None:
        if self.focus_window is not None:
            self.focus_window.reset_word_timeline()

    def _focus_monitor(self):
        """Geometry (x, y, width, height) of the monitor this window is on, or None."""
        try:
            surface = self.get_root().get_surface()
            g = surface.get_display().get_monitor_at_surface(surface).get_geometry()
            return (g.x, g.y, g.width, g.height)
        except Exception:
            return None

    # -------------------------------------------------------------- internals

    def _on_state_changed(self, state: AssistantState, detail: str) -> None:
        GLib.idle_add(self._apply_state, state, detail, priority=GLib.PRIORITY_DEFAULT)

    def _apply_state(self, state: AssistantState, detail: str) -> bool:
        self.assistant_view.set_state(state, detail)
        self.status_controls.set_state(state)
        self.assistant_view.set_listening(state is AssistantState.LISTENING)
        self.assistant_view.set_thinking(state is AssistantState.THINKING)
        self.assistant_view.set_speaking(state is AssistantState.SPEAKING)
        self.focus_popup.set_state(state, detail)
        if self.focus_window is not None:
            self.focus_window.set_state(state, detail)
        self._refresh_tips(state)
        return False

    def _refresh_tips(self, state: AssistantState) -> None:
        """Push the current state's tips into the top-left tips panel."""
        followup_open = bool(self.followup_open()) if self.followup_open is not None else False
        context = {
            "tick": self._tips_tick,
            "face_mode": self.settings.face_mode if self.settings else "prerendered",
            "followup_open": followup_open,
        }
        self.tips_panel.set_tips(tips_for(state.name, context))

    def _rotate_tips(self) -> bool:
        """Bump the rotation tick every 8 s and reschedule (READY tips cycle)."""
        self._tips_tick += 1
        self._refresh_tips(self.model.state)
        self._tips_timer = GLib.timeout_add(TIPS_ROTATE_MS, self._rotate_tips)
        return False

    def _on_tasks_changed(self, tasks) -> None:
        GLib.idle_add(self._apply_tasks, tasks, priority=GLib.PRIORITY_DEFAULT)

    def _apply_tasks(self, tasks) -> bool:
        self.task_panel.set_tasks(tasks)
        waiting = next((task for task in tasks if task.requires_user_input), None)
        if waiting is not None:
            self.choice_overlay.show_choices(waiting)
        else:
            self.choice_overlay.hide_choices()
        return False

    def _answer_choice(self, task_id: str, choice: str) -> None:
        if choice == "Cancel":
            self.model.cancel_task(task_id)
        else:
            self.model.resolve_choice(task_id, choice)

    def _cancel_task(self, task_id: str) -> None:
        """Cancel a task; stopping a transcription task stops the transcription itself (#195)."""
        task = self.model.tasks.get(task_id)
        try:
            self.model.cancel_task(task_id)
        except (KeyError, ValueError):
            pass
        if task is not None and task.title.startswith("Transcribe"):
            transcribe_tools.cancel_active()

    def _model_selected(self, name: str) -> None:
        self._fire(self.on_model_selected, name)

    def _backend_selected(self, backend: str) -> None:
        self._fire(self.on_backend_selected, backend)

    def _status_clicked(self) -> None:
        self._fire(self.on_status_clicked)

    def _character_selected(self, character_id: str) -> None:
        self._fire(self.on_character_selected, character_id)

    def _face_mode_selected(self, face_mode: str) -> None:
        self._fire(self.on_face_mode_selected, face_mode)

    def _popup_clicked(self) -> None:
        """Corner pop-up click: present the window, then activate if the Active button is live."""
        self._fire(self.on_present)
        if self.status_controls.active_button.get_sensitive():
            self._activate()

    def _activate(self) -> None:
        self._fire(self.on_active)

    def _go_offline(self) -> None:
        self._fire(self.on_offline)

    def _pause(self) -> None:
        self._fire(self.on_pause)

    @staticmethod
    def _fire(callback: Callable | None, *args) -> None:
        if callback is not None:
            callback(*args)


def build_header(menu_model: Gio.MenuModel | None = None, end_widget: Gtk.Widget | None = None) -> Adw.HeaderBar:
    """A clean header: badge plus the name on the left, menu button on the right.

    ``end_widget`` (the portrait picker) is packed after the menu button so it
    sits just left of it in the top-right corner.
    """
    header = Adw.HeaderBar()

    brand = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    try:
        texture = Gdk.Texture.new_from_filename(str(BADGE_PATH))
        # Gtk.Image with a pixel size is a hard cap; a Gtk.Picture would render the
        # 1024 px texture at full size and blow the header up.
        badge = Gtk.Image.new_from_paintable(texture)
        badge.set_pixel_size(BADGE_SIZE)
        badge.set_valign(Gtk.Align.CENTER)
        brand.append(badge)
    except Exception:
        pass

    name = Gtk.Label(label="Voxa")
    name.add_css_class("voxa-brand")
    brand.append(name)
    header.pack_start(brand)
    header.set_title_widget(Gtk.Label())

    if menu_model is not None:
        menu_button = Gtk.MenuButton()
        menu_button.set_icon_name("open-menu-symbolic")
        menu_button.set_menu_model(menu_model)
        header.pack_end(menu_button)

    if end_widget is not None:
        header.pack_end(end_widget)

    return header
