from voxa.apps import (
    build_aliases,
    clean_spoken_app_name,
    correct_names,
    match_app,
    parse_desktop_dump,
    phonetic_key,
)

DUMP = """@@@/usr/share/applications/org.gimp.GIMP.desktop
[Desktop Entry]
Type=Application
Name=GNU Image Manipulation Program
Exec=gimp-3.0 %U
@@@/usr/share/applications/org.libreoffice.LibreOffice.writer.desktop
[Desktop Entry]
Type=Application
Name=LibreOffice Writer
@@@/usr/share/applications/org.libreoffice.LibreOffice.calc.desktop
[Desktop Entry]
Type=Application
Name=LibreOffice Calc
@@@/usr/share/applications/io.github.crhy.SpacedBazaar.desktop
[Desktop Entry]
Type=Application
Name=Spaced Bazaar
@@@/usr/share/applications/com.anthropic.Claude.desktop
[Desktop Entry]
Type=Application
Name=Claude
@@@/usr/share/applications/com.obsproject.Studio.desktop
[Desktop Entry]
Type=Application
Name=OBS Studio
@@@/usr/share/applications/io.github.crhy.BrutalChess.desktop
[Desktop Entry]
Type=Application
Name=Brutal Chess
@@@/usr/share/applications/com.brave.Browser.desktop
[Desktop Entry]
Type=Application
Name=Brave
"""

APPS = parse_desktop_dump(DUMP)


def _name(query: str) -> str | None:
    app = match_app(query, APPS)
    return app.name if app else None


def test_fuzzy_names():
    assert _name("gimp") == "GNU Image Manipulation Program"
    assert _name("Gimp") == "GNU Image Manipulation Program"
    assert _name("the GAMP") == "GNU Image Manipulation Program"
    assert _name("GNU image program") == "GNU Image Manipulation Program"
    assert _name("Libra Office right") == "LibreOffice Writer"
    assert _name("libre office writer") == "LibreOffice Writer"
    assert _name("writer") == "LibreOffice Writer"
    assert clean_spoken_app_name("Write") == "LibreOffice Writer"
    assert _name("libre office calc") == "LibreOffice Calc"
    assert _name("Space Bizarre") == "Spaced Bazaar"
    assert _name("spaced bazar") == "Spaced Bazaar"
    assert _name("cloud") == "Claude"
    assert _name("claude") == "Claude"
    assert _name("OBS") == "OBS Studio"
    assert _name("obs studio") == "OBS Studio"
    assert _name("brutal chess") == "Brutal Chess"
    assert _name("brave") == "Brave"


def test_no_match():
    for query in ("", "a", "the weather today", "images of a pony", "a new document", "xyzzy"):
        assert match_app(query, APPS) is None, query


def test_phonetic_key():
    assert phonetic_key("gimp") == phonetic_key("gamp")
    assert phonetic_key("Claude") == phonetic_key("cloud")
    assert phonetic_key("bizarre") == phonetic_key("bazaar")


def test_clean_spoken_app_names_from_voxatest_report():
    cases = {
        "the file manager": "file browser",
        "terminal window": "terminal",
        "my email client quickly": "email client",
        "a new document editor instance": "LibreOffice Writer",
        "Photoshop right now": "Photoshop",
        "the Notepad app": "text editor",
        "my nonexistent app called FooBar": "FooBar",
        "the media player for playback": "media player",
    }
    for spoken, expected in cases.items():
        assert clean_spoken_app_name(spoken) == expected


def test_build_aliases_gimp():
    gimp = next(app for app in APPS if app.name == "GNU Image Manipulation Program")
    assert gimp.aliases == ("gimp",)
    assert build_aliases("GNU Image Manipulation Program", "org.gimp.GIMP.desktop", {"Exec": "gimp-3.0 %U"}) == ("gimp",)


MEDIA_DUMP = """@@@/usr/share/applications/org.videolan.vlc.desktop
[Desktop Entry]
Type=Application
Name=VLC media player
@@@/usr/share/applications/org.mozilla.firefox.desktop
[Desktop Entry]
Type=Application
Name=Firefox
@@@/usr/share/applications/io.github.crhy.SpacedMonitor.desktop
[Desktop Entry]
Type=Application
Name=Spaced Monitor
"""

MEDIA_APPS = parse_desktop_dump(MEDIA_DUMP)


def _media_name(query: str) -> str | None:
    app = match_app(query, MEDIA_APPS)
    return app.name if app else None


def test_fuzzy_match_misheard_app_names():
    assert _media_name("VLT") == "VLC media player"
    assert _media_name("firebox") == "Firefox"
    assert _media_name("space to monitor") == "Spaced Monitor"
    assert _media_name("vlc") == "VLC media player"
    assert _media_name("firefox") == "Firefox"
    # No installed app is close enough: say so plainly rather than guessing.
    assert _media_name("off him") is None


def test_the_list_is_read_from_the_files_as_they_are_now(tmp_path, monkeypatch) -> None:
    from voxa.apps import list_apps

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / ".local/share/applications"
    folder.mkdir(parents=True)
    (folder / "a zebra: app.desktop").write_bytes(
        b"[Desktop Entry]\nType=Application\nName=Zebra Painter\nName[de]=Zebramaler\nGenericName = Stripes\nComment=caf\xe9\nExec=zebra-9 %U\n[Desktop Action new]\nName=New Zebra\n")
    (folder / "hidden.desktop").write_text("[Desktop Entry]\nType=Application\nName=Zebra Settings\nNoDisplay=true\n")
    (folder / "gone.desktop").symlink_to(tmp_path / "nowhere")
    found = [app for app in list_apps() if "ebra" in app.name]
    assert [(app.name, app.path) for app in found] == [("Zebra Painter", str(folder / "a zebra: app.desktop"))]
    assert {"stripes", "zebra", "painter"} <= set(found[0].aliases)
    (folder / "later.desktop").write_text("[Desktop Entry]\nType=Application\nName=Zebra Later\n")
    assert "Zebra Later" in [app.name for app in list_apps()]


NAMES = ("Spaced Monitor", "Htop", "OpenShot", "Mintstick", "Strata (pi)", "Dolphin", "Devuan")


def _fix(text: str) -> str:
    return correct_names(text, NAMES)


def test_correct_names_fuzzy():
    assert _fix("splace monitor") == "Spaced Monitor"
    assert _fix("opendolphin again") == "open Dolphin again"


def test_correct_names_leaves_good_text_alone():
    assert _fix("open Spaced Monitor") == "open Spaced Monitor"
    assert _fix("open Htop to see the processes") == "open Htop to see the processes"
    assert _fix("set an alarm for ten minutes") == "set an alarm for ten minutes"
    assert _fix("start dictating to Pluma") == "start dictating to Pluma"
    assert _fix("who played the doctor on Doctor Who") == "who played the doctor on Doctor Who"
    assert _fix("moved to number 42 Devuan Street on the fourth") == "moved to number 42 Devuan Street on the fourth"
