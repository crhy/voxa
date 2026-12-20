"""vrel20 (crhy/voxa#182): the session-wide hermetic home keeps every write off the real one.

tests/conftest.py redirects HOME and the XDG base directories to a throwaway dir at import time -
before pytest imports the test modules - so no test, and no thread a window build starts, can read
or write the developer's real ~/.config, ~/.local/share or ~/factbase (the vd03b/vd03c incidents).
These tests pin that redirect down: under a test session Voxa's home-relative resolvers must land
inside the session temp dir, and triggering the mkdir-on-read path (voxa.engine.models_dir) must
create the directory there - asserted by listing the temp dir - and nowhere under the real home.
"""

from __future__ import annotations

import os
from pathlib import Path

from conftest import _REAL_HOME, _TEST_HOME  # noqa: E402

from voxa import engine  # noqa: E402
from voxa.ui import avatars  # noqa: E402


def test_session_home_is_the_hermetic_temp_dir():
    # The redirect is in effect for the whole session: HOME is the throwaway dir, not the
    # developer's real home. If conftest ever stops redirecting, this fails.
    assert os.environ["HOME"] == _TEST_HOME
    assert Path(_TEST_HOME).is_dir()
    if _REAL_HOME is not None:
        assert os.environ["HOME"] != _REAL_HOME


def test_xdg_base_dirs_point_inside_the_hermetic_home():
    # The session redirect points the XDG base dirs at the throwaway home. XDG_STATE_HOME is
    # re-pointed to a per-test temp dir by conftest's autouse _hermetic_state_dir fixture (also a
    # temp dir, so still hermetic), so the three below are the session redirect's direct effect.
    for name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        value = os.environ[name]
        assert value.startswith(_TEST_HOME + os.sep), f"{name} escaped the hermetic home: {value}"


def test_home_relative_resolvers_land_in_the_hermetic_home():
    # engine.models_dir() mkdirs on read (the named offender) and avatar_directory() resolves
    # XDG data home: both must point inside the session temp dir. Triggering models_dir creates
    # the directory there - asserted by listing the temp dir - so the write is provably hermetic.
    models = engine.models_dir()
    assert models.is_dir(), "models_dir() did not create its directory"
    assert str(models).startswith(_TEST_HOME + os.sep)
    assert str(avatars.avatar_directory()).startswith(_TEST_HOME + os.sep)

    # The temp-dir listing: the mkdir-on-read write landed under the hermetic home, not the real one.
    hermetic_models = Path(_TEST_HOME) / "data" / "voxa" / "models"
    assert hermetic_models.is_dir(), f"expected the models dir under {hermetic_models}"
    assert (Path(_TEST_HOME) / "data" / "voxa").is_dir()

    if _REAL_HOME is not None:
        # Nothing the resolvers touch may resolve back into the real home.
        real = Path(_REAL_HOME)
        for path in (models, avatars.avatar_directory()):
            assert not path.is_relative_to(real), f"{path} resolved under the real home {_REAL_HOME}"