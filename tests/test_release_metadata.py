from __future__ import annotations

import re
import struct
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

from tools import release_check
from voxa import APP_VERSION, LICENSE_SUMMARY

ROOT = Path(__file__).resolve().parents[1]


def test_release_versions_match() -> None:
    """One source of truth: APP_VERSION. pyproject derives it; AppStream must agree."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    metainfo = ET.parse(ROOT / "io.github.crhy.voxa.metainfo.xml").getroot()
    release = metainfo.find("./releases/release")

    assert "version" not in project["project"]
    assert "version" in project["project"]["dynamic"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "voxa.__init__.APP_VERSION"
    }
    assert release is not None
    assert release.attrib["version"] == APP_VERSION
    assert release_check.app_version() == APP_VERSION


def test_release_checker_accepts_the_repository_as_it_is() -> None:
    assert release_check.check() == []
    assert release_check.check(tag=f"v{APP_VERSION}") == []


def test_release_checker_rejects_a_mismatched_tag_and_a_stale_metainfo(tmp_path) -> None:
    assert any("does not match" in problem for problem in release_check.check(tag="v99.0.0"))

    # A copy of the repository files with an out-of-date AppStream release.
    (tmp_path / "voxa").mkdir()
    (tmp_path / "voxa" / "__init__.py").write_text('APP_VERSION = "2.0.0"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "io.github.crhy.voxa.metainfo.xml").write_text(
        (ROOT / "io.github.crhy.voxa.metainfo.xml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert any("AppStream" in problem for problem in release_check.check(tmp_path))


def test_release_checker_flags_a_static_pyproject_version(tmp_path) -> None:
    (tmp_path / "voxa").mkdir()
    (tmp_path / "voxa" / "__init__.py").write_text('APP_VERSION = "0.1.1"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "voxa"\nversion = "0.1.1"\n', encoding="utf-8")
    (tmp_path / "io.github.crhy.voxa.metainfo.xml").write_text(
        (ROOT / "io.github.crhy.voxa.metainfo.xml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert any("static" in problem for problem in release_check.check(tmp_path))


def test_release_artifact_name_carries_the_version_and_architecture() -> None:
    assert release_check.artifact_name("0.6.0") == "Voxa-0.6.0-x86_64.flatpak"
    assert release_check.artifact_name("1.2.3", "aarch64") == "Voxa-1.2.3-aarch64.flatpak"


def test_ci_uses_versioned_bundles_and_the_voxa_repository() -> None:
    workflow = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")

    # The bundle name is derived from APP_VERSION (issue #1), never a fixed "Voxa.flatpak".
    assert "Voxa.flatpak" not in workflow
    assert "tools/release_check.py" in workflow
    assert "needs.test.outputs.artifact" in workflow
    # The update URL must not point at another project (issue #7 section 22).
    assert "spacedbazaar" not in workflow
    assert "https://crhy.github.io/voxa/flatpak-repo/" in workflow


def test_ci_validates_metadata_and_runs_the_ui_tests() -> None:
    workflow = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    for expected in ("appstreamcli validate", "desktop-file-validate", "xvfb-run", "tests/test_ui_*.py"):
        assert expected in workflow


def test_ci_compiles_and_lints_voxatest() -> None:
    workflow = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")

    assert "compileall -q voxa voxatest voxa.py" in workflow
    assert "ruff check voxa voxatest tests voxa.py" in workflow


def test_package_exposes_voxatest_and_includes_its_cases() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert project["project"]["scripts"]["voxatest"] == "voxatest.__main__:main"
    assert project["tool"]["setuptools"]["package-data"]["voxatest"] == ["data/*.json", "data/samples/*"]


def test_license_metadata_matches_license_file() -> None:
    for app in ("voxa", "voxatest"):
        metainfo = ET.parse(ROOT / f"io.github.crhy.{app}.metainfo.xml").getroot()
        assert metainfo.findtext("project_license") == "LicenseRef-rhY-1.0 OR GPL-3.0-or-later"
        manifest = (ROOT / f"io.github.crhy.{app}.yml").read_text(encoding="utf-8")
        assert f"-t /app/share/licenses/io.github.crhy.{app} LICENSE THIRD-PARTY-NOTICES.md" in manifest
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("rhY License 1.0\n")
    assert "GNU General Public" in license_text


def test_the_about_windows_name_the_license() -> None:
    assert LICENSE_SUMMARY.startswith((ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()[0])
    for app in ("voxa", "voxatest"):
        source = (ROOT / app / "application.py").read_text(encoding="utf-8")
        assert "license=LICENSE_SUMMARY" in source and "MIT_X11" not in source


def test_every_bundled_part_keeps_its_notice() -> None:
    """The parts of other projects that travel with Voxa are named with their own license."""
    notices = (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
    for part in ("DTLN-aec", "Smart Turn", "Kokoro", "espeak-ng", "aria2", "llama.cpp", "phonemizer", "edge-tts",
                 "NVIDIA"):
        assert part in notices, part
    assert (ROOT / "voxa/data/dtln/LICENSE.DTLN-aec.txt").is_file()


def test_voxa_declares_itself_the_successor_of_voice2textai() -> None:
    """Flatpak only migrates the old app's data when both files declare the rename."""
    desktop = (ROOT / "io.github.crhy.voxa.desktop").read_text(encoding="utf-8")
    assert "X-Flatpak-RenamedFrom=io.github.crhy.voice2textai.desktop;" in desktop

    metainfo = ET.parse(ROOT / "io.github.crhy.voxa.metainfo.xml").getroot()
    replaced = [element.text for element in metainfo.findall("./replaces/id")]
    assert replaced == ["io.github.crhy.voice2textai"]
    assert metainfo.find("./launchable") is not None
    assert metainfo.find("./replaces") is not None


def test_flatpak_manifest_copies_the_package_recursively() -> None:
    manifest = (ROOT / "io.github.crhy.voxa.yml").read_text(encoding="utf-8")

    # A bare voxa/*.py glob would drop subpackages such as voxa/ui/ from the
    # Flatpak payload and crash the app on import.
    assert "voxa/*.py" not in manifest
    assert "cp -r voxa /app/lib/voxa/" in manifest
    assert "__pycache__" in manifest


def test_flatpak_manifest_and_launcher_agree() -> None:
    manifest = (ROOT / "io.github.crhy.voxa.yml").read_text(encoding="utf-8")
    launcher = (ROOT / "packaging/flatpak/voxa").read_text(encoding="utf-8")

    command = re.search(r"^command:\s*(\S+)", manifest, re.MULTILINE)
    assert command is not None
    assert command.group(1) == "voxa"
    assert "/app/lib/voxa/voxa.py" in launcher


def test_cuda_payload_stays_below_ostree_safety_limit() -> None:
    manifest = (ROOT / "io.github.crhy.voxa.yml").read_text(encoding="utf-8")

    # CUDA 12.8's libcublasLt shared object exceeds OSTree's hard 512 MiB
    # decompressed-object limit and produces a bundle that current Flatpak
    # cannot import.  CUDA 12.6.4.1 provides the same libcublas.so.12 ABI and
    # its largest installed shared object is 491,106,832 bytes.
    assert "libcublas-linux-x86_64-12.6.4.1-archive.tar.xz" in manifest
    assert "libcublasLt.so.12.6.4.1" in manifest
    assert "libcublas-linux-x86_64-12.8" not in manifest


def test_flatpak_uses_supported_runtime_and_python_wheels() -> None:
    manifest = (ROOT / "io.github.crhy.voxa.yml").read_text(encoding="utf-8")
    requirements = (ROOT / "python3-requirements-flatpak.json").read_text(
        encoding="utf-8"
    )

    assert "runtime-version: '50'" in manifest
    assert "cp313" in requirements
    assert "cp312" not in requirements


def test_application_icon_pack_is_complete() -> None:
    master = ROOT / "icons" / "io.github.crhy.voxa-1024.png"
    assert master.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    for size in (16, 24, 32, 48, 64, 128, 256, 512):
        icon = ROOT / "icons" / "hicolor" / f"{size}x{size}" / "apps" / (
            "io.github.crhy.voxa.png"
        )
        data = icon.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", data[16:24]) == (size, size)

    exported = ROOT / "icons" / "io.github.crhy.voxa.png"
    assert exported.read_bytes() == (
        ROOT / "icons" / "io.github.crhy.voxa-256.png"
    ).read_bytes()


def test_ci_publishes_the_update_repository_to_pages_on_release_tags() -> None:
    import yaml

    workflow = yaml.safe_load((ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8"))
    pages = workflow["jobs"]["pages"]
    # never on ordinary pushes, never on pre-release tags (a "-" in the tag name)
    assert pages["if"] == "startsWith(github.ref, 'refs/tags/v') && !contains(github.ref_name, '-')"
    assert pages["permissions"] == {"pages": "write", "id-token": "write"}
    text = (ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8")
    assert "actions/deploy-pages" in text and "site/flatpak-repo" in text and "voxa.flatpakrepo" in text
    assert "https://crhy.github.io/voxa/flatpak-repo/" in text


def test_prerelease_tags_ship_a_bundle_without_touching_the_update_channel() -> None:
    import yaml

    workflow = (ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8")
    jobs = yaml.safe_load(workflow)["jobs"]
    skip = "!contains(github.ref_name, '-')"
    # A tag with a "-" (v0.1.13-rc1) builds and releases, but the Flatpak update
    # repository is never prepared or published for it.
    assert skip in jobs["pages"]["if"]
    update_steps = [
        step for step in jobs["flatpak"]["steps"]
        if step.get("name") in ("Prepare the update repository", "Upload the update repository")
    ]
    assert len(update_steps) == 2
    assert all(skip in step["if"] for step in update_steps)
    # The release is marked a pre-release and never latest, and carries the bundle
    # with its sha256; it still waits for pages when pages ran, and is skipped
    # when an upstream job failed.
    release = jobs["release"]
    gh_release = next(step for step in release["steps"] if step.get("uses", "").startswith("softprops/"))
    assert gh_release["with"]["prerelease"] == "${{ contains(github.ref_name, '-') }}"
    assert gh_release["with"]["make_latest"] == "${{ !contains(github.ref_name, '-') }}"
    assert "needs.pages.result == 'skipped'" in release["if"]
    assert "sha256sum" in workflow


def test_publication_waits_for_gtk_tests_and_update_repository():
    import yaml

    workflow = yaml.safe_load((ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    assert {"test", "gtk-tests", "flatpak"} <= set(jobs["pages"]["needs"])
    assert {"test", "gtk-tests", "flatpak", "pages"} <= set(jobs["release"]["needs"])


def _release_tree(tmp_path) -> None:
    """A copy of the repository's release inputs with the version the app ships."""
    (tmp_path / "voxa").mkdir()
    (tmp_path / "voxa" / "__init__.py").write_text(f'APP_VERSION = "{APP_VERSION}"\n', encoding="utf-8")
    for name in ("pyproject.toml", "io.github.crhy.voxa.metainfo.xml", "io.github.crhy.voxatest.yml", "io.github.crhy.voxatest.metainfo.xml"):
        (tmp_path / name).write_text((ROOT / name).read_text(encoding="utf-8"), encoding="utf-8")


def test_release_checker_requires_a_changelog_entry_for_the_app_version(tmp_path) -> None:
    """vrel18 (#180): tagging a version the changelog does not describe is refused."""
    _release_tree(tmp_path)

    # No changelog at all.
    assert any("CHANGELOG" in problem for problem in release_check.check(tmp_path))

    # A changelog whose entries are Unreleased or belong to other versions.
    (tmp_path / "CHANGELOG.md").write_text("# Voxa changelog\n\n## Unreleased\n\n## 0.1.8 — 2026-10-26\n", encoding="utf-8")
    assert any("CHANGELOG" in problem for problem in release_check.check(tmp_path))

    # The entry this repository is at; a date after the version is what every
    # released section carries and stays acceptable.
    (tmp_path / "CHANGELOG.md").write_text(
        f"# Voxa changelog\n\n## Unreleased\n\n## {APP_VERSION} — 2026-12-18 (pre-release)\n", encoding="utf-8"
    )
    assert release_check.check(tmp_path) == []


def test_runtime_dependencies_are_single_sourced_and_the_flatpak_list_tracks_them() -> None:
    """vrel18 (#179): pyproject.toml is the one place the runtime dependencies are
    written; packaging/flatpak/requirements.txt is generated from it and may only
    add its own exact pins (flatpak-pip-generator's transitive pins)."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = set(project["project"]["dependencies"])
    assert dependencies, "pyproject.toml must carry the runtime dependencies"

    flatpak_text = (ROOT / "packaging" / "flatpak" / "requirements.txt").read_text(encoding="utf-8")
    flatpak_specs = {line.strip() for line in flatpak_text.splitlines() if line.strip() and not line.lstrip().startswith("#")}

    missing = dependencies - flatpak_specs
    assert not missing, (
        "packaging/flatpak/requirements.txt drifted from pyproject.toml; missing: "
        f"{sorted(missing)} — regenerate the Flatpak list from pyproject.toml"
    )
    # Anything the Flatpak list carries beyond pyproject must be an exact pin,
    # never a range-only dependency that would ship only inside the Flatpak.
    unpinned = {spec for spec in flatpak_specs - dependencies if "==" not in spec}
    assert not unpinned, (
        "packaging/flatpak/requirements.txt carries entries pyproject.toml does not "
        f"declare and that are not exact pins: {sorted(unpinned)}"
    )


def test_requirements_txt_is_a_pointer_to_pyproject() -> None:
    """vrel18 (#179): the pins live in pyproject.toml only; requirements.txt
    installs the project itself so `pip install -r requirements.txt` and
    `pip install .` get the same list."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    entries = {line.strip() for line in lines.splitlines() if line.strip() and not line.lstrip().startswith("#")}
    assert entries == {"-e ."}, f"requirements.txt must stay a pointer to pyproject.toml, found: {sorted(entries)}"


def test_ci_actions_are_sha_pinned_and_dependabot_watches_them() -> None:
    """issue #181: a mutable tag can move under the workflow between runs; the SHA is
    the audit trail, and dependabot is what keeps the pins current."""
    import yaml

    workflow = yaml.safe_load((ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8"))
    uses = [step["uses"] for job in workflow["jobs"].values() for step in job["steps"] if "uses" in step]
    assert uses
    pinned = re.compile(r"^\S+@[0-9a-f]{40}$")
    for use in uses:
        assert pinned.match(use), f"action is not SHA-pinned: {use}"

    dependabot = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    assert "github-actions" in [update["package-ecosystem"] for update in dependabot["updates"]]


def test_every_ci_job_has_a_timeout_and_both_fedora_containers_are_pinned() -> None:
    """issue #181: a hung suite must not hold a runner forever, and both Fedora jobs
    run the same pinned image (fedora:latest drifted)."""
    import yaml

    jobs = yaml.safe_load((ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8"))["jobs"]
    for name, job in jobs.items():
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int) and timeout > 0, f"job {name} has no timeout-minutes"
    assert jobs["test"]["container"]["image"] == "fedora:44"
    assert jobs["gtk-tests"]["container"]["image"] == jobs["test"]["container"]["image"]


def test_ci_runs_pytest_under_a_timeout_and_excludes_the_network_test() -> None:
    """issue #181: the suite has hung before, so pytest-timeout fails one hung test
    before the job timeout kills the run; the default CI run never reaches the live
    web, and the live test stays runnable on demand with -m network."""
    workflow = (ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8")
    assert "--timeout=" in workflow
    assert '-m "not network"' in workflow
    assert "pytest-timeout" in (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    markers = project["tool"]["pytest"]["ini_options"]["markers"]
    assert any(marker.startswith("network:") for marker in markers)

    websearch_tests = (ROOT / "tests" / "test_websearch.py").read_text(encoding="utf-8")
    assert "@pytest.mark.network" in websearch_tests


def test_the_github_release_is_created_as_a_draft() -> None:
    """issue #181: CI builds the release but a person publishes it once the attachments
    are checked; publishing at once ships unreviewed bundles."""
    import yaml

    workflow = yaml.safe_load((ROOT / ".github" / "workflows/build.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["release"]["steps"]
    gh_release = next(step for step in steps if step.get("uses", "").startswith("softprops/"))
    assert gh_release["with"]["draft"] is True
