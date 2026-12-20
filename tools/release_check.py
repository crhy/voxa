#!/usr/bin/env python3
"""Single source of truth for Voxa's release metadata.

``voxa.APP_VERSION`` (voxa/__init__.py) is the one place the version is written.
Everything else is derived from it or must agree with it:

* pyproject.toml declares the version as dynamic, read from ``voxa.__init__.APP_VERSION``
* the About dialog imports ``APP_VERSION``
* the newest ``<release>`` in the AppStream metainfo must equal it
* a release tag must be ``v<APP_VERSION>``
* CHANGELOG.md must carry a ``## <APP_VERSION>`` entry (vrel18, #180: the
  changelog is enforced at tagging, and Unreleased stays a single section)
* the Flatpak bundles are named ``Voxa-<version>-<arch>.flatpak`` and
  ``VoxaTest-<version>-<arch>.flatpak`` (vrep0r: VoxaTest ships beside Voxa)

Standard library only, so it runs anywhere CI does before anything is installed:

    python tools/release_check.py                    # validate everything
    python tools/release_check.py --tag v0.1.2       # also validate a release tag
    python tools/release_check.py --print artifact   # print the Voxa bundle file name
    python tools/release_check.py --print voxatest-artifact  # the VoxaTest bundle name
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCH = "x86_64"
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z][0-9A-Za-z.]*)?$")


def app_version(root: Path = ROOT) -> str:
    """The version declared in voxa/__init__.py, read without importing the package."""
    text = (root / "voxa" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^APP_VERSION\s*=\s*"([^"]+)"[ \t]*(?:#.*)?$', text, re.MULTILINE)
    if match is None:
        raise ValueError("voxa/__init__.py does not define APP_VERSION = \"x.y.z\"")
    return match.group(1)


def metainfo_latest_release(root: Path = ROOT) -> str | None:
    """The version of the first <release> in the AppStream metainfo (newest first)."""
    tree = ET.parse(root / "io.github.crhy.voxa.metainfo.xml")
    release = tree.getroot().find("./releases/release")
    return release.attrib.get("version") if release is not None else None


def artifact_name(version: str, arch: str = DEFAULT_ARCH) -> str:
    """The versioned Flatpak bundle file name, e.g. Voxa-0.6.0-x86_64.flatpak."""
    return f"Voxa-{version}-{arch}.flatpak"


def voxatest_artifact_name(version: str, arch: str = DEFAULT_ARCH) -> str:
    """The VoxaTest bundle file name, e.g. VoxaTest-0.6.0-x86_64.flatpak (vrep0r)."""
    return f"VoxaTest-{version}-{arch}.flatpak"


def check(root: Path = ROOT, tag: str | None = None) -> list[str]:
    """Return a list of human-readable problems; empty means the metadata is consistent."""
    problems: list[str] = []
    try:
        version = app_version(root)
    except (OSError, ValueError) as exc:
        return [str(exc)]
    if not _VERSION_RE.match(version):
        problems.append(
            f"APP_VERSION {version!r} is not a valid x.y.z version (a -prerelease suffix such as -rc1 is allowed)"
        )

    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject.get("project", {})
    if "version" in project:
        problems.append(
            "pyproject.toml has a static [project] version; declare it dynamic and read "
            "voxa.APP_VERSION instead so there is only one place to edit"
        )
    else:
        if "version" not in project.get("dynamic", []):
            problems.append('pyproject.toml must list "version" in [project] dynamic')
        attr = pyproject.get("tool", {}).get("setuptools", {}).get("dynamic", {}).get("version", {})
        if attr.get("attr") != "voxa.__init__.APP_VERSION":
            problems.append(
                '[tool.setuptools.dynamic] version must be '
                '{attr = "voxa.__init__.APP_VERSION"}'
            )

    latest = metainfo_latest_release(root)
    if latest != version:
        problems.append(f"AppStream metainfo's newest release is {latest!r} but APP_VERSION is {version!r}")

    # vrel18 (#180): tagging a version the changelog does not describe is refused.
    # The entry may carry a date after the version, as every released section does.
    changelog = root / "CHANGELOG.md"
    if not changelog.is_file():
        problems.append("CHANGELOG.md is missing; a release needs a '## <version>' entry in it")
    elif not any(
        re.match(rf"^##\s+{re.escape(version)}(?:\s|$)", line)
        for line in changelog.read_text(encoding="utf-8").splitlines()
    ):
        problems.append(
            f"CHANGELOG.md has no '## {version}' entry; rename the Unreleased section to "
            "the release version before tagging"
        )

    # vrep0r: the VoxaTest bundle ships beside Voxa's on every release tag, so its
    # build inputs must exist and carry the app id the install button installs.
    if not (root / "io.github.crhy.voxatest.yml").is_file():
        problems.append("io.github.crhy.voxatest.yml is missing; CI builds the VoxaTest bundle from it")
    voxatest_metainfo = root / "io.github.crhy.voxatest.metainfo.xml"
    if not voxatest_metainfo.is_file():
        problems.append("io.github.crhy.voxatest.metainfo.xml is missing")
    else:
        voxatest_id = ET.parse(voxatest_metainfo).getroot().findtext("id")
        if voxatest_id != "io.github.crhy.voxatest":
            problems.append(
                f"io.github.crhy.voxatest.metainfo.xml declares id {voxatest_id!r}, expected 'io.github.crhy.voxatest'"
            )

    if tag is not None and tag != f"v{version}":
        problems.append(f"release tag {tag!r} does not match APP_VERSION (expected v{version})")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", help="a git tag (such as v0.1.2) that must match the version")
    parser.add_argument("--arch", default=DEFAULT_ARCH)
    parser.add_argument(
        "--print",
        dest="show",
        choices=("version", "artifact", "voxatest-artifact"),
        help="print a value and exit",
    )
    args = parser.parse_args(argv)

    problems = check(tag=args.tag)
    if problems:
        for problem in problems:
            print(f"release metadata: {problem}", file=sys.stderr)
        return 1
    if args.show == "version":
        print(app_version())
    elif args.show == "artifact":
        print(artifact_name(app_version(), args.arch))
    elif args.show == "voxatest-artifact":
        print(voxatest_artifact_name(app_version(), args.arch))
    else:
        print(
            f"release metadata OK: version {app_version()}, bundles {artifact_name(app_version(), args.arch)} "
            f"and {voxatest_artifact_name(app_version(), args.arch)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
