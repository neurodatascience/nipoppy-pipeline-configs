"""Adapt the README copied from the previous version of a pipeline to a new version.

The version in the title and introduction becomes the one of the pipeline
directory, and the changelog restarts at v1 with an entry for the pull request
that adds the pipeline. A README whose changelog already links the pull request
is left unchanged.
"""

import argparse
import re
import sys
from pathlib import Path

FNAME_README = "README.md"
CHANGELOG_HEADING = "## Changelog"
# e.g. "# qsiprep 1.0.2"
TITLE = re.compile(r"# (?P<name>\S+) (?P<version>\S+)\s*$")
# e.g. "report it to the upstream [QSIPrep project](...)"
UPSTREAM_NAME = re.compile(r"upstream \[(?P<name>[^\]]+) project\]")
PULL_URL = re.compile(r"/pull/(?P<number>\d+)$")


def adapt_readme(readme: str, dirname: str, pr_url: str) -> str:
    """Return ``readme`` adapted to the pipeline in directory ``dirname``.

    Raises ValueError if the title isn't "# NAME VERSION" with a NAME that
    starts ``dirname``, or if there is no changelog section.
    """
    if pr_url in readme:
        return readme
    lines = readme.splitlines()
    match = TITLE.match(lines[0]) if lines else None
    if match is None or not dirname.startswith(f"{match['name']}-"):
        raise ValueError(f"The README title isn't '# NAME VERSION' for {dirname}.")
    old_version = match["version"]
    new_version = dirname[len(match["name"]) + 1 :]
    if CHANGELOG_HEADING not in lines:
        raise ValueError(f"The README has no '{CHANGELOG_HEADING}' section.")
    pr_number = PULL_URL.search(pr_url)
    if pr_number is None:
        raise ValueError(f"{pr_url} isn't a pull request URL.")

    start = lines.index(CHANGELOG_HEADING)
    old_version_pattern = re.compile(rf"(?<![\w.]){re.escape(old_version)}(?![\w.])")
    intro = [old_version_pattern.sub(new_version, line) for line in lines[:start]]
    # the changelog's own introduction, before its first version
    changelog = [CHANGELOG_HEADING]
    end = len(lines)
    in_versions = False
    for i, line in enumerate(lines[start + 1 :], start + 1):
        if line.startswith("## "):
            end = i
            break
        if line.startswith("### "):
            in_versions = True
        if not in_versions:
            changelog.append(line)
    while changelog[-1].strip() == "":
        changelog.pop()

    upstream = UPSTREAM_NAME.search(readme)
    display_name = upstream["name"] if upstream else match["name"]
    entry = f"- Add {display_name} {new_version} ([#{pr_number['number']}]({pr_url}))."
    rest = lines[end:]
    new_lines = [*intro, *changelog, "", "### v1", "", entry]
    if rest:
        new_lines += ["", *rest]
    return "\n".join(new_lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Adapt the README of each pipeline directory given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pipeline_dirs",
        nargs="+",
        type=Path,
        help="New pipeline directories, e.g. pipelines/processing/qsiprep-1.0.3.",
    )
    parser.add_argument(
        "--pr-url",
        required=True,
        help="URL of the pull request that adds the pipelines.",
    )
    args = parser.parse_args(argv)
    status = 0
    for dpath in args.pipeline_dirs:
        fpath = dpath / FNAME_README
        try:
            readme = fpath.read_text()
            new_readme = adapt_readme(readme, dpath.name, args.pr_url)
        except (OSError, ValueError) as error:
            print(f"{fpath}: {error}", file=sys.stderr)
            status = 1
            continue
        if new_readme != readme:
            fpath.write_text(new_readme)
            print(f"Updated {fpath}.")
    return status


if __name__ == "__main__":
    sys.exit(main())
