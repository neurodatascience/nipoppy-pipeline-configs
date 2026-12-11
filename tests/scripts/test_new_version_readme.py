"""Tests for scripts/new_version_readme.py."""

import importlib.util
from pathlib import Path

import pytest

DPATH_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "new_version_readme", DPATH_ROOT / "scripts" / "new_version_readme.py"
)
new_version_readme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(new_version_readme)

PR_URL = "https://github.com/org/configs/pull/12"
README = """\
# tool 1.0

Nipoppy configuration files for the `tool` 1.0 processing pipeline, not 1.0.1.

- **Issue with the pipeline itself**: report it to the upstream [Tool project](x).

## Changelog

Only the configuration files.

### [v2](https://doi.org/10.5281/zenodo.2)

- Fix the invocation ([#5](https://github.com/org/configs/pull/5)).

### v1

- Add Tool 1.0 ([#3](https://github.com/org/configs/pull/3)).

## Notes

Keep this.
"""


def test_adapt_readme():
    readme = new_version_readme.adapt_readme(README, "tool-1.1", PR_URL)

    assert readme == """\
# tool 1.1

Nipoppy configuration files for the `tool` 1.1 processing pipeline, not 1.0.1.

- **Issue with the pipeline itself**: report it to the upstream [Tool project](x).

## Changelog

Only the configuration files.

### v1

- Add Tool 1.1 ([#12](https://github.com/org/configs/pull/12)).

## Notes

Keep this.
"""
    assert new_version_readme.adapt_readme(readme, "tool-1.1", PR_URL) == readme


def test_adapt_readme_without_upstream_name():
    readme = new_version_readme.adapt_readme(
        "# tool 1.0\n\n## Changelog\n\n### v1\n\n- Add.\n", "tool-2.0", PR_URL
    )

    assert readme.endswith(f"### v1\n\n- Add tool 2.0 ([#12]({PR_URL})).\n")


@pytest.mark.parametrize(
    "readme,dirname,pr_url,match",
    [
        ("# other 1.0\n\n## Changelog\n", "tool-1.1", PR_URL, "title"),
        ("# tool 1.0\n", "tool-1.1", PR_URL, "no '## Changelog'"),
        ("# tool 1.0\n\n## Changelog\n", "tool-1.1", "https://x/1", "pull request"),
    ],
)
def test_adapt_readme_invalid(readme, dirname, pr_url, match):
    with pytest.raises(ValueError, match=match):
        new_version_readme.adapt_readme(readme, dirname, pr_url)


def test_main(tmp_path, capsys):
    good = tmp_path / "tool-1.1"
    good.mkdir()
    (good / "README.md").write_text(README)
    missing = tmp_path / "tool-1.2"
    missing.mkdir()

    status = new_version_readme.main([str(good), str(missing), "--pr-url", PR_URL])

    assert status == 1
    assert "# tool 1.1" in (good / "README.md").read_text()
    assert "tool-1.2/README.md" in capsys.readouterr().err
