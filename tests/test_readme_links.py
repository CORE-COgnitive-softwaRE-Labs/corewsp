"""Every relative link and image in README.md and docs/*.md points to a file that exists."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
# Figure 1 is produced by `corewsp reproduce figure1` and copied into docs/assets/ by the maintainer.
FIGURE1 = {"docs/assets/figure1-light.png", "docs/assets/figure1-dark.png"}

_MD_LINK = re.compile(r"\]\(\s*<?([^)\s>]+)")      # the target of every [text](target), also nested badges
_HTML_ATTR = re.compile(r"\b(?:src|href|srcset)\s*=\s*\"([^\"]+)\"")
_FENCE = re.compile(r"^(```|~~~).*?^\1", re.DOTALL | re.MULTILINE)
_CODE = re.compile(r"`[^`\n]*`")


def _targets(text):
    text = _CODE.sub("", _FENCE.sub("", text))
    for m in _MD_LINK.finditer(text):
        yield m.group(1)
    for m in _HTML_ATTR.finditer(text):
        for part in m.group(1).split(","):            # srcset: "a.png 1x, b.png 2x"
            yield part.strip().split()[0]


def _relative(target):
    return not (re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith(("#", "//")))


def _cases():
    for doc in DOCS:
        for t in _targets(doc.read_text(encoding="utf-8")):
            if _relative(t):
                yield pytest.param(doc, t, id=f"{doc.relative_to(ROOT)}->{t}")


@pytest.mark.parametrize("doc,target", list(_cases()))
def test_relative_link_exists(doc, target):
    path = (doc.parent / target.split("#")[0].split("?")[0]).resolve()
    rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    if rel in FIGURE1 and not path.exists():
        pytest.skip(f"{rel} missing: run `corewsp reproduce figure1` and copy results/figure1*.png to docs/assets/")
    assert path.exists(), f"{doc.relative_to(ROOT)} links to {target}, which does not exist"


def test_link_scan_finds_the_readme_assets():
    found = set(_targets((ROOT / "README.md").read_text(encoding="utf-8")))
    assert {"docs/assets/churn-circuit-light.svg", "docs/assets/demo.svg", "LICENSE", "LICENSE-DATA",
            "docs/contract.md"} <= found
