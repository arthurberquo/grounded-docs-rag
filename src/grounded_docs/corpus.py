"""Load the vendored Delta Lake docs and split each page into headed sections."""

import re
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "delta-docs"

_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_TITLE = re.compile(r"^title:\s*(.+)$", re.MULTILINE)
_IMPORT = re.compile(r"^import .+$", re.MULTILINE)
_LAYOUT_TAG = re.compile(r"</?(?:Tabs|TabItem|Aside|Image|Card|CardGrid|LinkCard)\b[^>]*>")
_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")


@dataclass(frozen=True)
class Section:
    page: str
    title: str
    heading: str
    text: str


def clean_mdx(raw: str) -> tuple[str, str]:
    """Return (title, body) without frontmatter, imports or layout tags."""
    title = ""
    if match := _FRONTMATTER.match(raw):
        if title_match := _TITLE.search(match.group(1)):
            title = title_match.group(1).strip().strip("\"'")
        raw = raw[match.end() :]
    body = _LAYOUT_TAG.sub("", _IMPORT.sub("", raw))
    return title, re.sub(r"\n\s*\n+", "\n\n", body).strip()


def split_sections(page: str, title: str, body: str) -> list[Section]:
    """Split on markdown headings, ignoring '#' comment lines inside code fences."""
    sections: list[Section] = []
    heading, lines, in_code = title, [], False

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append(Section(page, title, heading, text))

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            heading, lines = match.group(2).strip(), []
        else:
            lines.append(line)
    flush()
    return sections


def load_sections(docs_dir: Path = DOCS_DIR) -> list[Section]:
    paths = sorted(p for p in docs_dir.rglob("*") if p.suffix in {".md", ".mdx"})
    if not paths:
        raise FileNotFoundError(f"no documentation pages found in {docs_dir}")
    sections: list[Section] = []
    for path in paths:
        page = path.relative_to(docs_dir).with_suffix("").as_posix().removesuffix("/index")
        title, body = clean_mdx(path.read_text(encoding="utf-8"))
        sections.extend(split_sections(page, title or page, body))
    return sections
