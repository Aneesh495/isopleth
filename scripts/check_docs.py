"""Check the Markdown and inline Mermaid block structure used by Isopleth."""
import argparse
from pathlib import Path
import re

FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def check(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not any(line.strip() for line in lines):
        raise ValueError(f"{path}: empty document")
    opener = None
    for number, line in enumerate(lines, 1):
        match = FENCE.fullmatch(line)
        if opener is None:
            if match:
                fence, info = match.groups()
                if fence[0] != "`" or "`" not in info:
                    opener = (fence, number, info.strip() == "mermaid")
            continue
        fence, first, mermaid = opener
        if match and match[1].startswith(fence) and not match[2].strip():
            if mermaid and not any(part.strip() for part in lines[first:number - 1]):
                raise ValueError(f"{path}:{first}: empty Mermaid block")
            opener = None
    if opener is not None:
        raise ValueError(f"{path}:{opener[1]}: unclosed Markdown fence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = args.paths or [root / "README.md", root / "docs/ARCHITECTURE.md"]
    if not args.paths:
        paths.extend(path for path in sorted((root / "docs").rglob("*.md")) if path not in paths)
    for path in paths:
        try:
            check(path)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
    print(f"Checked Markdown fences and nonempty Mermaid blocks in {len(paths)} documents.")


if __name__ == "__main__":
    main()
