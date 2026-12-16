"""Load and freeze versioned prompt templates for each run.

The header declares the ID, version and optional JSON format. The body
omits exactly one final newline. Text templates use named placeholders
and doubled braces for literals. JSON templates are parsed as data.
The SHA-256 digest covers the entire file, including the header.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .paths import prompts_root
from .records import artifact, parse_json, read, require, verify, write_text

_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class Template:
    id: str
    version: int
    text: str
    sha256: str
    path: Path
    format: str = "text"
    document: str = field(default="", repr=False, compare=False)

    def fields(self) -> set:
        if self.format == "json":
            return set()
        return set(_FIELD.findall(self.text.replace("{{", "").replace("}}", "")))

    def data(self):
        require(self.format == "json", f"Template {self.id} is not a JSON template")
        return parse_json(self.text)

    def fill(self, **values) -> str:
        require(self.format == "text", f"Template {self.id} is data, not text")
        fields = self.fields()
        missing = fields - values.keys()
        require(not missing, f"Template {self.id} lacks values for {sorted(missing)}")
        extra = values.keys() - fields
        require(not extra, f"Template {self.id} has no fields {sorted(extra)}")
        return _FIELD.sub(lambda m: str(values[m.group(1)]),
                          self.text.replace("{{", "\0").replace("}}", "\1")).replace("\0", "{").replace("\1", "}")

    @property
    def binding(self) -> dict:
        return {"id": self.id, "version": self.version, "sha256": self.sha256}


def parse(path: Path, *, text: str | None = None) -> Template:
    if text is None:
        text = Path(path).read_bytes().decode()
    require(text.startswith("---\n"), f"Template {path} has no header")
    header, sep, body = text[4:].partition("\n---\n")
    require(sep, f"Template {path} header is not closed")
    meta = dict(line.split(": ", 1) for line in header.splitlines() if line.strip())
    require({"id", "version"} <= set(meta), f"Template {path} header needs id and version")
    require(body.endswith("\n"), f"Template {path} must end with a newline")
    require(meta.get("format", "text") in ("text", "json"), f"Template {path} has an unknown format")
    return Template(id=meta["id"], version=int(meta["version"]), text=body[:-1], document=text,
                    sha256=hashlib.sha256(text.encode()).hexdigest(), path=Path(path), format=meta.get("format", "text"))


def load(template_id: str, root: Path | None = None) -> Template:
    """Resolve standalone templates first so a local override can replace one fragment."""
    path = (root or prompts_root()) / f"{template_id}.md"
    if path.is_file():
        template = parse(path)
    else:
        # Freeze each fragment independently so editing a sibling cannot change its digest.
        bundle = path.with_name(path.stem.partition("-")[0] + "-fragments.json")
        require(bundle.is_file(), f"Unknown template {template_id}")
        group = read(bundle)
        body = group["templates"].get(path.stem)
        require(isinstance(body, str), f"Unknown template {template_id}")
        text = f"---\nid: {template_id}\nversion: {group['version']}\n---\n{body}\n"
        template = parse(bundle, text=text)
    require(template.id == template_id, f"Template {path} declares id {template.id}")
    return template


def freeze(template_ids, run_root: Path) -> dict:
    """Copy the templates into `<run>/inputs/prompts/` and return {id: binding}."""
    bindings = {}
    for template_id in sorted(set(template_ids)):
        source = load(template_id)
        target = run_root / "inputs" / "prompts" / f"{template_id}.md"
        require(not target.exists(), f"Template {template_id} already frozen for this run")
        write_text(target, source.document)
        bindings[template_id] = {**source.binding, **artifact(target, run_root)}
    return bindings


def frozen(run_root: Path, bindings: dict, template_id: str) -> Template:
    """A template exactly as the run froze it (bytes checked against the binding)."""
    require(template_id in bindings, f"Template {template_id} was not frozen with this run")
    path = verify(bindings[template_id], run_root)
    template = parse(path)
    require(template.id == template_id and template.sha256 == bindings[template_id]["sha256"],
            f"Frozen template {template_id} does not match its binding")
    return template
