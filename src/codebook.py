"""Load a YAML codebook and render it as prompt text.

The same codebook is rendered for both the single-step (video) and the
classify-text (description) prompts, so both pipelines see identical category
definitions; only the surrounding task instructions differ.

Codebook structure (YAML), per category (`labels` list):
    name                     category name; must match the data's label column
    definition               category definition
    subcategories            list of {name, definition, examples}. A video
                             belongs to a category if it fits any one of its
                             subcategories. `examples` are example video titles
                             for that subcategory.
    clarifications           optional extra inclusion notes (not subcategories)
    negative_clarifications  what does not belong to this category
    positive_examples        example video titles not tied to a subcategory
    negative_examples        titles of videos that do not belong here
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.common import resolve, short_hash

MUTABLE_KEYS = ("examples", "clarifications")  # prompt components that may be edited / optimized

HIERARCHY_NOTE = ("Each category is defined by its subcategories. A video belongs to a "
                  "category if it fits any one of that category's subcategories.")


@dataclass
class Subcategory:
    name: str
    definition: str = ""
    examples: list[str] = field(default_factory=list)


@dataclass
class Label:
    name: str
    definition: str = ""
    subcategories: list[Subcategory] = field(default_factory=list)
    clarifications: list[str] = field(default_factory=list)
    negative_clarifications: list[str] = field(default_factory=list)
    positive_examples: list[str] = field(default_factory=list)
    negative_examples: list[str] = field(default_factory=list)


@dataclass
class Codebook:
    name: str
    task_description: str
    labels: list[Label]
    path: Path
    raw_text: str

    @property
    def label_names(self) -> list[str]:
        return [l.name for l in self.labels]

    @property
    def subcategory_names(self) -> list[str]:
        return [s.name for l in self.labels for s in l.subcategories]

    @property
    def parent_of(self) -> dict[str, str]:
        """Subcategory name -> category name."""
        return {s.name: l.name for l in self.labels for s in l.subcategories}

    @property
    def has_subcategories(self) -> bool:
        return any(l.subcategories for l in self.labels)

    @property
    def hash(self) -> str:
        return short_hash(self.raw_text)

    def empty_definitions(self) -> list[str]:
        return [l.name for l in self.labels if not l.definition.strip()]

    def render(self) -> str:
        """Render as markdown-style text for inclusion in a prompt."""
        parts = []
        if self.task_description:
            parts.append(self.task_description.strip())
        if self.has_subcategories:
            parts.append(HIERARCHY_NOTE)
        for l in self.labels:
            block = [f"### {l.name}"]
            if l.definition.strip():
                block.append(f"Definition: {l.definition.strip()}")
            if l.subcategories:
                block.append("Subcategories:")
                for s in l.subcategories:
                    block.append(f"- {s.name}: {s.definition.strip()}" if s.definition.strip()
                                 else f"- {s.name}")
                    examples = [e.strip() for e in s.examples if e and e.strip()]
                    if examples:
                        block.append("  Examples:")
                        block.extend(f"  - {e}" for e in examples)
            _add_list(block, "Includes", l.clarifications)
            _add_list(block, "Does not include", l.negative_clarifications)
            _add_list(block, "Examples", l.positive_examples)
            _add_list(block, "Not examples", l.negative_examples)
            parts.append("\n".join(block))
        return "\n\n".join(parts)


def _add_list(block: list[str], title: str, items: list[str]) -> None:
    items = [i.strip() for i in (items or []) if i and i.strip()]
    if items:
        block.append(f"{title}:")
        block.extend(f"- {i}" for i in items)


def _load_subcategories(items, label_name: str) -> list[Subcategory]:
    subs = []
    for s in items or []:
        if not isinstance(s, dict) or "name" not in s:
            raise ValueError(f"Subcategories of {label_name!r} must be mappings with a `name`.")
        unknown = set(s) - {"name", "definition", "examples"}
        if unknown:
            raise ValueError(f"Unknown subcategory fields {unknown} in {label_name!r}")
        subs.append(Subcategory(name=str(s["name"]).strip(), definition=s.get("definition") or "",
                                examples=s.get("examples") or []))
    return subs


def load_codebook(path: str | Path) -> Codebook:
    p = resolve(path)
    raw = p.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    labels = []
    for item in data["labels"]:
        unknown = set(item) - set(Label.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown codebook fields {unknown} in label {item.get('name')!r}")
        name = str(item["name"]).strip()
        labels.append(Label(
            name=name,
            definition=item.get("definition") or "",
            subcategories=_load_subcategories(item.get("subcategories"), name),
            clarifications=item.get("clarifications") or [],
            negative_clarifications=item.get("negative_clarifications") or [],
            positive_examples=item.get("positive_examples") or [],
            negative_examples=item.get("negative_examples") or [],
        ))
    names = [l.name for l in labels]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate label names in {p}: {names}")
    subs = [s.name for l in labels for s in l.subcategories]
    if len(set(subs)) != len(subs):
        raise ValueError(f"Duplicate subcategory names in {p}: {subs}")
    if subs and not all(l.subcategories for l in labels):
        missing = [l.name for l in labels if not l.subcategories]
        raise ValueError(f"Either every category has subcategories or none does; missing: {missing}")
    return Codebook(
        name=data.get("name", p.stem),
        task_description=data.get("task_description", "") or "",
        labels=labels,
        path=p,
        raw_text=raw,
    )


def load_mutable(path, codebook: Codebook) -> dict:
    """Load the mutable prompt components and warn about example lines that name a
    subcategory not in the codebook."""
    data = yaml.safe_load(resolve(path).read_text(encoding="utf-8")) or {}
    unknown_keys = set(data) - set(MUTABLE_KEYS)
    if unknown_keys:
        raise ValueError(f"Unknown keys in {path}: {sorted(unknown_keys)}; expected {MUTABLE_KEYS}")
    subs = set(codebook.subcategory_names)
    for line in (data.get("examples") or "").splitlines():
        line = line.strip()
        if line.startswith("- ") and ":" in line:
            name = line[2:].split(":", 1)[0].strip()
            if name not in subs:
                print(f"Warning: example refers to unknown subcategory {name!r}: {line[:80]}")
    return {k: data.get(k) or "" for k in MUTABLE_KEYS}
