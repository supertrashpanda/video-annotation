"""Load a YAML codebook and render it as prompt text.

The same codebook is rendered for both the single-step (video) and the
classify-text (description) prompts, so both pipelines see identical category
definitions; only the surrounding task instructions differ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.common import resolve, short_hash


@dataclass
class Label:
    name: str
    definition: str = ""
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
    def hash(self) -> str:
        return short_hash(self.raw_text)

    def empty_definitions(self) -> list[str]:
        return [l.name for l in self.labels if not l.definition.strip()]

    def render(self) -> str:
        """Render as markdown-style text for inclusion in a prompt."""
        parts = []
        if self.task_description:
            parts.append(self.task_description.strip())
        for l in self.labels:
            block = [f"### {l.name}"]
            if l.definition.strip():
                block.append(f"Definition: {l.definition.strip()}")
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


def load_codebook(path: str | Path) -> Codebook:
    p = resolve(path)
    raw = p.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    labels = []
    for item in data["labels"]:
        unknown = set(item) - set(Label.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown codebook fields {unknown} in label {item.get('name')!r}")
        labels.append(Label(
            name=str(item["name"]).strip(),
            definition=item.get("definition") or "",
            clarifications=item.get("clarifications") or [],
            negative_clarifications=item.get("negative_clarifications") or [],
            positive_examples=item.get("positive_examples") or [],
            negative_examples=item.get("negative_examples") or [],
        ))
    names = [l.name for l in labels]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate label names in {p}: {names}")
    return Codebook(
        name=data.get("name", p.stem),
        task_description=data.get("task_description", "") or "",
        labels=labels,
        path=p,
        raw_text=raw,
    )
