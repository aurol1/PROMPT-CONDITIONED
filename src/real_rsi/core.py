"""Ordered skill cards and the edit format used by the editor model."""

import json
from dataclasses import dataclass, field
from typing import Optional, Tuple

from experiment_settings import HASH_PLACEHOLDER


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("{} must be an integer >= {}".format(name, minimum))
    return value


@dataclass(frozen=True)
class SkillModule:
    module_id: str
    text: str

    def __post_init__(self):
        if (not isinstance(self.module_id, str) or not self.module_id.strip()
                or self.module_id != self.module_id.strip()):
            raise ValueError("module_id must be a nonempty, trimmed string")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Module text must be nonempty")


@dataclass(frozen=True)
class SkillLibrary:
    """Immutable ordered skill modules at one revision."""

    modules: Tuple[SkillModule, ...]
    version: int = 0
    parent_sha256: Optional[str] = None
    sha256: str = HASH_PLACEHOLDER

    def __post_init__(self):
        object.__setattr__(self, "modules", tuple(self.modules))
        _integer(self.version, "version")
        if not self.modules or any(not isinstance(m, SkillModule) for m in self.modules):
            raise ValueError("Provide at least one SkillModule")
        if len({m.module_id for m in self.modules}) != len(self.modules):
            raise ValueError("Module IDs must be unique")
        if self.version == 0 and self.parent_sha256 is not None:
            raise ValueError("Initial library cannot have a parent")
        if self.version > 0 and self.parent_sha256 != HASH_PLACEHOLDER:
            if (not isinstance(self.parent_sha256, str) or len(self.parent_sha256) != 64
                    or any(c not in "0123456789abcdef" for c in self.parent_sha256)):
                raise ValueError("Expected a parent SHA-256 or its placeholder")

    def as_dict(self):
        return {"schema_version": 1, "version": self.version,
                "parent_sha256": self.parent_sha256,
                "modules": [{"module_id": m.module_id, "text": m.text}
                            for m in self.modules]}

    def render(self):
        return "\n\n".join("[{}]\n{}".format(m.module_id, m.text) for m in self.modules)


@dataclass(frozen=True)
class SkillEdit:
    base_library_sha256: str
    module_id: str
    operation: str
    new_text: str
    rationale: str
    base_library: Optional[SkillLibrary] = field(default=None, repr=False, compare=False)


EDIT_FIELDS = ("base_library_sha256", "module_id", "operation", "new_text", "rationale")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field: " + key)
        result[key] = value
    return result


def _validate_edit(edit, library, max_new_text_chars):
    _integer(max_new_text_chars, "max_new_text_chars", 1)
    if not isinstance(edit, SkillEdit):
        raise ValueError("Expected a SkillEdit")
    if any(not isinstance(getattr(edit, name), str) for name in EDIT_FIELDS):
        raise ValueError("All edit fields must be strings")
    if edit.base_library is not None and edit.base_library != library:
        raise ValueError("Edit belongs to a different library revision")
    if edit.base_library_sha256 != library.sha256:
        raise ValueError("Stale or incorrect base_library_sha256")
    if edit.operation != "replace":
        raise ValueError("Only replace operations are allowed")
    current = next((m for m in library.modules if m.module_id == edit.module_id), None)
    if current is None:
        raise ValueError("Unknown module_id")
    if not edit.new_text.strip() or len(edit.new_text) > max_new_text_chars:
        raise ValueError("Replacement is empty or exceeds the character cap")
    if edit.new_text.strip() == current.text.strip():
        raise ValueError("No-op replacement")
    if not edit.rationale.strip():
        raise ValueError("rationale must be nonempty")


def parse_edit(raw, library, *, max_new_text_chars=4000):
    if not isinstance(raw, str):
        raise ValueError("Editor response must be a string")
    payload = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(payload, dict) or set(payload) != set(EDIT_FIELDS):
        raise ValueError("Editor JSON must contain exactly the five documented fields")
    edit = SkillEdit(**payload, base_library=library)
    _validate_edit(edit, library, max_new_text_chars)
    return edit


def apply_edit(library, edit, *, max_new_text_chars=4000):
    _validate_edit(edit, library, max_new_text_chars)
    return SkillLibrary(tuple(SkillModule(m.module_id, edit.new_text)
                              if m.module_id == edit.module_id else m
                              for m in library.modules),
                        version=library.version + 1, parent_sha256=library.sha256)
