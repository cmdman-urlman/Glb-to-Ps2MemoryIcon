"""Copy / delete icon variants.

icon.sys names three icon files: the normal icon, the one shown while the save is
being copied, and the one shown while it is being deleted.  Each can have its own
content: the normal icon, a static pose, or any other animation clip of the model.

Variant kinds (strings, so they can be stored in UI combo boxes):
    "normal"   the normal icon (same file)
    "static"   a single static pose
    "clip:N"   animation clip N of the model, with the normal icon's shape count,
               loop mode, speed and time settings
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from PIL import Image

from .converter import ConversionResult, ConversionSettings, convert
from .export_manager import IconVariant
from .glb_importer import ImportedModel
from .iconsys_writer import IconSys
from .scene_evaluator import SceneEvaluator

ROLE_DEFAULT_FILENAMES = {"copy": "copy.icn", "delete": "delete.icn"}


def variant_kinds(model: ImportedModel | None) -> list[tuple[str, str]]:
    """(label, kind) choices for a copy/delete variant of this model."""
    out = [("Same as the normal icon", "normal"), ("Static pose", "static")]
    if model is not None:
        for i, clip in enumerate(model.animations):
            out.append((f"Animation: {clip.name or f'clip {i}'}", f"clip:{i}"))
    return out


def parse_kind(kind: str, model: ImportedModel) -> tuple[str, int | None]:
    if kind in ("normal", "static"):
        return kind, None
    if kind.startswith("clip:"):
        try:
            idx = int(kind[5:])
        except ValueError:
            idx = -1
        if not (0 <= idx < len(model.animations)):
            raise ValueError(f"The model has no animation clip {kind[5:]}.")
        return "clip", idx
    raise ValueError(f"Unknown icon variant '{kind}'.")


def describe_kind(kind: str, model: ImportedModel) -> str:
    k, idx = parse_kind(kind, model)
    if k == "clip":
        return f"animation '{model.animations[idx].name or f'clip {idx}'}'"
    return "static pose" if k == "static" else "normal icon"


def variant_settings(base: ConversionSettings, kind: str, model: ImportedModel,
                     normal: ConversionResult | None = None) -> ConversionSettings:
    """Conversion settings for a variant.  When ``normal`` is given, the variant reuses its
    geometric fit so every icon of the save has the same size and position."""
    k, idx = parse_kind(kind, model)
    s = base.copy()
    if k == "static":
        s.animation.enabled = False
    elif k == "clip":
        s.animation.enabled = True
        s.animation.clip_index = idx
        # a time range chosen for the normal clip does not apply to another clip
        if idx != base.animation.clip_index:
            s.animation.start_time = None
            s.animation.end_time = None
    if normal is not None:
        s.geometry.fit_override = normal.geometry.fit
    return s


def same_as_normal(kind: str, settings: ConversionSettings, model: ImportedModel) -> str:
    """Return "normal" when the variant would produce exactly the normal icon."""
    k, idx = parse_kind(kind, model)
    animated = settings.animation.enabled and bool(model.animations)
    if k == "clip" and animated and idx == settings.animation.clip_index:
        return "normal"
    if k == "static" and not animated:
        return "normal"
    return kind


@dataclass
class VariantBuild:
    variants: list[IconVariant]
    iconsys: IconSys                     # with the filenames actually used
    notes: list[str] = field(default_factory=list)
    results: dict[str, ConversionResult] = field(default_factory=dict)   # kind -> result


def build_icon_variants(model: ImportedModel, evaluator: SceneEvaluator, settings: ConversionSettings,
                        normal: ConversionResult, iconsys: IconSys, copy_kind: str = "normal",
                        delete_kind: str = "normal", atlas_override: Image.Image | None = None) -> VariantBuild:
    """Convert the copy/delete variants and decide their filenames.

    A variant whose content differs from the normal icon needs its own file.  If the
    icon.sys filename would collide (same name as the normal icon, or as a variant with
    different content) a default name ("copy.icn" / "delete.icn") is used instead.
    Variants with identical content share one file."""
    sysd = copy.deepcopy(iconsys)
    normal_fn = sysd.icon_normal
    results: dict[str, ConversionResult] = {"normal": normal}
    owner: dict[str, str] = {normal_fn: "normal"}       # filename -> kind
    variants = [IconVariant("normal", normal_fn, normal.data, normal.icn)]
    notes: list[str] = []
    for role, kind in (("copy", copy_kind), ("delete", delete_kind)):
        fn = sysd.icon_copy if role == "copy" else sysd.icon_delete
        kind = same_as_normal(kind, settings, model)
        if kind == "normal":
            if owner.get(fn, "normal") != "normal":
                fn = normal_fn
            owner.setdefault(fn, "normal")
        else:
            same_kind = [f for f, k in owner.items() if k == kind]
            if same_kind:
                fn = same_kind[0]                          # identical content -> share the file
            elif fn in owner:
                fn = _free_name(ROLE_DEFAULT_FILENAMES[role], owner)
                notes.append(f"The {role} icon has its own content ({describe_kind(kind, model)}), "
                             f"so it is saved as '{fn}'.")
            owner[fn] = kind
            if kind not in results:
                results[kind] = convert(model, evaluator, variant_settings(settings, kind, model, normal),
                                        atlas_override)
                notes.extend(f"{role} icon: {w}" for w in results[kind].warnings)
        r = results[kind]
        variants.append(IconVariant(role, fn, r.data, r.icn))
        if role == "copy":
            sysd.icon_copy = fn
        else:
            sysd.icon_delete = fn
    return VariantBuild(variants=variants, iconsys=sysd, notes=notes, results=results)


def _free_name(name: str, used: dict[str, str]) -> str:
    if name not in used:
        return name
    stem, dot, ext = name.rpartition(".")
    i = 2
    while f"{stem}{i}.{ext}" in used:
        i += 1
    return f"{stem}{i}.{ext}"
