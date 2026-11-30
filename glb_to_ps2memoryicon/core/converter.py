"""High-level GLB -> PS2 icon conversion pipeline."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .animation_converter import (AnimationSettings, build_icn_animation, frame_length_ticks,
                                  sample_times)
from .geometry_converter import GeometryResult, GeometrySettings, convert_geometry, triangle_areas
from .glb_importer import AnimationData, ImportedModel
from .ps2_icn_writer import (RECOMMENDED_MAX_SHAPES, IcnFile, build_icn_bytes, choose_compression,
                             hardware_safe_vertices)
from .scene_evaluator import SceneEvaluator
from .texture_converter import AtlasResult, TextureSettings, build_atlas, encode_atlas, image_to_atlas


class ConversionError(Exception):
    pass


@dataclass
class ConversionSettings:
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    texture: TextureSettings = field(default_factory=TextureSettings)
    animation: AnimationSettings = field(default_factory=AnimationSettings)
    compression: str = "auto"         # "auto" | "on" | "off"

    def copy(self) -> "ConversionSettings":
        return copy.deepcopy(self)


@dataclass
class ConversionResult:
    icn: IcnFile
    data: bytes
    geometry: GeometryResult
    atlas: AtlasResult
    texture_image: Image.Image        # 128x128 RGBA before 16-bit quantisation
    texture16: np.ndarray             # (16384,) uint16
    sample_times: np.ndarray
    clip: AnimationData | None
    warnings: list[str]

    @property
    def size(self) -> int:
        return len(self.data)

    def summary(self) -> dict:
        return {
            "triangles": self.geometry.output_triangles,
            "vertices": self.icn.vertex_count,
            "shapes": self.icn.shape_count,
            "frame_length": self.icn.animation.frame_length,
            "anim_speed": self.icn.animation.anim_speed,
            "texture": "RLE compressed" if self.icn.compress_texture else "uncompressed",
            "bytes": self.size,
        }


def convert(model: ImportedModel, evaluator: SceneEvaluator, settings: ConversionSettings,
            atlas_override: Image.Image | None = None) -> ConversionResult:
    warnings: list[str] = []
    a = settings.animation
    clip = None
    if a.enabled and model.animations:
        if not (0 <= a.clip_index < len(model.animations)):
            raise ConversionError("Selected animation clip does not exist.")
        clip = model.animations[a.clip_index]
    pose_clip = clip if clip is not None else (
        model.animations[a.clip_index] if model.animations and 0 <= a.clip_index < len(model.animations) else None)

    if clip is not None:
        if a.shape_count > RECOMMENDED_MAX_SHAPES:
            warnings.append(f"{a.shape_count} shapes exceed the recommended maximum of "
                            f"{RECOMMENDED_MAX_SHAPES}; some tools may refuse the file.")
        times = sample_times(clip, a)
        frames, normals = evaluator.sample(clip, times)
    else:
        t0 = a.static_time if pose_clip is not None else 0.0
        times = np.array([t0])
        frames, normals = evaluator.sample(pose_clip, times)

    if frames.shape[1] == 0:
        raise ConversionError("The model has no visible triangles in the selected scene.")

    st = evaluator.static
    areas = triangle_areas(frames[0])
    atlas = build_atlas(model, st.uvs, st.tri_material, st.has_uv, areas, settings.texture)
    warnings.extend(atlas.warnings)
    tex_img = image_to_atlas(atlas_override, settings.texture) if atlas_override is not None else atlas.image
    tex16 = encode_atlas(tex_img, settings.texture)

    geom = convert_geometry(frames, normals[0], atlas.uvs, st.colors, settings.geometry)
    warnings.extend(geom.warnings)

    n_shapes = geom.shapes.shape[0]
    anim_settings = a if clip is not None else AnimationSettings(enabled=False)
    anim = build_icn_animation(n_shapes, anim_settings, frame_length_ticks(clip, a))

    if settings.compression == "on":
        compress = True
    elif settings.compression == "off":
        compress = False
    else:
        compress = choose_compression(tex16)

    icn = IcnFile(shapes=geom.shapes, normals=geom.normals, uvs=geom.uvs, colors=geom.colors,
                  animation=anim, texture=tex16, compress_texture=compress)
    data = build_icn_bytes(icn)
    safe_verts = hardware_safe_vertices(icn.shape_count)
    if icn.vertex_count > safe_verts:
        warnings.insert(0, f"{icn.vertex_count} vertices x {icn.shape_count} shape(s): the PS2 browser is likely "
                           f"to show \"Corrupted Data\". With {icn.shape_count} shape(s) keep the icon at or below "
                           f"{safe_verts} vertices ({safe_verts // 3} triangles) - use fewer shapes or triangles, "
                           f"or turn the PS2 memory limit back on in the Model tab.")
    if len(data) > 150 * 1024:
        warnings.append(f"The icon is {len(data) / 1024:.0f} KiB - large icons use a lot of memory-card "
                        f"space; consider fewer shapes or triangles.")
    return ConversionResult(icn=icn, data=data, geometry=geom, atlas=atlas, texture_image=tex_img,
                            texture16=tex16, sample_times=times, clip=clip, warnings=warnings)
