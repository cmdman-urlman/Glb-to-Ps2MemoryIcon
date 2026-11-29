"""glTF 2.0 / GLB importer.

Reads geometry (positions, normals, UVs, vertex colours), materials, embedded
textures, the node hierarchy, skins, morph targets and animation clips into
plain numpy-based data classes that the rest of the converter consumes.
"""
from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from pygltflib import GLTF2

_COMPONENT_DTYPES = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
    5125: np.uint32, 5126: np.float32,
}
_TYPE_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_NORMALIZE_DIV = {np.int8: 127.0, np.uint8: 255.0, np.int16: 32767.0, np.uint16: 65535.0}


class GlbImportError(Exception):
    pass


# ----------------------------------------------------------------- data model

@dataclass
class MaterialData:
    name: str
    base_color: np.ndarray                       # (4,) float linear-ish factor
    image_index: int | None = None
    texcoord: int = 0
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    uv_offset: tuple[float, float] = (0.0, 0.0)  # KHR_texture_transform
    uv_scale: tuple[float, float] = (1.0, 1.0)
    uv_rotation: float = 0.0
    wrap_s: int = 10497
    wrap_t: int = 10497


@dataclass
class MorphTarget:
    positions: np.ndarray | None = None
    normals: np.ndarray | None = None


@dataclass
class PrimitiveData:
    positions: np.ndarray                        # (V, 3) float32
    normals: np.ndarray | None
    uv0: np.ndarray | None
    uv1: np.ndarray | None
    colors: np.ndarray | None                    # (V, 4) float32 0..1
    joints: np.ndarray | None                    # (V, 4) int
    weights: np.ndarray | None                   # (V, 4) float32
    triangles: np.ndarray                        # (T, 3) int32 vertex indices
    material: int | None
    targets: list[MorphTarget] = field(default_factory=list)


@dataclass
class MeshData:
    name: str
    primitives: list[PrimitiveData]
    default_weights: np.ndarray                  # (num_targets,)


@dataclass
class NodeData:
    name: str
    translation: np.ndarray                      # (3,)
    rotation: np.ndarray                         # (4,) xyzw
    scale: np.ndarray                            # (3,)
    matrix: np.ndarray | None                    # (4,4) if node uses a matrix
    children: list[int]
    mesh: int | None
    skin: int | None
    weights: np.ndarray | None
    parent: int | None = None


@dataclass
class SkinData:
    name: str
    joints: list[int]
    inverse_bind: np.ndarray                     # (J, 4, 4)


@dataclass
class ChannelData:
    node: int
    path: str                                    # translation / rotation / scale / weights
    times: np.ndarray                            # (K,)
    values: np.ndarray                           # (K, C) or (3K, C) for CUBICSPLINE
    interpolation: str                           # LINEAR / STEP / CUBICSPLINE


@dataclass
class AnimationData:
    name: str
    channels: list[ChannelData]

    @property
    def start(self) -> float:
        return min((float(c.times[0]) for c in self.channels if len(c.times)), default=0.0)

    @property
    def end(self) -> float:
        return max((float(c.times[-1]) for c in self.channels if len(c.times)), default=0.0)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def kind(self) -> str:
        paths = {c.path for c in self.channels}
        parts = []
        if paths & {"translation", "rotation", "scale"}:
            parts.append("transform/skeletal")
        if "weights" in paths:
            parts.append("morph")
        return " + ".join(parts) or "empty"


@dataclass
class ImportedModel:
    path: str
    nodes: list[NodeData]
    meshes: list[MeshData]
    materials: list[MaterialData]
    images: list[Image.Image | None]
    skins: list[SkinData]
    animations: list[AnimationData]
    scene_roots: list[int]
    warnings: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]

    def stats(self) -> dict:
        tris = 0
        verts = 0
        morphs = 0
        for m in self.meshes:
            for p in m.primitives:
                tris += len(p.triangles)
                verts += len(p.positions)
                morphs = max(morphs, len(p.targets))
        return {
            "meshes": len(self.meshes), "primitives": sum(len(m.primitives) for m in self.meshes),
            "triangles": tris, "vertices": verts, "materials": len(self.materials),
            "textures": sum(1 for i in self.images if i is not None), "skins": len(self.skins),
            "animations": len(self.animations), "morph_targets": morphs, "nodes": len(self.nodes),
        }


# ------------------------------------------------------------------- reading

class _Reader:
    def __init__(self, gltf: GLTF2, base_dir: str):
        self.g = gltf
        self.base_dir = base_dir
        self._buffers: dict[int, bytes] = {}

    def buffer(self, idx: int) -> bytes:
        if idx in self._buffers:
            return self._buffers[idx]
        buf = self.g.buffers[idx]
        data = None
        if buf.uri is None:
            data = self.g.binary_blob()
        elif buf.uri.startswith("data:"):
            data = base64.b64decode(buf.uri.split(",", 1)[1])
        else:
            p = os.path.join(self.base_dir, buf.uri)
            with open(p, "rb") as fh:
                data = fh.read()
        if data is None:
            raise GlbImportError(f"Buffer {idx} has no data.")
        self._buffers[idx] = data
        return data

    def view_bytes(self, view_idx: int) -> tuple[bytes, int, int | None]:
        bv = self.g.bufferViews[view_idx]
        data = self.buffer(bv.buffer)
        off = bv.byteOffset or 0
        return data[off: off + bv.byteLength], 0, bv.byteStride

    def accessor(self, idx: int | None) -> np.ndarray | None:
        if idx is None:
            return None
        acc = self.g.accessors[idx]
        dtype = np.dtype(_COMPONENT_DTYPES[acc.componentType]).newbyteorder("<")
        ncomp = _TYPE_SIZES[acc.type]
        count = acc.count
        if acc.bufferView is not None:
            raw, _, stride = self.view_bytes(acc.bufferView)
            off = acc.byteOffset or 0
            elem = dtype.itemsize * ncomp
            if stride and stride != elem:
                arr = np.lib.stride_tricks.as_strided(
                    np.frombuffer(raw, dtype=np.uint8, offset=off),
                    shape=(count, elem), strides=(stride, 1)) if count else np.zeros((0, elem), np.uint8)
                arr = np.ascontiguousarray(arr).view(dtype).reshape(count, ncomp)
            else:
                arr = np.frombuffer(raw, dtype=dtype, count=count * ncomp, offset=off).reshape(count, ncomp)
            arr = arr.copy()
        else:
            arr = np.zeros((count, ncomp), dtype=dtype)
        if acc.sparse is not None:
            sp = acc.sparse
            spi, spv = _get(sp, "indices"), _get(sp, "values")
            iraw, _, _ = self.view_bytes(_get(spi, "bufferView"))
            idt = np.dtype(_COMPONENT_DTYPES[_get(spi, "componentType")]).newbyteorder("<")
            ind = np.frombuffer(iraw, dtype=idt, count=_get(sp, "count"), offset=_get(spi, "byteOffset") or 0)
            vraw, _, _ = self.view_bytes(_get(spv, "bufferView"))
            vals = np.frombuffer(vraw, dtype=dtype, count=_get(sp, "count") * ncomp,
                                 offset=_get(spv, "byteOffset") or 0).reshape(_get(sp, "count"), ncomp)
            arr = arr.copy()
            arr[ind.astype(np.int64)] = vals
        if acc.normalized and arr.dtype.type in _NORMALIZE_DIV:
            arr = np.maximum(arr.astype(np.float32) / _NORMALIZE_DIV[arr.dtype.type], -1.0)
        if acc.type in ("MAT4",):
            arr = arr.reshape(count, 4, 4).transpose(0, 2, 1)  # column-major -> row-major
        return arr

    def image(self, idx: int) -> Image.Image | None:
        im = self.g.images[idx]
        data = None
        if im.bufferView is not None:
            data, _, _ = self.view_bytes(im.bufferView)
        elif im.uri:
            if im.uri.startswith("data:"):
                data = base64.b64decode(im.uri.split(",", 1)[1])
            else:
                p = os.path.join(self.base_dir, im.uri.replace("%20", " "))
                if os.path.exists(p):
                    with open(p, "rb") as fh:
                        data = fh.read()
        if data is None:
            return None
        img = Image.open(io.BytesIO(bytes(data)))
        img.load()
        return img.convert("RGBA")


def _triangulate(mode: int, indices: np.ndarray) -> np.ndarray:
    if mode == 4:
        n = len(indices) // 3 * 3
        return indices[:n].reshape(-1, 3)
    if mode == 5:  # strip
        tris = []
        for i in range(len(indices) - 2):
            a, b, c = indices[i], indices[i + 1], indices[i + 2]
            tris.append((a, b, c) if i % 2 == 0 else (b, a, c))
        return np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if mode == 6:  # fan
        tris = [(indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1)]
        return np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return np.zeros((0, 3), dtype=np.int64)


def _get(obj, key, default=None):
    """Field access that works for both pygltflib objects and plain dicts."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _raw_json(path: str) -> dict:
    """Raw glTF JSON (pygltflib drops a few fields such as node.weights)."""
    import json
    import struct
    with open(path, "rb") as fh:
        head = fh.read(12)
        if head[:4] == b"glTF":
            ln, typ = struct.unpack("<II", fh.read(8))
            return json.loads(fh.read(ln).decode("utf-8"))
        fh.seek(0)
        return json.loads(fh.read().decode("utf-8"))


def _texture_transform(ext: dict | None):
    if not ext:
        return (0.0, 0.0), (1.0, 1.0), 0.0
    tt = ext.get("KHR_texture_transform")
    if not tt:
        return (0.0, 0.0), (1.0, 1.0), 0.0
    return (tuple(tt.get("offset", (0.0, 0.0))), tuple(tt.get("scale", (1.0, 1.0))),
            float(tt.get("rotation", 0.0)))


def load_glb(path: str) -> ImportedModel:
    if not os.path.exists(path):
        raise GlbImportError(f"File not found: {path}")
    try:
        if path.lower().endswith(".glb"):
            g = GLTF2().load_binary(path)
        else:
            g = GLTF2().load(path)
    except Exception as exc:  # pygltflib raises a variety of errors
        raise GlbImportError(f"Could not parse glTF file: {exc}") from exc
    if g is None:
        raise GlbImportError("Could not parse glTF file.")
    r = _Reader(g, os.path.dirname(os.path.abspath(path)))
    warnings: list[str] = []

    # Only extensions that change how geometry/buffers must be decoded are fatal;
    # anything else (material models, lights, ...) is ignored with a warning.
    _FATAL = {"KHR_draco_mesh_compression": "Draco mesh compression",
              "EXT_meshopt_compression": "meshopt compression",
              "KHR_meshopt_compression": "meshopt compression"}
    _HANDLED = {"KHR_texture_transform", "KHR_materials_unlit", "KHR_materials_pbrSpecularGlossiness",
                "KHR_mesh_quantization"}
    required = list(g.extensionsRequired or [])
    fatal = [e for e in required if e in _FATAL]
    if fatal:
        raise GlbImportError("This file uses " + ", ".join(sorted({_FATAL[e] for e in fatal}))
                             + ", which is not supported. Re-export the model without mesh compression.")
    for e in required:
        if e not in _HANDLED:
            warnings.append(f"glTF extension {e} is not supported and was ignored; "
                            "the model may look slightly different.")

    # images ----------------------------------------------------------------
    images: list[Image.Image | None] = []
    for i in range(len(g.images)):
        try:
            images.append(r.image(i))
        except Exception as exc:
            warnings.append(f"Image {i} could not be decoded: {exc}")
            images.append(None)

    # materials --------------------------------------------------------------
    materials: list[MaterialData] = []
    for mi, m in enumerate(g.materials):
        pbr = m.pbrMetallicRoughness
        factor = np.array(pbr.baseColorFactor if pbr and pbr.baseColorFactor else [1, 1, 1, 1],
                          dtype=np.float32)
        tex_info = pbr.baseColorTexture if pbr else None
        sg = (m.extensions or {}).get("KHR_materials_pbrSpecularGlossiness")
        if isinstance(sg, dict):
            # Specular-glossiness workflow: the diffuse channel is the surface colour.
            factor = np.array(sg.get("diffuseFactor", [1, 1, 1, 1]), dtype=np.float32)
            if sg.get("diffuseTexture") is not None:
                tex_info = sg["diffuseTexture"]
        img_idx = None
        texcoord = 0
        off, sc, rot = (0.0, 0.0), (1.0, 1.0), 0.0
        wrap_s = wrap_t = 10497
        if tex_info is not None:
            ti = _get(tex_info, "index")
            texcoord = _get(tex_info, "texCoord") or 0
            off, sc, rot = _texture_transform(_get(tex_info, "extensions"))
            if ti is not None and ti < len(g.textures):
                tex = g.textures[ti]
                src = tex.source
                if src is None and tex.extensions:
                    for ext in tex.extensions.values():
                        if isinstance(ext, dict) and "source" in ext:
                            src = ext["source"]
                if src is not None and src < len(images) and images[src] is not None:
                    img_idx = src
                elif src is not None:
                    warnings.append(f"Material '{m.name}' references an image that could not be loaded.")
                if tex.sampler is not None and tex.sampler < len(g.samplers):
                    s = g.samplers[tex.sampler]
                    wrap_s = s.wrapS or 10497
                    wrap_t = s.wrapT or 10497
        materials.append(MaterialData(
            name=m.name or f"Material {mi}", base_color=factor, image_index=img_idx,
            texcoord=texcoord, alpha_mode=m.alphaMode or "OPAQUE",
            alpha_cutoff=m.alphaCutoff if m.alphaCutoff is not None else 0.5,
            double_sided=bool(m.doubleSided), uv_offset=off, uv_scale=sc, uv_rotation=rot,
            wrap_s=wrap_s, wrap_t=wrap_t))

    # meshes -----------------------------------------------------------------
    meshes: list[MeshData] = []
    for mesh_i, mesh in enumerate(g.meshes):
        prims = []
        for prim in mesh.primitives:
            if prim.extensions and ("KHR_draco_mesh_compression" in prim.extensions):
                raise GlbImportError("Draco-compressed meshes are not supported; "
                                     "re-export the GLB without Draco compression.")
            mode = 4 if prim.mode is None else prim.mode
            if mode not in (4, 5, 6):
                warnings.append(f"Mesh '{mesh.name}': skipped non-triangle primitive (mode {mode}).")
                continue
            a = prim.attributes
            pos = r.accessor(a.POSITION)
            if pos is None:
                continue
            pos = pos.astype(np.float32)
            nrm = r.accessor(a.NORMAL)
            uv0 = r.accessor(a.TEXCOORD_0)
            uv1 = r.accessor(a.TEXCOORD_1)
            col = r.accessor(a.COLOR_0)
            if col is not None:
                col = col.astype(np.float32)
                if col.shape[1] == 3:
                    col = np.concatenate([col, np.ones((len(col), 1), np.float32)], axis=1)
            joints = r.accessor(a.JOINTS_0)
            weights = r.accessor(a.WEIGHTS_0)
            if prim.indices is not None:
                idx = r.accessor(prim.indices).reshape(-1).astype(np.int64)
            else:
                idx = np.arange(len(pos), dtype=np.int64)
            tris = _triangulate(mode, idx).astype(np.int32)
            targets = []
            for t in (prim.targets or []):
                tp = r.accessor(_get(t, "POSITION"))
                tn = r.accessor(_get(t, "NORMAL"))
                targets.append(MorphTarget(
                    positions=None if tp is None else tp.astype(np.float32),
                    normals=None if tn is None else tn.astype(np.float32)))
            prims.append(PrimitiveData(
                positions=pos,
                normals=None if nrm is None else nrm.astype(np.float32),
                uv0=None if uv0 is None else uv0.astype(np.float32),
                uv1=None if uv1 is None else uv1.astype(np.float32),
                colors=col,
                joints=None if joints is None else joints.astype(np.int32),
                weights=None if weights is None else weights.astype(np.float32),
                triangles=tris, material=prim.material, targets=targets))
        ntargets = max((len(p.targets) for p in prims), default=0)
        dw = np.zeros(ntargets, dtype=np.float32)
        mw = getattr(mesh, "weights", None)
        if mw:
            dw[: min(len(mw), ntargets)] = mw[:ntargets]
        meshes.append(MeshData(name=mesh.name or f"Mesh {mesh_i}", primitives=prims, default_weights=dw))

    # nodes ------------------------------------------------------------------
    try:
        raw_nodes = _raw_json(path).get("nodes", [])
    except Exception:  # noqa: BLE001 - weights are optional
        raw_nodes = []
    nodes: list[NodeData] = []
    for ni, n in enumerate(g.nodes):
        mat = None
        if n.matrix and any(abs(v - d) > 1e-9 for v, d in zip(n.matrix, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])):
            mat = np.array(n.matrix, dtype=np.float64).reshape(4, 4).T
        nodes.append(NodeData(
            name=n.name or f"Node {ni}",
            translation=np.array(n.translation or [0, 0, 0], dtype=np.float64),
            rotation=np.array(n.rotation or [0, 0, 0, 1], dtype=np.float64),
            scale=np.array(n.scale or [1, 1, 1], dtype=np.float64),
            matrix=mat, children=list(n.children or []), mesh=n.mesh, skin=n.skin,
            weights=(np.array(raw_nodes[ni]["weights"], dtype=np.float32)
                     if ni < len(raw_nodes) and raw_nodes[ni].get("weights") else None)))
    for i, n in enumerate(nodes):
        for c in n.children:
            if 0 <= c < len(nodes):
                nodes[c].parent = i

    # skins ------------------------------------------------------------------
    skins: list[SkinData] = []
    for si, s in enumerate(g.skins):
        j = list(s.joints or [])
        ibm = r.accessor(s.inverseBindMatrices)
        if ibm is None:
            ibm = np.tile(np.eye(4), (len(j), 1, 1))
        skins.append(SkinData(name=s.name or f"Skin {si}", joints=j, inverse_bind=ibm.astype(np.float64)))

    # animations -------------------------------------------------------------
    animations: list[AnimationData] = []
    for ai, an in enumerate(g.animations):
        chans = []
        for ch in an.channels:
            tgt = ch.target
            if tgt.node is None or tgt.path not in ("translation", "rotation", "scale", "weights"):
                continue
            smp = an.samplers[ch.sampler]
            times = r.accessor(smp.input).reshape(-1).astype(np.float64)
            vals = r.accessor(smp.output).astype(np.float64)
            interp = smp.interpolation or "LINEAR"
            if tgt.path == "weights":
                # output is flat: K * num_targets (x3 for cubic)
                ntg = 0
                node = g.nodes[tgt.node]
                if node.mesh is not None:
                    ntg = len(meshes[node.mesh].default_weights)
                if ntg == 0:
                    continue
                vals = vals.reshape(-1, ntg)
            chans.append(ChannelData(node=tgt.node, path=tgt.path, times=times, values=vals,
                                     interpolation=interp))
        if chans:
            animations.append(AnimationData(name=an.name or f"Animation {ai}", channels=chans))

    # scene ------------------------------------------------------------------
    roots: list[int] = []
    if g.scenes:
        sc = g.scenes[g.scene if g.scene is not None and g.scene < len(g.scenes) else 0]
        roots = list(sc.nodes or [])
    if not roots:
        roots = [i for i, n in enumerate(nodes) if n.parent is None]

    model = ImportedModel(path=path, nodes=nodes, meshes=meshes, materials=materials,
                          images=images, skins=skins, animations=animations,
                          scene_roots=roots, warnings=warnings)
    if not any(p for m in meshes for p in m.primitives):
        raise GlbImportError("The file does not contain any triangle geometry.")
    return model
