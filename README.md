<img src="docs/icon-256.png" width="96" height="96" alt="Glb to Ps2MemoryIcon icon">

# Glb to Ps2MemoryIcon

[![Build](https://github.com/cmdman-urlman/Glb-to-Ps2MemoryIcon/actions/workflows/build.yml/badge.svg)](https://github.com/cmdman-urlman/Glb-to-Ps2MemoryIcon/actions/workflows/build.yml)
· **Website:** <https://cmdman-urlman.github.io/Glb-to-Ps2MemoryIcon/>
· **Downloads:** [latest release](https://github.com/cmdman-urlman/Glb-to-Ps2MemoryIcon/releases/latest)
(Windows, macOS Apple Silicon, Linux — no Python needed)

Convert glTF 2.0 models (`.glb` / `.gltf`) into PlayStation 2 memory-card 3D icons:
a binary `.icn` icon (geometry, morph-shape animation, 128×128 texture) plus a
964-byte `icon.sys`, packaged as a save folder or ZIP.

![layout: project sidebar · 3D viewport · property tabs · timeline](docs/screenshot.png)

## Features

| Area | What it does |
|---|---|
| **GLB import** | Meshes, multiple primitives/materials, embedded or external textures, vertex colours, node hierarchy/transforms, skins (linear-blend skinning), morph targets, all animation clips (STEP / LINEAR / CUBICSPLINE), sparse accessors, `KHR_texture_transform`. |
| **Geometry** | Fit-to-size, placement, rotation, axis conversion to the PS2's Y-down icon space, 4.12 fixed-point quantisation with overflow reporting, automatic triangle reduction (vertex clustering that keeps per-corner UVs), optional normal recomputation, double-siding. |
| **Textures** | Builds a 128×128 atlas from every material (area-weighted packing, UV cropping, tiling/mirrored UVs, base-colour factors, solid-colour swatches), A1B5G5R5 encoding with optional ordered dithering, optional RLE compression, cut-out alpha, export/edit/re-import of the atlas PNG. |
| **Animation** | Any clip (skeletal, node or morph) is baked into N morph shapes; per-shape weight keys make the PS2 blend smoothly from shape to shape. Loop or ping-pong, clip range, duration, speed, static-pose option. |
| **icon.sys** | Two-line Shift-JIS title (with full-width conversion and byte counter), four background corner colours, transparency, three lights + ambient, normal/copy/delete icon filenames with validation, load/save. |
| **Preview** | OpenGL viewport: orbit/zoom/pan, textures, wireframe, PS2-style lighting from icon.sys, background gradient, animation playback, original-vs-converted side-by-side, and a memory-card-browser simulation. |
| **Export** | Save folder (`icon.sys` + icon files), ZIP, single `.icn`, static `.icn`. Copy and delete icons can each use another animation clip of the model or a static pose (own file, same size and placement as the normal icon, previewable). Every file is parsed back and compared before it is reported as written. |

## Installation

**Ready-made builds:** download the archive for your system from the
[latest release](https://github.com/cmdman-urlman/Glb-to-Ps2MemoryIcon/releases/latest), unpack it and run
`Glb-to-Ps2MemoryIcon` (on macOS right-click the app → *Open* the first time; the builds are not code-signed).

**From source:** requires Python 3.10+ (developed and tested with 3.12 on Windows 11).

**Windows (PowerShell or cmd):**

```bat
cd "path\to\Glb to ps2memoryicon"
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

**Linux / macOS:**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For development and tests, install `requirements-dev.txt` instead (adds `pytest` and `pyflakes`).

## Running

```bat
run.bat                                   :: Windows launcher
.venv\Scripts\python -m glb_to_ps2memoryicon   :: same thing
.venv\Scripts\python -m glb_to_ps2memoryicon model.glb
```

### Command line

```sh
python -m glb_to_ps2memoryicon.cli convert model.glb -o output --title "MY GAME" --title2 "SAVE DATA"
python -m glb_to_ps2memoryicon.cli convert model.glb -o output --clip Walk --shapes 8 --zip
python -m glb_to_ps2memoryicon.cli convert model.glb -o output --static
python -m glb_to_ps2memoryicon.cli convert model.glb -o output --clip Idle --copy Run --delete Die
python -m glb_to_ps2memoryicon.cli info output/MODEL/icon.icn     # dump structure of an icon
python -m glb_to_ps2memoryicon.cli info output/MODEL/icon.sys
python -m glb_to_ps2memoryicon.cli sample robot robot.glb          # write a built-in test model
```

## Using the app

1. **Import**: drag a `.glb` onto the window, use *Open model…*, or try *Open sample* (four
   generated models cover textures, skinning, morph targets and multi-material hierarchies).
2. **Project sidebar** (left): model contents (double-click an animation to use it) and import
   settings: size in PS2 units, fit by height or largest dimension, ground/centre placement, turn/tilt
   (use *Tilt −90°* for Z-up exports), offsets. Messages show warnings such as triangle reduction.
3. **Model tab**: triangle budget (default 400 — see *Troubleshooting*), normals, double-sided faces, vertex-colour baking.
   *Result* shows the triangle count and exact file size.
4. **Textures tab**: the exported 16-bit texture (or the pre-quantisation image) with atlas islands;
   resampling, dithering, brightness/saturation, transparency mode, RLE. *Save texture PNG…* →
   paint → *Load edited PNG…* to hand-edit the texture.
5. **Animation tab**: animated or static; clip, time range, number of shapes (2–32, ≤16 recommended),
   loop/ping-pong, cycle duration, speed. The timeline at the bottom shows where every shape sits;
   use it to scrub or step through shapes.
6. **icon.sys tab**: title (two lines, ≤ 66 bytes of Shift-JIS), background gradient (presets or
   per-corner colours), lights, icon filenames. *Browser Preview* in the toolbar shows a simulated
   memory-card screen with these settings.
7. **Export tab**: choose the output folder and save-folder name, then *Export save folder* (or ZIP /
   single icon). Under *Icon variants*, pick what the PS2 shows while the save is copied or deleted:
   the normal icon, a static pose or any other animation in the model (*Preview* shows it in the
   viewport). Each different variant is written as its own file (`copy.icn` / `delete.icn` unless
   named in the icon.sys tab). The verification log lists the parsed-back structure of every file.

Viewport mouse controls: left-drag rotate · right-drag or Shift+drag pan · wheel zoom ·
double-click (or **F**) reset. **W** toggles wireframe, **Space** plays/pauses.

### Getting the save onto a memory card

The export produces a standard save folder:

```
output/
  MYICON/
    icon.sys
    icon.icn
```

Copy the folder onto a card with a memory-card manager, for example **uLaunchELF/wLaunchELF**
(copy from USB to `mc0:/`), **mymc+** (import the folder's files into a new directory of a `.ps2`
card image) or a **PCSX2 folder memory card** (copy the folder into the card's directory).
A save directory normally also contains game data; an icon-only folder is shown by the browser as
long as `icon.sys` and the icon file are present.

## Troubleshooting: "Corrupted Data" in the PS2 browser

* **Too many vertices** (most common). The browser rejects heavy icons. Hardware reports: ~4,400
  vertices fail, small meshes work; keep icons at ≤ 1,800 vertices (600 triangles), ideally ≤ 400
  triangles. The app warns when an export exceeds this.
* **Animation too heavy.** Every animation shape stores all vertices again, so an animated icon
  needs fewer triangles than a static one. The *PS2 memory limit* option (Model tab, on by default;
  `--no-ps2-limit` on the command line turns it off) keeps the vertex data within the size of the
  largest animated icon confirmed on hardware (6 shapes × 364 triangles worked; 6 × 760 showed
  "Corrupted Data"): about 485 triangles at 4 shapes, 364 at 6, 161 at 16, never above 600.
  For more detail, use fewer shapes.
* `icon.sys` and the icon file must both be inside the save folder, and the filenames in `icon.sys`
  must match exactly.
* To narrow it down, export the built-in *Robot* sample (36 triangles) as a static icon. If that also
  shows "Corrupted Data", the problem is in the copy step or `icon.sys`, not the model.

## Technical notes

### ICN layout (little-endian)

| Offset | Size | Field |
|---|---|---|
| 0x00 | u32 | magic `0x00010000` |
| 0x04 | u32 | number of animation shapes |
| 0x08 | u32 | texture type: `0x07` uncompressed, `0x0F` RLE (bit 2 textured, bit 3 compressed) |
| 0x0C | u32 | `0x3F800000` |
| 0x10 | u32 | vertex count (multiple of 3, unindexed triangles) |
| 0x14 | … | per vertex: *shapes* × (s16 x, y, z, w) · (s16 nx, ny, nz, w) · (s16 u, v) · (u8 r, g, b, a) |
| | 20 | animation header: u32 1, u32 frame_length, f32 speed, u32 play_offset, u32 frame_count |
| | … | per frame: u32 shape_id, u32 key_count, key_count × (f32 time, f32 value) |
| | 32768 | texture: 128×128 × u16 A1B5G5R5 (R in the low bits); RLE = u32 size + u16 packets |

Positions, normals and UVs are 4.12 fixed point (value × 4096), so coordinates must stay within
±7.99. glTF's Y-up / +Z-front space is converted with a 180° rotation about X (y → −y, z → −z), which
matches how mymc and the Blender exporter treat icon space and keeps triangle winding intact.

### Animation strategy

PS2 icons can only blend between complete vertex "shapes". The converter evaluates the chosen glTF
clip (skinning, node transforms and morph weights) at N evenly spaced times and stores each pose as
a shape. One frame record per shape holds that shape's weight on a common key grid: at every key
time exactly one shape has weight 1, so weights always sum to 1 and linear interpolation morphs
smoothly from one pose to the next; a closing key at `frame_length` makes the cycle loop seamlessly.
The key layout reads identically in parsers that use an 8-byte frame header (ps2iconsys, icondumper2,
Blender add-on) and in mymc's 16-byte-header interpretation.

### Undocumented details and the choices made

These parts of the format are not publicly specified. The converter uses the most conservative values
found in existing tools and makes them visible or configurable:

* **Animation tick rate**: `frame_length` is written as *duration × ticks-per-second*; the rate is an
  assumption (default 60/s) and can be changed in the Animation tab.
* **Vertex colour**: written as `0x80` = 1.0 (the GS's neutral modulation value); `0xFF` is optional.
* **Vertex/normal `w`**: written as 0 (as ps2iconsys does).
* **Texture alpha bit**: set for every texel by default; *Cut-out* derives it from texture alpha.
* **Light directions**: the preview interprets icon.sys light vectors like mymc's renderer, so it is an
  approximation of the real browser.
* **Shape count**: some tools reject icons with more than 16 shapes; the UI warns above that.

### Verification status

* Writers and parsers are tested at byte level against the documented offsets, round-tripped, and
  checked against a reference icon (icondumper2's example) for byte-identical re-serialisation.
* All four built-in samples and eight Khronos glTF sample models (Fox, CesiumMan, BrainStem,
  RiggedFigure, AnimatedMorphCube, BoxAnimated, InterpolationTest, Duck) convert, export and parse
  back without errors.
* **Tested on real hardware (fat PS2, copied to `mc0:/` with uLaunchELF):** a static 36-triangle icon
  and a 4-shape animated icon both display correctly in the browser. An earlier export with more
  vertices (default budget was 800 triangles) showed "Corrupted Data", which led to the current
  400-triangle default and the 1,800-vertex warning.
* Still unconfirmed on hardware: the exact vertex limit, the animation tick rate, and the
  undocumented fields listed above.

## Project structure

```
glb_to_ps2memoryicon/
  core/                       # format + conversion code, no GUI dependencies
    glb_importer.py           # glTF/GLB parsing (pygltflib + numpy)
    scene_evaluator.py        # hierarchy, skinning, morphs, animation sampling
    geometry_converter.py     # fit/scale/axis conversion, fixed point, triangle reduction
    texture_converter.py      # atlas packing, UV remap, A1B5G5R5, dithering
    animation_converter.py    # shape sampling and weight-key generation
    ps2_icn_writer.py         # .icn writer + RLE
    ps2_icn_reader.py         # .icn parser + shape-weight evaluation
    iconsys_writer.py         # icon.sys writer/reader, Shift-JIS titles, filename validation
    converter.py              # pipeline
    variants.py               # copy/delete icon variants (other clips, static pose, filenames)
    export_manager.py         # folder/ZIP export with read-back verification
  gui/                        # PySide6 + OpenGL 3.3 user interface
    main_window.py, project_panel.py, tabs.py, timeline.py, widgets.py
    preview_renderer.py       # viewport, PS2 lighting, comparison and browser simulation
  sample_models.py            # procedurally generated test GLBs
  cli.py                      # command line interface
tests/                        # pytest suite
```

## Tests

```bat
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

Optional extra suites:

* `PS2ICON_REFERENCE_DIR=<folder>` – every `.icn`/`.ico` in the folder is parsed and must re-serialise
  byte-identically (use icons extracted from your own saves).
* `PS2ICON_GLTF_SAMPLES=<folder>` – converts every `.glb` in the folder (e.g. the Khronos
  glTF-Sample-Assets).
* `PS2ICON_SKIP_GUI=1` – skip the GUI smoke test (needs a display with OpenGL 3.3).

## Building and releasing

`.github/workflows/build.yml` runs the tests and then builds standalone packages with PyInstaller on
Windows, Linux (Ubuntu 22.04) and macOS (Apple Silicon). Each package is started with `--selftest`
(imports everything and converts a sample) before it is uploaded. Every push to `main` attaches the
packages to the workflow run; pushing a tag such as `v1.0.0` also publishes them as a GitHub Release.

Build locally for your own OS:

```sh
python -m pip install -r requirements.txt pyinstaller
python packaging/build.py        # -> dist/Glb-to-Ps2MemoryIcon-<version>-<os>-<arch>.zip / .tar.gz
```

The website in `docs/` is served by GitHub Pages (*Settings → Pages → Deploy from a branch →
`main` / `docs`*).

## References

* Martin Åkesson, *PS2 Icon Format v0.5* (2003)
* ps2iconsys by Ghulbus (MIT): <https://github.com/ticky/ps2iconsys>
* mymc / mymc+ (`ps2icon.py`, `ps2iconsys.py`): <https://github.com/thestr4ng3r/mymcplus>
* icondumper2: <https://github.com/DISC-Manchester/PS2-ICON-PARSER>
* blender-ps2-icn: <https://github.com/techwritescode/blender-ps2-icn>
* PS2 Developer Wiki, *ICN Files*: <https://www.psdevwiki.com/ps2/ICN_Files>

These projects were studied to cross-check the file layout; no code was copied from them.
