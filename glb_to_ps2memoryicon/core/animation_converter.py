"""Animation conversion: samples a glTF animation (skeletal, node or morph) into
PS2 icon morph shapes and builds the icon's frame/key weight curves.

PS2 icons animate by blending between a small number of complete vertex
"shapes".  Every glTF animation - whatever its type - is therefore baked by
evaluating the scene at evenly spaced times; each sample becomes one shape.

Key encoding
------------
For every shape one frame record is written whose keys hold that shape's blend
weight on a shared time grid ("slots").  At each slot exactly one shape has
weight 1 and all others 0, so the weights always sum to 1 and linear
interpolation between slots produces a smooth morph from one shape to the next.
A closing key at ``frame_length`` repeats the first slot so the curve wraps
seamlessly for looping playback.

Timing: key times and ``frame_length`` are expressed in animation ticks.  The
exact rate at which the PS2 browser advances ticks is not publicly documented;
``ticks_per_second`` (default 60, i.e. one tick per NTSC field) is an assumption
that only affects how seconds in the UI map to ticks.  The value can be tuned.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .glb_importer import AnimationData
from .ps2_icn_writer import AnimFrame, IcnAnimation


@dataclass
class AnimationSettings:
    enabled: bool = True              # False -> static icon
    clip_index: int = 0
    shape_count: int = 6              # number of morph shapes to sample
    start_time: float | None = None   # seconds, None = clip start
    end_time: float | None = None     # seconds, None = clip end
    loop_mode: str = "loop"           # "loop" | "pingpong"
    duration: float | None = None     # seconds per cycle at speed 1.0 (None = clip length)
    speed: float = 1.0                # written to the anim_speed field
    ticks_per_second: float = 60.0
    static_time: float = 0.0          # pose time used for static icons


def sample_times(clip: AnimationData | None, settings: AnimationSettings) -> np.ndarray:
    if clip is None or not settings.enabled or settings.shape_count <= 1:
        return np.array([settings.static_time if clip is not None else 0.0])
    start = clip.start if settings.start_time is None else settings.start_time
    end = clip.end if settings.end_time is None else settings.end_time
    if end <= start:
        return np.array([start])
    n = int(settings.shape_count)
    if settings.loop_mode == "pingpong":
        # endpoints included: playback goes 0..n-1 then back down
        return np.linspace(start, end, n)
    # looping: the last shape blends back into the first, so do not sample the end
    # (it equals the start for a properly looping clip)
    return start + (end - start) * np.arange(n) / n


def shape_sequence(n_shapes: int, loop_mode: str) -> list[int]:
    if n_shapes <= 1:
        return [0]
    if loop_mode == "pingpong":
        return list(range(n_shapes)) + list(range(n_shapes - 2, 0, -1))
    return list(range(n_shapes))


def frame_length_ticks(clip: AnimationData | None, settings: AnimationSettings) -> int:
    if clip is None:
        return 1
    start = clip.start if settings.start_time is None else settings.start_time
    end = clip.end if settings.end_time is None else settings.end_time
    dur = settings.duration if settings.duration else max(end - start, 0.0)
    if settings.loop_mode == "pingpong" and not settings.duration:
        dur *= 2
    return max(1, int(round(dur * settings.ticks_per_second)))


def build_icn_animation(n_shapes: int, settings: AnimationSettings, frame_length: int) -> IcnAnimation:
    if n_shapes <= 1 or not settings.enabled:
        return IcnAnimation(frame_length=1, anim_speed=1.0, play_offset=0,
                            frames=[AnimFrame(0, [(0.0, 1.0)])])
    seq = shape_sequence(n_shapes, settings.loop_mode)
    k = len(seq)
    length = float(frame_length)
    slot_times = [length * i / k for i in range(k)] + [length]
    slot_shapes = seq + [seq[0]]
    frames = []
    for s in range(n_shapes):
        keys = [(float(t), 1.0 if sh == s else 0.0) for t, sh in zip(slot_times, slot_shapes)]
        frames.append(AnimFrame(s, keys))
    return IcnAnimation(frame_length=int(frame_length), anim_speed=float(settings.speed),
                        play_offset=0, frames=frames)


def playback_seconds(anim: IcnAnimation, ticks_per_second: float) -> float:
    speed = anim.anim_speed if anim.anim_speed > 0 else 1.0
    return anim.frame_length / (ticks_per_second * speed)
