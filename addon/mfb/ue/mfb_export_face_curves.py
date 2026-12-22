"""Unreal Editor script: write the face curves of Animation Sequences to files MetaHuman for Blender imports.

Select one or more Animation Sequences of a MetaHuman face in the Content Browser, then in the Output Log, with
the command box set to Cmd, run
    py "<path>/mfb_export_face_curves.py" "<folder>"
(or, with the box set to Python, the same line without "py"). Each sequence's CTRL_expressions_* curves are
written to <folder>/<sequence>_face_curves.json, sampled on every frame of the sequence (linear between its keys).
In Blender, Export to Unreal > Import Animation reads the file onto the character's face (Raw Attributes).
The body is exported the usual way: right-click the sequence > Asset Actions > Export, FBX.

From other scripts: import this file and call face_curves(sequence) for the file's data.
"""
import json
import math
import os
import sys

import unreal

FORMAT, VERSION = "mfb_face_curves", 1     # as mfb_import_face_curves.py and the add-on read them
PREFIX = "CTRL_expressions_"
USAGE = 'Usage: py "<path>/mfb_export_face_curves.py" "<folder to write to>"'


def sample(times, values, at):
    """Linear interpolation of keys (times increasing) at the times `at`; held before the first key and after the
    last; 0 with no key."""
    if not times:
        return [0.0 for _ in at]
    out, k = [], 0
    for t in at:
        while k + 1 < len(times) and times[k + 1] <= t:
            k += 1
        if t <= times[0]:
            out.append(float(values[0]))
        elif k + 1 >= len(times):
            out.append(float(values[-1]))
        else:
            t0, t1 = times[k], times[k + 1]
            w = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            out.append(float(values[k] + (values[k + 1] - values[k]) * w))
    return out


def frame_times(length: float, frames: int):
    """(fps, the time of each frame) of a sequence `length` seconds long with `frames` frames."""
    fps = frames / length if length > 0 and frames > 0 else 30.0
    count = int(math.floor(length * fps + 1e-6)) + 1
    return fps, [round(i / fps, 6) for i in range(count)]


def face_curves(seq) -> dict:
    """The face curves file's data for an Animation Sequence. ValueError when it has no face curve."""
    lib = unreal.AnimationLibrary
    names = [str(n) for n in lib.get_animation_curve_names(seq, unreal.RawCurveTrackTypes.RCT_FLOAT)]
    names = sorted(n for n in names if n.startswith(PREFIX))
    if not names:
        raise ValueError(f"{seq.get_name()} has no {PREFIX}* curve")
    fps, at = frame_times(lib.get_sequence_length(seq), lib.get_num_frames(seq))
    curves = {}
    for name in names:
        times, values = lib.get_float_keys(seq, name)
        curves[name] = [round(v, 6) for v in sample(list(times), list(values), at)]
    return {"format": FORMAT, "version": VERSION, "fps": fps, "frame_start": 0, "frame_end": len(at) - 1,
            "times": at, "curves": curves}


def main(folder: str) -> None:
    seqs = [a for a in unreal.EditorUtilityLibrary.get_selected_assets() if isinstance(a, unreal.AnimSequence)]
    if not seqs:
        unreal.log_error("Select an Animation Sequence in the Content Browser first")
        return
    if not os.path.isdir(folder):
        unreal.log_error(f"{folder} isn't a folder")
        return
    for seq in seqs:
        try:
            data = face_curves(seq)
        except ValueError as exc:
            unreal.log_error(str(exc))
            continue
        path = os.path.join(folder, f"{seq.get_name()}_face_curves.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        unreal.log(f"Wrote {len(data['curves'])} face curves over {len(data['times'])} frames to {path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        unreal.log_error(USAGE)
    else:
        main(sys.argv[1])
