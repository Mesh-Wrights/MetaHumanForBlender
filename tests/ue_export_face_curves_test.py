"""Test of the Unreal script ue/mfb_export_face_curves.py outside Unreal, with a stand-in `unreal` module, and of
the round trip of its file through the add-on's reader (core/anim_import.py).

python tests/ue_export_face_curves_test.py <out folder>
"""
import json
import sys
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401
from mfb.core import anim_import as A  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "tests" / "out" / "ue_export_face_curves")
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    text = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + text if text else ''}")


class Seq:
    def __init__(self, name, length, frames, curves):
        self.name, self.length, self.frames, self.curves = name, length, frames, curves

    def get_name(self):
        return self.name


logged = []
unreal = types.ModuleType("unreal")
unreal.RawCurveTrackTypes = types.SimpleNamespace(RCT_FLOAT=0)
unreal.AnimSequence = Seq
unreal.AnimationLibrary = types.SimpleNamespace(
    get_animation_curve_names=lambda s, kind: list(s.curves),
    get_sequence_length=lambda s: s.length,
    get_num_frames=lambda s: s.frames,
    get_float_keys=lambda s, n: s.curves[n])
selected = []
unreal.EditorUtilityLibrary = types.SimpleNamespace(get_selected_assets=lambda: selected)
unreal.log = lambda m: logged.append(("log", m))
unreal.log_error = lambda m: logged.append(("error", m))
sys.modules["unreal"] = unreal
sys.path.insert(0, str(ROOT / "addon" / "mfb" / "ue"))
import mfb_export_face_curves as X  # noqa: E402

try:
    check("keys sampled linearly, held at both ends",
          all(abs(a - b) < 1e-9 for a, b in zip(X.sample([0.1, 0.3], [0.0, 1.0], [0.0, 0.1, 0.2, 0.3, 0.5]),
                                                  [0.0, 0.0, 0.5, 1.0, 1.0])))
    check("a curve with no key is 0", X.sample([], [], [0, 1]) == [0.0, 0.0])
    fps, at = X.frame_times(2.0, 60)
    check("a 2 s sequence of 60 frames: 30 fps, 61 frame times", fps == 30.0 and len(at) == 61 and at[-1] == 2.0)

    seq = Seq("Talk", 1.0, 30, {"CTRL_expressions_jawOpen": ([0.0, 0.5, 1.0], [0.0, 1.0, 0.0]),
                                "CTRL_expressions_mouthFunnelUL": ([0.25], [0.4]),
                                "head_cm1_color": ([0.0], [1.0])})
    data = X.face_curves(seq)
    check("only the face's control curves are written",
          sorted(data["curves"]) == ["CTRL_expressions_jawOpen", "CTRL_expressions_mouthFunnelUL"])
    selected[:] = [seq, Seq("NoFace", 1.0, 30, {"head_cm1_color": ([0.0], [1.0])})]
    X.main(str(out))
    path = out / "Talk_face_curves.json"
    check("main writes a file per sequence and says when one has no face curve",
          path.exists() and any(k == "error" and "NoFace" in m for k, m in logged))
    fps, times, curves = A.load_face_curves(path)
    check("the add-on reads it back", fps == 30.0 and len(times) == 31
          and abs(curves["CTRL_expressions_jawOpen"][15] - 1.0) < 1e-6, curves["CTRL_expressions_jawOpen"][13:17])
    check("it is also a file the Unreal import script reads (format and version)",
          json.loads(path.read_text())["format"] == "mfb_face_curves" and data["version"] == 1)
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
