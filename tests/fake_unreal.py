"""A stand-in for an Unreal Editor, for the Send to Unreal tests (#94). No Unreal needed.

- `install()` puts a stand-in `unreal` module in sys.modules: the parts of Unreal's Python API that
  addon/mfb/ue/mfb_unreal_sync.py and mfb_import_face_curves.py use, acting on a `Project` (assets by path,
  unsaved packages, open asset editors) and recording what happens.
- `FakeEditor` answers Unreal's Python remote execution protocol (as PythonScriptRemoteExecution.cpp defines it):
  "pong" to a "ping", connecting back on "open_connection", and running each "command" with exec(), returning a
  "command_result" with what it logged.

The tests use their own multicast port, so a real Unreal Editor that is open isn't disturbed.
"""
from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import threading
import time
import traceback
import types
import uuid
from pathlib import Path


# --------------------------------------------------------------------------- the project and its assets

class Asset:
    def __init__(self, project, path):
        self.project, self.path = project, path

    def get_name(self):
        return self.path.rsplit("/", 1)[-1]

    def get_path_name(self):
        return f"{self.path}.{self.get_name()}"

    def get_editor_property(self, name):
        return getattr(self, name)

    def set_editor_property(self, name, value):
        setattr(self, name, value)


class Skeleton(Asset):
    pass


class DNAAsset(Asset):
    pass


class DNAAssetUserData(Asset):
    """What Unreal 5.9 puts on the mesh instead: not a DNAAsset."""


class SkeletalMesh(Asset):
    def __init__(self, project, path, skeleton):
        super().__init__(project, path)
        self.skeleton, self.dna, self.imports = skeleton, None, 0

    def get_asset_user_data_of_class(self, cls):
        return self.dna if isinstance(self.dna, cls) else None


class AnimSequence(Asset):
    """Curves ({name: [(time, value)]}), length, frames, saves."""

    def __init__(self, project, path, skeleton):
        super().__init__(project, path)
        self.skeleton, self.curves, self.length, self.frames, self.saves = skeleton, {}, 0.0, 0, 0
        self.controller = types.SimpleNamespace(open_bracket=lambda *a: None, close_bracket=lambda *a: None,
                                                set_number_of_frames=self._set_frames)

    def _set_frames(self, n, _undo):
        fps = self.frames / self.length if self.length > 0 and self.frames else 30.0
        self.frames, self.length = n, n / fps


class Other(Asset):
    """Any other kind of asset (a static mesh, a material)."""


class Project:
    """What an editor has open: assets by package path, unsaved packages, assets open in an editor, and a record
    of the imports, DNA, saves and closed editors."""

    def __init__(self, name="FakeProject", root="", dna_class=DNAAsset):
        self.name, self.root = name, root
        self.dna_class = dna_class     # what a mesh holds its DNA in; DNAAssetUserData: as Unreal 5.9
        self.assets: dict = {}
        self.dirty: set = set()
        self.edited: set = set()
        self.closed: list = []
        self.fbx_imports: list = []
        self.dna: list = []
        self.saved_dirs: list = []
        self.log: list = []
        self.import_delay = 0.0
        self.keep_dna = True           # False: Unreal leaves the DNA off the mesh (no RigLogic)
        self.make_mesh = True          # False: an FBX import that makes no skeletal mesh

    def asset(self, path):
        return self.assets.get(path)


# --------------------------------------------------------------------------- the `unreal` module

def make_module(project: Project):
    u = types.ModuleType("unreal")
    u.SkeletalMesh, u.Skeleton, u.AnimSequence, u.DNAAsset = SkeletalMesh, Skeleton, AnimSequence, DNAAsset
    if project.dna_class is DNAAssetUserData:
        u.DNAAssetUserData = DNAAssetUserData
    u.Text = str
    u.FrameNumber = int
    u.RawCurveTrackTypes = types.SimpleNamespace(RCT_FLOAT="float")
    u.ScopedEditorTransaction = lambda _label: contextlib.nullcontext()
    u.log = lambda m: project.log.append(("Info", str(m)))
    u.log_warning = lambda m: project.log.append(("Warning", str(m)))
    u.log_error = lambda m: project.log.append(("Error", str(m)))

    class Package:
        def __init__(self, name):
            self.name = name

        def get_name(self):
            return self.name

    u.EditorLoadingAndSavingUtils = types.SimpleNamespace(
        get_dirty_content_packages=lambda: [Package(p) for p in sorted(project.dirty)])

    def save_directory(folder, only_if_is_dirty=True, recursive=True):
        project.saved_dirs.append(folder)
        project.dirty = {p for p in project.dirty if not p.startswith(folder + "/")}
        return True

    def save_loaded_asset(asset, only_if_is_dirty=True):
        if isinstance(asset, AnimSequence):
            asset.saves += 1
        project.dirty.discard(asset.path)
        return True

    u.EditorAssetLibrary = types.SimpleNamespace(
        does_asset_exist=lambda p: p.split(".")[0] in project.assets,
        load_asset=lambda p: project.assets.get(p.split(".")[0]),
        save_directory=save_directory, save_loaded_asset=save_loaded_asset)

    class AssetEditorSubsystem:
        @staticmethod
        def get_all_edited_assets():
            return [project.assets[p] for p in sorted(project.edited) if p in project.assets]

        @staticmethod
        def close_all_editors_for_asset(asset):
            if asset.path in project.edited:
                project.edited.discard(asset.path)
                project.closed.append(asset.path)

    u.AssetEditorSubsystem = AssetEditorSubsystem
    u.get_editor_subsystem = lambda cls: cls()

    class AssetImportTask:
        def __init__(self):
            self.props = {"imported_object_paths": []}

        def set_editor_property(self, k, v):
            self.props[k] = v

        def get_editor_property(self, k):
            return self.props.get(k)

    class AnimSequenceFactory:
        def __init__(self):
            self.target_skeleton = None

        def set_editor_property(self, k, v):
            setattr(self, k, v)

    class Tools:
        @staticmethod
        def import_asset_tasks(tasks):
            for t in tasks:
                p = t.props
                assert p.get("automated") and p.get("replace_existing")
                src = Path(p["filename"])
                if not src.is_file():
                    raise RuntimeError(f"no file {src}")
                time.sleep(project.import_delay)
                name = p.get("destination_name") or src.stem
                folder = p["destination_path"]
                project.fbx_imports.append((str(src), folder, name))
                if not project.make_mesh:
                    continue
                path, skel_path = f"{folder}/{name}", f"{folder}/{name}_Skeleton"
                skel = project.assets.get(skel_path) or Skeleton(project, skel_path)
                project.assets[skel_path] = skel
                mesh = project.assets.get(path)
                if not isinstance(mesh, SkeletalMesh):
                    mesh = SkeletalMesh(project, path, skel)
                    project.assets[path] = mesh
                mesh.imports += 1
                mesh.dna = None                 # a reimport builds the mesh again, without its DNA
                project.dirty |= {path, skel_path}
                p["imported_object_paths"] = [mesh.get_path_name(), skel.get_path_name()]

        @staticmethod
        def create_asset(name, folder, cls, factory):
            assert cls is AnimSequence
            path = f"{folder}/{name}"
            assert path not in project.assets, f"{path} exists"
            seq = AnimSequence(project, path, factory.target_skeleton)
            project.assets[path] = seq
            project.dirty.add(path)
            return seq

    u.AssetImportTask = AssetImportTask
    u.AnimSequenceFactory = AnimSequenceFactory
    u.AssetToolsHelpers = types.SimpleNamespace(get_asset_tools=lambda: Tools)

    def import_skeletal_mesh_dna(path, mesh):
        if not Path(path).is_file():
            raise RuntimeError(f"no file {path}")
        mesh.dna = project.dna_class(project, mesh.path + ":DNA") if project.keep_dna else None
        project.dna.append((Path(path).name, mesh.path))
        project.dirty.add(mesh.path)

    u.DNAImporterLibrary = types.SimpleNamespace(import_skeletal_mesh_dna=import_skeletal_mesh_dna)

    class AnimationLibrary:
        get_sequence_length = staticmethod(lambda seq: seq.length)
        get_num_frames = staticmethod(lambda seq: seq.frames)
        does_curve_exist = staticmethod(lambda seq, name, _t: name in seq.curves)
        get_animation_curve_names = staticmethod(lambda seq, _t: list(seq.curves))

        @staticmethod
        def remove_curve(seq, name, _undo):
            del seq.curves[name]

        @staticmethod
        def add_curve(seq, name, _t, _undo):
            seq.curves[name] = []

        @staticmethod
        def add_float_curve_keys(seq, name, times, values):
            seq.curves[name] = list(zip(times, values))

    u.AnimationLibrary = AnimationLibrary
    return u


def install(project: Project):
    """Put the stand-in `unreal` module for `project` in sys.modules (and return it)."""
    mod = make_module(project)
    sys.modules["unreal"] = mod
    return mod


# --------------------------------------------------------------------------- the remote execution side

MAGIC, VERSION = "ue_py", 1


def _msg(type_, source, dest="", data=None) -> bytes:
    obj = {"version": VERSION, "magic": MAGIC, "type": type_, "source": source}
    if dest:
        obj["dest"] = dest
    if data is not None:
        obj["data"] = data
    return json.dumps(obj).encode("utf-8")


def multicast_works(group, bind="127.0.0.1") -> bool:
    """Whether this system delivers multicast on `bind` (some CI containers don't)."""
    a = b = None
    try:
        a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        a.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        a.bind((bind, group[1]))
        a.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(group[0]) + socket.inet_aton(bind))
        a.settimeout(1.0)
        b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        b.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(bind))
        b.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0)
        b.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        b.sendto(b"probe", group)
        return a.recv(64) == b"probe"
    except OSError:
        return False
    finally:
        for s in (a, b):
            if s is not None:
                s.close()


class FakeEditor:
    """An editor on the multicast `group` with `project` open. start() / stop(), or use as a context manager.

    commands: what each "command" asked (exec_mode, command). With `unreal_module`, commands run with it as
    `unreal`; answer_pings=False makes an editor that is open but doesn't answer (remote execution off);
    connect_back=False one that answers but never connects for commands.
    """

    def __init__(self, project: Project, group, bind="127.0.0.1", answer_pings=True, connect_back=True,
                 unreal_module=None):
        self.project, self.group, self.bind = project, group, bind
        self.answer_pings, self.connect_back = answer_pings, connect_back
        self.unreal_module = unreal_module
        self.node_id = str(uuid.uuid4())
        self.commands: list = []
        self.connections = 0
        self._stop = threading.Event()
        self._thread = None
        self._udp = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def start(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.bind, self.group[1]))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(self.bind))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                     socket.inet_aton(self.group[0]) + socket.inet_aton(self.bind))
        s.settimeout(0.1)
        self._udp = s
        self._thread = threading.Thread(target=self._loop, daemon=True, name="fake-unreal")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)
        if self._udp is not None:
            self._udp.close()

    def _pong(self):
        return {"user": "tester", "machine": socket.gethostname(), "engine_version": "5.7.0-0+UE5",
                "engine_root": "C:/UE_5.7/Engine", "project_root": self.project.root,
                "project_name": self.project.name}

    def _loop(self):
        while not self._stop.is_set():
            try:
                raw, _addr = self._udp.recvfrom(65536)
            except (socket.timeout, OSError):
                continue
            try:
                msg = json.loads(raw.decode("utf-8"))
            except ValueError:
                continue
            if msg.get("source") == self.node_id or msg.get("magic") != MAGIC:
                continue
            if msg.get("type") == "ping" and self.answer_pings:
                self._udp.sendto(_msg("pong", self.node_id, msg["source"], self._pong()), self.group)
            elif msg.get("type") == "open_connection" and msg.get("dest") == self.node_id and self.connect_back:
                data = msg.get("data") or {}
                self._serve(msg["source"], data["command_ip"], data["command_port"])

    def _serve(self, client, ip, port):
        """Connect to the client and run its commands until it closes."""
        self.connections += 1
        with socket.create_connection((ip, port), timeout=5) as c:
            c.settimeout(0.2)
            buf, dec = "", json.JSONDecoder()
            while not self._stop.is_set():
                try:
                    part = c.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not part:
                    return
                buf += part.decode("utf-8")
                while buf.strip():
                    try:
                        msg, used = dec.raw_decode(buf.lstrip())
                    except ValueError:
                        break
                    buf = buf.lstrip()[used:]
                    if msg.get("type") == "command" and msg.get("dest") == self.node_id:
                        c.sendall(_msg("command_result", self.node_id, client, self._run(msg["data"])))

    def _run(self, data) -> dict:
        self.commands.append((data.get("exec_mode"), data.get("command")))
        before = len(self.project.log)
        out = io.StringIO()
        ok, result = True, "None"
        saved = sys.modules.get("unreal")
        if self.unreal_module is not None:
            sys.modules["unreal"] = self.unreal_module
        try:
            with contextlib.redirect_stdout(out):
                if data.get("exec_mode") == "EvaluateStatement":
                    result = repr(eval(data["command"], {}))
                else:
                    exec(compile(data["command"], "<remote>", "exec"), {"__name__": "__remote__"})
        except Exception:
            ok, result = False, traceback.format_exc()
            self.project.log.append(("Error", result))
        finally:
            if saved is not None:
                sys.modules["unreal"] = saved
        output = [{"type": "Info", "output": line} for line in out.getvalue().splitlines()]
        output += [{"type": t, "output": m} for t, m in self.project.log[before:]]
        return {"success": ok, "command": data.get("command"), "result": result, "output": output}
