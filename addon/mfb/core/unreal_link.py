"""Talk to an Unreal Editor open on this computer, for Send to Unreal (no bpy).

Unreal's Python plugin can let another program run Python in the open editor ("remote execution", off until
Enable Remote Execution is turned on in the project's Plugins > Python settings). The protocol, as Unreal 5
defines it in PythonScriptRemoteExecution.cpp:

- every message is one UTF-8 JSON object: {"version": 1, "magic": "ue_py", "type", "source", "dest", "data"};
- the client finds editors by sending "ping" to a UDP multicast group (239.0.0.1:6766 by default); each editor
  answers "pong" with its user, machine, engine version, engine root, and the project's root and name;
- to run commands, the client listens on a TCP port and sends "open_connection" with that port to one editor,
  which connects to it; "command" messages then carry Python, and each "command_result" says whether it ran,
  what it returned, and what it logged;
- "close_connection" ends it.

Everything here stays on this computer: the multicast socket is bound to 127.0.0.1 with a time-to-live of 0, the
command port listens on 127.0.0.1 only, and an editor that answers from another address is ignored.
"""
from __future__ import annotations

import codecs
import json
import socket
import time
import uuid
from dataclasses import dataclass

PROTOCOL_VERSION = 1
MAGIC = "ue_py"
GROUP = ("239.0.0.1", 6766)     # Unreal's default Multicast Group Endpoint
BIND = "127.0.0.1"              # Unreal's default Multicast Bind Address: this computer only
TTL = 0                         # Unreal's default Multicast Time-To-Live: the packets don't leave this computer
EXEC_FILE = "ExecuteFile"       # run a script (several statements), or a file with arguments
EVAL_STATEMENT = "EvaluateStatement"

# characters a folder name in Unreal's content browser can't hold (FPaths::GetInvalidFileSystemChars and the
# package name rules: INVALID_LONGPACKAGE_CHARACTERS)
_BAD_FOLDER_CHARS = set('\\:*?"<>|\' ,.&!~@#$%^()[]{}=+;`')


class LinkError(Exception):
    """Why Send to Unreal can't reach an editor, or the editor's connection failed, in words for the user."""


@dataclass
class Editor:
    """An Unreal Editor that answered: its node id (a GUID) and what its pong said."""
    node_id: str
    user: str = ""
    machine: str = ""
    engine_version: str = ""
    engine_root: str = ""
    project_root: str = ""
    project_name: str = ""

    def label(self) -> str:
        version = self.engine_version.split("-")[0]
        return f"{self.project_name or 'no project'} (Unreal {version})" if version else self.project_name


def message(type_: str, source: str, dest: str = "", data=None) -> bytes:
    """One protocol message, as bytes."""
    obj = {"version": PROTOCOL_VERSION, "magic": MAGIC, "type": type_, "source": source}
    if dest:
        obj["dest"] = dest
    if data is not None:
        obj["data"] = data
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def parse(raw: bytes):
    """The message in `raw` as a dict, or None for anything that isn't one (another program's packet, a newer
    protocol version)."""
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(obj, dict) or obj.get("version") != PROTOCOL_VERSION or obj.get("magic") != MAGIC:
        return None
    if not isinstance(obj.get("type"), str) or not isinstance(obj.get("source"), str):
        return None
    return obj


def for_me(msg: dict, node_id: str) -> bool:
    """Whether `msg` is meant for `node_id`: not sent by it, and to it or to everyone (Unreal's own filter)."""
    return msg.get("source") != node_id and msg.get("dest") in (None, "", node_id)


def _shown(chars) -> str:
    """Characters as a message lists them: a space and control characters by name."""
    return " ".join("space" if c == " " else repr(c) if ord(c) < 32 else c for c in sorted(chars))


def folder_problem(folder: str) -> str:
    """Why `folder` can't be the Unreal content folder a character is sent to, or "". It must be under /Game/."""
    if not folder.startswith("/Game/") or folder.rstrip("/") == "/Game":
        return f"{folder or 'an empty folder'!r} isn't a folder under /Game/ (like /Game/MetaHumanForBlender)"
    parts = folder.rstrip("/").split("/")[2:]
    if any(not p for p in parts):
        return f"{folder!r} has an empty folder name in it (two / in a row)"
    bad = sorted({c for p in parts for c in p if c in _BAD_FOLDER_CHARS or ord(c) < 32})
    if bad:
        return f"{folder!r} holds characters Unreal doesn't allow in a folder name: {_shown(bad)}"
    if len(folder) > 200:
        return f"{folder!r} is longer than Unreal keeps folder paths"
    return ""


def asset_name_problem(name: str) -> str:
    """Why `name` can't name an Unreal asset, or ""."""
    if not name:
        return "an empty name"
    bad = sorted({c for c in name if c in _BAD_FOLDER_CHARS or c in "/" or ord(c) < 32})
    if bad:
        return f"{name!r} holds characters Unreal doesn't allow in an asset name: {_shown(bad)}"
    return ""


def choose(editors: list, project: str = ""):
    """The editor to send to: the one with `project` open (its name, case ignored), or with no project named,
    the only editor that has a project. Raises LinkError saying why there is none to choose."""
    with_project = [e for e in editors if e.project_name]
    if not with_project:
        raise LinkError("No Unreal Editor answered. Open your project in Unreal, turn on Enable Remote Execution "
                        "(Edit > Project Settings > Plugins > Python), and try again")
    names = ", ".join(sorted(e.project_name for e in with_project))
    if project:
        match = [e for e in with_project if e.project_name.lower() == project.lower()]
        if not match:
            raise LinkError(f"No Unreal Editor has {project} open (open: {names}). Open it in Unreal, or change "
                            f"Unreal Project")
        if len(match) > 1:
            raise LinkError(f"{len(match)} Unreal Editors have {project} open: close all but one")
        return match[0]
    if len(with_project) > 1:
        raise LinkError(f"Several Unreal Editors are open ({names}): type the one to send to in Unreal Project")
    return with_project[0]


def _multicast_socket(group=GROUP, bind=BIND, ttl=TTL) -> socket.socket:
    """A UDP socket on Unreal's multicast group, on this computer only. LinkError if the system refuses it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        sock.bind((bind, group[1]))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(bind))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                        socket.inet_aton(group[0]) + socket.inet_aton(bind))
    except OSError as exc:
        sock.close()
        raise LinkError(f"Can't listen for Unreal on {bind}:{group[1]} ({exc.strerror or exc})") from exc
    return sock


def discover(wait: float = 1.0, group=GROUP, bind=BIND, ttl=TTL, node_id: str = "") -> list:
    """The Unreal Editors with remote execution on that answer within `wait` seconds, by project name."""
    node_id = node_id or str(uuid.uuid4())
    sock = _multicast_socket(group, bind, ttl)
    found = {}
    try:
        sock.settimeout(0.1)
        end = time.monotonic() + wait
        next_ping = 0.0
        while time.monotonic() < end:
            now = time.monotonic()
            if now >= next_ping:
                try:
                    sock.sendto(message("ping", node_id), group)
                except OSError as exc:
                    raise LinkError(f"Can't reach Unreal on {group[0]}:{group[1]} ({exc.strerror or exc})") from exc
                next_ping = now + 0.5
            try:
                raw, addr = sock.recvfrom(65536)
            except (socket.timeout, ConnectionResetError):
                continue
            msg = parse(raw)
            if not msg or msg["type"] != "pong" or not for_me(msg, node_id) or not _local(addr[0]):
                continue
            data = msg.get("data") if isinstance(msg.get("data"), dict) else {}
            found[msg["source"]] = Editor(msg["source"], **{k: str(data.get(k) or "") for k in (
                "user", "machine", "engine_version", "engine_root", "project_root", "project_name")})
    finally:
        sock.close()
    return sorted(found.values(), key=lambda e: (e.project_name.lower(), e.node_id))


def _local(address: str) -> bool:
    return address.startswith("127.") or address == "::1"


class Connection:
    """A command connection to one editor. Use as a context manager:

        with Connection(editor) as link:
            result = link.run("print('hi')")

    `cancelled`, a callable, is asked while waiting; when it returns True the wait stops with LinkError (the
    editor still finishes what it was running).
    """

    def __init__(self, editor: Editor, group=GROUP, bind=BIND, ttl=TTL, accept_timeout: float = 10.0,
                 cancelled=None):
        self.editor = editor
        self.group, self.bind, self.ttl = group, bind, ttl
        self.accept_timeout = accept_timeout
        self.cancelled = cancelled or (lambda: False)
        self.node_id = str(uuid.uuid4())
        self._udp = self._listen = self._channel = None
        self._text = ""
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")

    def __enter__(self):
        try:
            self.open()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def open(self):
        self._udp = _multicast_socket(self.group, self.bind, self.ttl)
        self._listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        self._listen.bind((self.bind, 0))           # any free port, on this computer only
        self._listen.listen(1)
        self._listen.settimeout(0.5)
        port = self._listen.getsockname()[1]
        end = time.monotonic() + self.accept_timeout
        next_ask = 0.0
        while True:
            if self.cancelled():
                raise LinkError("Stopped")
            now = time.monotonic()
            if now >= end:
                raise LinkError(f"Unreal ({self.editor.label()}) didn't connect back within "
                                f"{self.accept_timeout:g} s: is it busy, or was it closed?")
            if now >= next_ask:
                self._udp.sendto(message("open_connection", self.node_id, self.editor.node_id,
                                         {"command_ip": self.bind, "command_port": port}), self.group)
                next_ask = now + 2.0
            try:
                channel, addr = self._listen.accept()
            except socket.timeout:
                continue
            if not _local(addr[0]):
                channel.close()
                continue
            self._channel = channel
            self._channel.settimeout(0.5)
            return

    def close(self):
        if self._udp is not None:
            try:
                self._udp.sendto(message("close_connection", self.node_id, self.editor.node_id), self.group)
            except OSError:
                pass
        for sock in (self._channel, self._listen, self._udp):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._udp = self._listen = self._channel = None

    def run(self, command: str, exec_mode: str = EXEC_FILE, unattended: bool = True, timeout: float = 0) -> dict:
        """Run `command` in the editor. Returns the command_result's data: success, result, and output (a list
        of {"type": Info|Warning|Error, "output": text}). timeout: seconds to wait, 0 for as long as it takes."""
        if self._channel is None:
            raise LinkError("Not connected to Unreal")
        self._channel.sendall(message("command", self.node_id, self.editor.node_id,
                                      {"command": command, "unattended": unattended, "exec_mode": exec_mode}))
        end = time.monotonic() + timeout if timeout else None
        while True:
            msg = self._next_message(end)
            if msg["type"] == "command_result" and for_me(msg, self.node_id):
                data = msg.get("data")
                if not isinstance(data, dict):
                    raise LinkError("Unreal sent a result Send to Unreal can't read")
                return data

    def _next_message(self, end) -> dict:
        """The next protocol message on the channel (anything else in the stream is skipped)."""
        decoder = json.JSONDecoder()
        while True:
            text = self._text.lstrip()
            if text:
                try:
                    obj, used = decoder.raw_decode(text)
                except ValueError:
                    obj, used = None, 0      # not all of it yet
                if obj is not None:
                    self._text = text[used:]
                    msg = parse(json.dumps(obj).encode("utf-8"))
                    if msg is not None:
                        return msg
                    continue
            if self.cancelled():
                raise LinkError("Stopped waiting for Unreal: it may still be importing")
            if end is not None and time.monotonic() > end:
                raise LinkError("Unreal didn't answer in time")
            try:
                part = self._channel.recv(65536)
            except socket.timeout:
                continue
            except OSError as exc:
                raise LinkError(f"The connection to Unreal broke ({exc.strerror or exc})") from exc
            if not part:
                raise LinkError("Unreal closed the connection before it answered (was the editor closed?)")
            self._text += self._utf8.decode(part)     # a character cut between reads waits for the rest


def errors(result: dict) -> list:
    """The Error lines of a command_result's output."""
    return [str(o.get("output", "")).strip() for o in result.get("output") or []
            if isinstance(o, dict) and o.get("type") == "Error" and str(o.get("output", "")).strip()]


def run_script_command(script_path: str, function: str, *args) -> str:
    """Python, for EXEC_FILE, that loads `script_path` as a module and calls `function(*args)` (strings, numbers,
    lists or dicts). Paths and values are written as JSON literals, which Python reads as the same values."""
    call_args = ", ".join(f"json.loads({json.dumps(json.dumps(a))})" for a in args)
    return ("import importlib.util, json, sys\n"
            f"_p = json.loads({json.dumps(json.dumps(str(script_path)))})\n"
            "_s = importlib.util.spec_from_file_location('mfb_unreal_sync', _p)\n"
            "_m = importlib.util.module_from_spec(_s)\n"
            "sys.modules['mfb_unreal_sync'] = _m\n"
            "_s.loader.exec_module(_m)\n"
            f"_m.{function}({call_args})\n")
