"""Use an isolated Jupyter kernel in an existing, private Kaggle GPU session."""
import base64
import hashlib
from http.client import HTTPSConnection
import io
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
import uuid
import zipfile

import websocket


def connection_parts(url):
    target = urlsplit(url.strip())
    if (target.scheme != "https" or not re.fullmatch(r"kkb-[a-z0-9-]+\.jupyter-proxy\.kaggle\.net", target.netloc)
            or target.fragment or target.query or not re.fullmatch(r"/k/[0-9]+/[A-Za-z0-9_.=~-]{32,4096}/proxy/?", target.path)):
        raise ValueError("Expected a Kaggle Jupyter Server URL")
    return target.netloc, target.path.rstrip("/")


def bootstrap(root: Path):
    # Send only project Python sources and model settings. Never package local data or credentials.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((root / "src/posttrain").rglob("*.py")):
            if path.resolve().is_relative_to((root / "src/posttrain").resolve()):
                archive.write(path, path.relative_to(root).as_posix())
        archive.write(root / "configs/generation.hotpot.yaml", "configs/generation.hotpot.yaml")
    deps = []
    for name in ("qdrant", "api", "generation"):
        for line in (root / f"requirements-{name}.txt").read_text().splitlines():
            if line.strip() and not line.startswith(("#", "-r", "torch==", "pyarrow==", "orjson==")):
                deps.append(line.strip())
    payload = buf.getvalue()
    return f"""
import base64, hashlib, io, json, os, subprocess, sys, tempfile, zipfile
from IPython.display import display
from pathlib import Path
_bundle = base64.b64decode({base64.b64encode(payload)!r})
if hashlib.sha256(_bundle).hexdigest() != '{hashlib.sha256(payload).hexdigest()}':
    raise ValueError('Package mismatch')
_tmp = tempfile.TemporaryDirectory()
_root = Path(_tmp.name)
with zipfile.ZipFile(io.BytesIO(_bundle)) as z:
    z.extractall(_root)
_env = dict(os.environ, USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false",
            HF_HUB_DISABLE_XET="1", PYTHONPATH=str(_root / "src"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{deps!r}],
               cwd=_root, env=_env, check=True, capture_output=True)
_worker = subprocess.Popen([sys.executable, "-u", "-m", "posttrain.generate.live_worker"],
    cwd=_root, env=_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL, text=True, encoding="utf8")
def _turn(message=None):
    if message is not None:
        _worker.stdin.write(message + chr(10))
        _worker.stdin.flush()
    line = _worker.stdout.readline()
    if not line:
        raise RuntimeError("Inference worker stopped")
    display({{"application/json": json.loads(line)}}, raw=True)
_turn()
"""


class Notebook:
    def __init__(self, url):
        self.host, self.base = connection_parts(url)
        self.session = uuid.uuid4().hex
        self.kernel = self.socket = None
        self.last_contact = 0.0

    def start(self, root):
        http = HTTPSConnection(self.host, timeout=30)
        try:
            http.request("POST", self.base + "/api/kernels", b'{"name":"python3"}', {"Content-Type": "application/json"})
            response = http.getresponse()
            if response.status != 201:
                raise ConnectionRefusedError(response.status, "Kaggle could not start a kernel")
            kernel_id = str(uuid.UUID(json.loads(response.read(65536))["id"]))
        finally:
            http.close()
        self.kernel = self.base + "/api/kernels/" + kernel_id
        self.socket = websocket.create_connection(
            "wss://" + self.host + self.kernel + "/channels?session_id=" + self.session,
            timeout=25, suppress_origin=True, redirect_limit=0)
        return self._execute(bootstrap(root), time.monotonic() + 900)

    def turn(self, message, deadline):
        # Quoting the entire JSON string prevents text from becoming executable notebook code.
        return self._execute(f"_turn({json.dumps(message, allow_nan=False)!r})", deadline)

    def check_idle_connection(self):
        """Check an idle channel on demand, without running notebook code."""
        if time.monotonic() - self.last_contact < 45:
            return
        deadline = time.monotonic() + 3
        nonce = uuid.uuid4().bytes
        self.socket.settimeout(3)
        self.socket.ping(nonce)
        while (remaining := deadline - time.monotonic()) > 0:
            self.socket.settimeout(remaining)
            opcode, data = self.socket.recv_data(control_frame=True)
            if opcode == websocket.ABNF.OPCODE_CLOSE:
                break
            if opcode == websocket.ABNF.OPCODE_PONG and data == nonce:
                self.last_contact = time.monotonic()
                return
        raise ConnectionError("The notebook channel expired")

    def _execute(self, code, deadline):
        self.socket.settimeout(max(0.1, deadline - time.monotonic()))
        msg_id = uuid.uuid4().hex
        header = {"msg_id": msg_id, "session": self.session, "username": "hotpot",
                  "msg_type": "execute_request", "version": "5.3"}
        self.socket.send(json.dumps({"channel": "shell", "header": header, "metadata": {},
            "parent_header": {}, "content": {"code": code, "store_history": False, "silent": False,
                                              "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}}))
        result = None
        idle = replied = False
        while not (idle and replied):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Notebook timed out")
            self.socket.settimeout(remaining)
            raw = self.socket.recv()
            if not raw or len(raw) > 2_000_000:
                raise ValueError("Invalid notebook message")
            message = json.loads(raw)
            if message.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, content = message["header"]["msg_type"], message["content"]
            if kind == "execute_reply":
                if content["status"] != "ok":
                    raise RuntimeError("Notebook execution failed")
                replied = True
            elif kind == "status" and content["execution_state"] == "idle":
                idle = True
            elif kind == "display_data" and "application/json" in content["data"]:
                if result is not None:
                    raise ValueError("Duplicate notebook reply")
                result = content["data"]["application/json"]
        if not isinstance(result, dict):
            raise ValueError("Missing notebook reply")
        self.last_contact = time.monotonic()
        return result

    def close(self):
        try:
            if self.socket is not None:
                self.socket.close(timeout=2)
        finally:
            if self.kernel:
                http = HTTPSConnection(self.host, timeout=3)
                try:
                    http.request("DELETE", self.kernel)
                    http.getresponse().read(1024)
                finally:
                    http.close()
                    self.kernel = self.socket = None
            self.base = ""
