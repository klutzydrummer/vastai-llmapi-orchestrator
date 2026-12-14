#!/usr/bin/env python3
"""Offline tests for the Strata engine backend (fetch_model, boot.sh, router, smoke_test, deploy)."""

import hashlib
import http.server
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))
sys.path.insert(0, os.path.join(ROOT, "deploy"))

passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}" + (f": {detail}" if detail else ""))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHFHub:
    """Minimal Hugging Face Hub server supporting LFS and non-LFS paths-info + resolve."""

    def __init__(self, files):
        # files: {(repo, path): (bytes, is_lfs)}
        self.files = files
        self.port = free_port()
        files_ref = self.files

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                # /api/models/<repo>/paths-info/<rev>
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n).decode()
                qs = urllib.parse.parse_qs(body)
                req_paths = qs.get("paths", [])
                prefix = "/api/models/"
                rest = self.path[len(prefix):]
                repo, _ = rest.split("/paths-info/", 1)
                repo = urllib.parse.unquote(repo)
                out = []
                for p in req_paths:
                    item = files_ref.get((repo, p))
                    if item is None:
                        continue
                    data, is_lfs = item
                    if is_lfs:
                        out.append({
                            "type": "file",
                            "path": p,
                            "size": len(data),
                            "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)},
                        })
                    else:
                        out.append({
                            "type": "file",
                            "path": p,
                            "size": len(data),
                            "oid": git_blob_sha1(data),
                        })
                raw = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                # /<repo>/resolve/<rev>/<path>
                parts = self.path.lstrip("/").split("/resolve/", 1)
                repo = urllib.parse.unquote(parts[0])
                _, path = parts[1].split("/", 1)
                path = urllib.parse.unquote(path)
                item = files_ref.get((repo, path))
                if item is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                data, _ = item
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


FAKE_STRATA_SERVER_SCRIPT = """#!/usr/bin/env python3
import argparse, http.server, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--no-api-key", action="store_true")
ap.add_argument("--ready-file", default="")
a = ap.parse_args()
if a.engine != "strata":
    sys.exit(f"expected --engine strata, got {a.engine!r}")

with open(a.config) as f:
    cfg = json.load(f)

if a.ready_file:
    with open(a.ready_file, "w") as f:
        f.write("ready\\n")

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            ids = [cfg["model_name"]] + list(cfg.get("aliases") or [])
            self._send(200, {"object": "list", "data": [{"id": i} for i in ids]})
        else:
            self._send(404, {"error": "not found"})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode() or "{}")
        if self.path == "/v1/chat/completions":
            self._send(200, {
                "id": "chatcmpl-strata-test",
                "model": body.get("model") or cfg["model_name"],
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "pong"},
                    "finish_reason": "stop",
                }],
            })
        else:
            self._send(404, {"error": "not found"})

http.server.ThreadingHTTPServer((a.host, a.port), H).serve_forever()
"""


def test_fetch_strata_files():
    repo = "nokeepai/Qwen4-35B-A3B-Unbound-Strata"
    files = {
        (repo, "Qwen4-35B-A3B-Unbound-Balanced.strata"): (b"STRATA01" + b"\x11" * 1024, True),
        (repo, "Qwen4-35B-A3B-PLE-Q4.gguf"): (b"GGUF\x03\x00\x00\x00" + b"\x22" * 512, True),
        (repo, "Qwen4-35B-A3B-Unbound-MTP.strata"): (b"STRATA01" + b"\x33" * 256, True),
        (repo, "tokenizer/tokenizer.json"): (b'{"version":"1.0"}', True),
        (repo, "tokenizer/chat_template.jinja"): (b"{{ messages }}", False),
        (repo, "bad.gguf"): (b"NOPE" + b"\x00" * 64, True),
    }
    with FakeHFHub(files) as hub, tempfile.TemporaryDirectory() as tmp:
        paths_env = os.path.join(tmp, "paths.env")
        env = dict(os.environ, **{
            "HF_ENDPOINT": hub.url,
            "MODELS_DIR": os.path.join(tmp, "models"),
            "PATHS_ENV": paths_env,
            "DOWNLOAD_METHOD": "direct",
            "MIN_FREE_GB_AFTER": "0",
            "MODEL_REPO": repo,
            "MODEL_FILE": "Qwen4-35B-A3B-Unbound-Balanced.strata",
            "MODEL_REVISION": "v1.4",
            "STRATA_PLE_FILE": "Qwen4-35B-A3B-PLE-Q4.gguf",
            "STRATA_MTP_FILE": "Qwen4-35B-A3B-Unbound-MTP.strata",
            "STRATA_TOKENIZER_FILES": "tokenizer/tokenizer.json,tokenizer/chat_template.jinja",
        })
        r = subprocess.run([sys.executable, os.path.join(ROOT, "worker", "fetch_model.py")],
                           env=env, capture_output=True, text=True, timeout=30)
        check("fetch_model downloads .strata + .gguf PLE + MTP + non-LFS tokenizer",
              r.returncode == 0, r.stdout + r.stderr)
        parsed = {}
        if os.path.exists(paths_env):
            for ln in open(paths_env):
                if "=" in ln:
                    k, v = ln.strip().split("=", 1)
                    parsed[k] = v
        check("paths.env exports MODEL_PATH, STRATA_PLE_PATH, STRATA_MTP_PATH, STRATA_TOKENIZER_DIR",
              all(k in parsed and os.path.exists(parsed[k]) for k in
                  ("MODEL_PATH", "STRATA_PLE_PATH", "STRATA_MTP_PATH", "STRATA_TOKENIZER_DIR")),
              str(parsed))
        check("tokenizer dir contains both LFS and non-LFS files",
              os.path.isfile(os.path.join(parsed.get("STRATA_TOKENIZER_DIR", ""), "tokenizer.json"))
              and os.path.isfile(os.path.join(parsed.get("STRATA_TOKENIZER_DIR", ""), "chat_template.jinja")))

        # Bad .gguf magic must still be rejected with EXIT_VERIFY (5)
        bad_env = dict(env, MODEL_FILE="bad.gguf", STRATA_PLE_FILE="", STRATA_MTP_FILE="", STRATA_TOKENIZER_FILES="")
        r_bad = subprocess.run([sys.executable, os.path.join(ROOT, "worker", "fetch_model.py")],
                               env=bad_env, capture_output=True, text=True, timeout=30)
        check("fetch_model still rejects invalid GGUF magic for .gguf files",
              r_bad.returncode == 5, f"rc={r_bad.returncode} out={r_bad.stdout}")


def test_strata_boot_e2e():
    repo = "nokeepai/Qwen4-35B-A3B-Unbound-Strata"
    files = {
        (repo, "Qwen4-35B-A3B-Unbound-Balanced.strata"): (b"STRATA01" + b"\x44" * 1024, True),
        (repo, "Qwen4-35B-A3B-PLE-Q4.gguf"): (b"GGUF\x03\x00\x00\x00" + b"\x55" * 512, True),
        (repo, "Qwen4-35B-A3B-Unbound-MTP.strata"): (b"STRATA01" + b"\x66" * 256, True),
        (repo, "tokenizer/tokenizer.json"): (b'{"version":"1.0"}', True),
        (repo, "tokenizer/chat_template.jinja"): (b"{{ messages }}", False),
    }
    with FakeHFHub(files) as hub, tempfile.TemporaryDirectory() as tmp:
        orch_dir = os.path.join(tmp, "orch")
        os.makedirs(orch_dir)
        for fn in ("boot.sh", "fetch_model.py", "hf_download.py", "smoke_test.py", "router.py", "vram.py"):
            shutil.copy(os.path.join(ROOT, "worker", fn), os.path.join(orch_dir, fn))

        bin_dir = os.path.join(tmp, "bin")
        os.makedirs(bin_dir)
        fake_smi = os.path.join(bin_dir, "nvidia-smi")
        with open(fake_smi, "w") as f:
            f.write("""#!/usr/bin/env bash
case "$*" in
  *memory.total*driver_version*) echo "NVIDIA GeForce RTX 3090, 24576, 595.00" ;;
  *memory.total*) echo "24576" ;;
  *memory.used*) echo "22800" ;;
  *compute_cap*) echo "8.6" ;;
  *) echo "NVIDIA GeForce RTX 3090, 22800, 24576" ;;
esac
""")
        os.chmod(fake_smi, 0o755)

        # Place fake strata-q4-lite at depth 5 (matching /opt/strata/components/shapes/q4_lite/engine/<ver>/strata-q4-lite)
        components_dir = os.path.join(tmp, "components")
        q4_dir = os.path.join(components_dir, "shapes", "q4_lite", "engine", "0.1.77-linux-x86_64-cuda-cuda13")
        os.makedirs(q4_dir)
        fake_q4 = os.path.join(q4_dir, "strata-q4-lite")
        with open(fake_q4, "w") as f:
            f.write("#!/usr/bin/env bash\nexit 0\n")
        os.chmod(fake_q4, 0o755)

        fake_srv = os.path.join(bin_dir, "fake_strata_server.py")
        with open(fake_srv, "w") as f:
            f.write(FAKE_STRATA_SERVER_SCRIPT)
        os.chmod(fake_srv, 0o755)

        base_env = dict(os.environ, **{
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "ENGINE": "strata",
            "ORCH_DIR": orch_dir,
            "MODELS_DIR": os.path.join(tmp, "models"),
            "ORCH_SKIP_PYWORKER": "1",
            "ORCH_SKIP_APT": "1",
            "ORCH_FATAL_ACTION": "none",
            "ORCH_MANUAL_TTL": "0",
            "ORCH_CONSOLE": "",
            "DOWNLOAD_METHOD": "direct",
            "MIN_FREE_GB_AFTER": "0",
            "HF_ENDPOINT": hub.url,
            "SERVED_MODEL_NAME": "qwen4-unbound",
            "MODEL_REPO": repo,
            "MODEL_FILE": "Qwen4-35B-A3B-Unbound-Balanced.strata",
            "MODEL_REVISION": "v1.4",
            "STRATA_PLE_FILE": "Qwen4-35B-A3B-PLE-Q4.gguf",
            "STRATA_MTP_FILE": "Qwen4-35B-A3B-Unbound-MTP.strata",
            "STRATA_SPEC": "2",
            "STRATA_TOKENIZER_FILES": "tokenizer/tokenizer.json,tokenizer/chat_template.jinja",
            "STRATA_CTX": "65536",
            "STRATA_PARALLEL": "2",
            "STRATA_KV": "int8",
            "STRATA_ROUTE_TAIL_SKIP": "0",
            "STRATA_ALIASES": "default",
            "MIN_VRAM_GB": "22",
            "STRATA_MIN_RAM_GB": "1",
            "STRATA_COMPONENTS_DIR": components_dir,
            "STRATA_SERVER_CMD": f"{sys.executable} {fake_srv}",
            "LOAD_TIMEOUT": "30",
        })

        # 1. Fail-fast on insufficient host RAM (before downloading)
        bad_ram_env = dict(base_env, STRATA_MIN_RAM_GB="999999")
        r_ram = subprocess.run(["bash", os.path.join(orch_dir, "boot.sh")],
                               env=bad_ram_env, capture_output=True, text=True, timeout=20)
        ram_log = open(os.path.join(orch_dir, "model.log")).read()
        check("boot.sh fails fast before download when host RAM < STRATA_MIN_RAM_GB",
              r_ram.returncode != 0 and "ORCH_FATAL" in ram_log and "host RAM" in ram_log,
              ram_log[-400:])

        # 2. Full Strata boot -> ORCH_READY + /orch/info + runconfig.json check
        proc = subprocess.Popen(["bash", os.path.join(orch_dir, "boot.sh")],
                                env=base_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = False
        try:
            deadline = time.time() + 30
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                log_txt = open(os.path.join(orch_dir, "model.log")).read() if os.path.exists(os.path.join(orch_dir, "model.log")) else ""
                if "ORCH_READY model=qwen4-unbound" in log_txt:
                    ready = True
                    break
                time.sleep(0.2)
            log_txt = open(os.path.join(orch_dir, "model.log")).read() if os.path.exists(os.path.join(orch_dir, "model.log")) else ""
            check("boot.sh reaches ORCH_READY with ENGINE=strata", ready, log_txt[-600:])

            rc_path = os.path.join(orch_dir, "strata-runconfig.json")
            rcfg = json.load(open(rc_path)) if os.path.exists(rc_path) else {}
            check("strata-runconfig.json has expected exe, args, tokenizer, aliases, route_tail_skip=0",
                  rcfg.get("exe") == fake_q4
                  and rcfg.get("arch") == "qwen4"
                  and "--ple-gguf" in (rcfg.get("args") or [])
                  and "--mtp" in (rcfg.get("args") or [])
                  and rcfg.get("model_name") == "qwen4-unbound"
                  and "default" in (rcfg.get("aliases") or [])
                  and (rcfg.get("env") or {}).get("STRATA_ROUTE_TAIL_SKIP") == "0"
                  and os.path.isdir(rcfg.get("tokenizer", "")),
                  json.dumps(rcfg))

            if ready:
                with urllib.request.urlopen("http://127.0.0.1:18000/orch/info", timeout=5) as resp:
                    info = json.loads(resp.read().decode())
                check("router /orch/info reports engine=strata, slots=2, ctx_per_slot=65536",
                      info.get("engine") == "strata"
                      and (info.get("chat") or {}).get("slots") == 2
                      and (info.get("chat") or {}).get("ctx_per_slot") == 65536
                      and (info.get("chat") or {}).get("ctx_total") == 131072,
                      json.dumps(info))

                import pyworker_worker
                saved_model = os.environ.get("LLAMA_MODEL")
                os.environ["LLAMA_MODEL"] = "qwen4-unbound"
                try:
                    bench_payload = pyworker_worker.chat_benchmark_generator()
                finally:
                    if saved_model is None:
                        os.environ.pop("LLAMA_MODEL", None)
                    else:
                        os.environ["LLAMA_MODEL"] = saved_model
                req = urllib.request.Request(
                    "http://127.0.0.1:18000/v1/chat/completions",
                    data=json.dumps(bench_payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    bench_resp = json.loads(resp.read().decode())
                check("Strata pyworker chat_benchmark_generator succeeds against router/strata",
                      resp.status == 200 and bench_resp.get("choices"),
                      json.dumps(bench_resp))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            subprocess.run(["pkill", "-f", fake_srv], stderr=subprocess.DEVNULL)
            subprocess.run(["pkill", "-f", os.path.join(orch_dir, "router.py")], stderr=subprocess.DEVNULL)


def test_deploy_strata_config():
    import types
    stubbed = []
    for mod in ("requests", "vastai"):
        if mod not in sys.modules:
            try:
                __import__(mod)
            except ModuleNotFoundError:
                m = types.ModuleType(mod)
                if mod == "requests":
                    m.RequestException = Exception
                sys.modules[mod] = m
                stubbed.append(mod)
    try:
        import deploy
        cfg = deploy.load_config(os.path.join(ROOT, "deploy", "config.qwen4-strata.example.toml"))
        check("deploy.load_config loads config.qwen4-strata.example.toml", deploy.engine_of(cfg) == "strata")
        check("deploy.engine_section returns [strata] image",
              deploy.engine_section(cfg)["image"] == "ghcr.io/niko1221/strata:latest-cuda13")
        check("deploy.smallest_gpu_mib sizes 24 GiB for Balanced",
              deploy.smallest_gpu_mib(cfg) == 24 * 1024)
        check("deploy.check_limits accepts $0.45/hr ceiling under $1.00/hr max",
              abs(deploy.check_limits(cfg) - 0.90) < 1e-6)
        opts = deploy.docker_options(cfg, {
            "orch_ref": "a" * 40,
            "model_revision": "b" * 40,
            "ple_revision": "b" * 40,
            "mtp_revision": "b" * 40,
            "tokenizer_revision": "b" * 40,
        })
        check("deploy.docker_options emits ENGINE=strata and STRATA_* env vars",
              "-e ENGINE=strata" in opts
              and "-e STRATA_PLE_FILE=Qwen4-35B-A3B-PLE-Q4.gguf" in opts
              and "-e STRATA_ROUTE_TAIL_SKIP=0" in opts
              and "-e STRATA_TOKENIZER_FILES=" in opts,
              opts)
        llama_cfg = deploy.load_config(os.path.join(ROOT, "deploy", "config.example.toml"))
        llama_opts = deploy.docker_options(llama_cfg, {"orch_ref": "a" * 40, "model_revision": "b" * 40})
        check("deploy.docker_options preserves llama configs without ENGINE=strata",
              deploy.engine_of(llama_cfg) == "llama" and "ENGINE=strata" not in llama_opts)
    finally:
        for mod in stubbed:
            sys.modules.pop(mod, None)


def test_pyworker_strata_handlers():
    import pyworker_worker

    class FakeBench:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeHandler:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    def dummy_comp():
        return {"prompt": "hi", "max_tokens": 10}

    def dummy_parser(r):
        return r

    saved = {k: os.environ.get(k) for k in ("ENGINE", "STRATA_PARALLEL", "LLAMA_MODEL", "EMBED_SERVED_NAME")}
    try:
        os.environ["ENGINE"] = "strata"
        os.environ["STRATA_PARALLEL"] = "2"
        os.environ["LLAMA_MODEL"] = "qwen4-unbound"
        os.environ.pop("EMBED_SERVED_NAME", None)
        eng, handlers = pyworker_worker.build_handlers(dummy_comp, dummy_parser, FakeHandler, FakeBench)
        routes = [h.route for h in handlers]
        chat_h = next((h for h in handlers if h.route == "/v1/chat/completions"), None)
        bench = getattr(chat_h, "benchmark_config", None)
        payload = bench.generator() if bench else {}
        check("pyworker ENGINE=strata benchmarks /v1/chat/completions and omits /v1/completions",
              eng == "strata"
              and routes == ["/v1/chat/completions", "/orch/info"]
              and bench is not None
              and bench.concurrency == 2
              and bench.runs == 2
              and payload.get("model") == "qwen4-unbound"
              and isinstance(payload.get("messages"), list)
              and pyworker_worker.request_workload(payload) == 64.0,
              f"eng={eng} routes={routes} bench={getattr(bench, '__dict__', None)} payload={payload}")

        os.environ["ENGINE"] = "llama"
        eng_l, handlers_l = pyworker_worker.build_handlers(dummy_comp, dummy_parser, FakeHandler, FakeBench)
        routes_l = [h.route for h in handlers_l]
        comp_h = next((h for h in handlers_l if h.route == "/v1/completions"), None)
        check("pyworker ENGINE=llama preserves /v1/completions benchmark",
              eng_l == "llama"
              and routes_l == ["/v1/completions", "/v1/chat/completions", "/orch/info"]
              and getattr(comp_h, "benchmark_config", None) is not None
              and comp_h.benchmark_config.generator is dummy_comp,
              f"eng={eng_l} routes={routes_l}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    test_fetch_strata_files()
    test_strata_boot_e2e()
    test_pyworker_strata_handlers()
    test_deploy_strata_config()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
