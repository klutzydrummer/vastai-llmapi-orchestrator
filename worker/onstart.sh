#!/usr/bin/env bash
# Template "On-start script". deploy.py inlines this file into the Vast template.
# Fetches the worker scripts at the pinned commit (ORCH_REF) and starts boot.sh.
# A cold worker restarting with no network to GitHub reuses its cached copies.
# Lines also go to the container's stdout (/proc/1/fd/1), which `vastai logs` shows.
say(){ { [ -w /proc/1/fd/1 ] && echo "orch onstart: $*" >> /proc/1/fd/1; } 2>/dev/null || echo "orch onstart: $*"; return 0; }
mkdir -p /workspace/orch
cd /workspace/orch || exit 1
base="${ORCH_RAW_BASE:-https://raw.githubusercontent.com/klutzydrummer/vastai-llmapi-orchestrator}/${ORCH_REF:-main}/worker"
fetch_url() {
    local url="$1" out="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 5 --retry-delay 3 --max-time 60 "$url" -o "$out"
        return $?
    fi
    local py=""
    for p in python3 /opt/strata/terminal/python/bin/python3; do
        if [ -x "$p" ] || command -v "$p" >/dev/null 2>&1; then py="$p"; break; fi
    done
    [ -n "$py" ] || return 1
    "$py" - "$url" "$out" <<'PY'
import sys, time, urllib.request
url, out = sys.argv[1], sys.argv[2]
for attempt in range(5):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        with open(out, "wb") as f:
            f.write(data)
        sys.exit(0)
    except Exception:
        if attempt == 4:
            sys.exit(1)
        time.sleep(3)
PY
}
for f in boot.sh fetch_model.py hf_download.py smoke_test.py router.py pyworker_worker.py vram.py; do
    fetch_url "$base/$f" "$f.new" && mv -f "$f.new" "$f" \
        || say "warn: could not fetch $f from $base; using the cached copy if there is one"
done
say "starting boot.sh (ref ${ORCH_REF:-main}); progress follows here and in /workspace/orch/model.log"
nohup bash /workspace/orch/boot.sh > /workspace/orch/boot.out 2>&1 &
