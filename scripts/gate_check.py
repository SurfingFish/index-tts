"""Minimal L2 MVP Harness Gate Check (External State + Anti-Tamper + Dynamic Regression).

Usage (from repo root):
  .\\01_runtime\\python.exe scripts/gate_check.py init
  .\\01_runtime\\python.exe scripts/gate_check.py status
  .\\01_runtime\\python.exe scripts/gate_check.py start <ID>
  .\\01_runtime\\python.exe scripts/gate_check.py precheck <ID>
  .\\01_runtime\\python.exe scripts/gate_check.py accept <ID>
"""

import fnmatch
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "features.spec.json"
CTRL_DIR = REPO_ROOT.parent / ".harness_ctrl" / "index-tts-exp"
STATE_PATH = CTRL_DIR / "state.json"
LOGS_DIR = CTRL_DIR / "logs"


def run_cmd(argv, cwd=REPO_ROOT, timeout=120):
    proc = subprocess.run(
        argv,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def load_spec():
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def spec_sha256():
    return hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()


def load_state():
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state):
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def git_head():
    rc, out, _ = run_cmd(["git", "rev-parse", "HEAD"])
    if rc != 0:
        raise RuntimeError("git rev-parse HEAD failed")
    return out.strip()


def changed_files_since(base_sha):
    # Cover committed + staged + unstaged + untracked
    rc1, out1, _ = run_cmd(["git", "diff", "--name-only", base_sha])
    rc2, out2, _ = run_cmd(["git", "ls-files", "--others", "--exclude-standard"])
    files = set()
    for block in (out1, out2):
        for line in block.splitlines():
            p = line.strip().replace("\\", "/")
            if p:
                files.add(p)
    return sorted(files)


def matches_any(path_str, patterns):
    for pat in patterns:
        if pat.endswith("/**"):
            prefix = pat[:-3]
            if path_str == prefix or path_str.startswith(prefix + "/"):
                return True
        if fnmatch.fnmatch(path_str, pat):
            return True
    return False


def run_acceptance_target(python_bin, target):
    argv = [str(REPO_ROOT / python_bin), "-B", "-m", "unittest", target, "-v"]
    return run_cmd(argv, cwd=REPO_ROOT / "01_runtime", timeout=90)


def cmd_init():
    spec = load_spec()
    state = {
        "spec_sha256": spec_sha256(),
        "initialized_at": datetime.now().isoformat(timespec="seconds"),
        "features": {
            f["id"]: {
                "state": "not_active",
                "ever_passed": False,
                "attempts": 0,
                "origin_base_sha": None,
                "evidence_commit": None,
                "log_path": None,
            }
            for f in spec["features"]
        },
    }
    save_state(state)
    print(f"[INIT OK] External state initialized at: {STATE_PATH}")
    print(f"[SPEC SHA256] {state['spec_sha256'][:16]}...")


def cmd_status():
    spec = load_spec()
    state = load_state()
    print(f"Control State: {STATE_PATH}")
    print(f"Spec Hash Match: {state['spec_sha256'] == spec_sha256()}")
    for f in spec["features"]:
        st = state["features"][f["id"]]
        deps = ",".join(f["depends_on"]) or "-"
        print(
            f"  {f['id']} | state={st['state']:<10} | attempts={st['attempts']}/{f['max_attempts']} "
            f"| deps={deps:<7} | target={f['verify_target']}"
        )


def cmd_start(fid):
    spec = load_spec()
    state = load_state()
    fmap = {f["id"]: f for f in spec["features"]}
    if fid not in fmap:
        sys.exit(f"[ERROR] Unknown feature {fid}")
    f = fmap[fid]
    # Check WIP=1 & DAG deps
    for k, v in state["features"].items():
        if v["state"] == "processing" and k != fid:
            sys.exit(f"[BLOCKED] WIP=1 violation: {k} is still processing")
    for dep in f["depends_on"]:
        if state["features"][dep]["state"] != "passed":
            sys.exit(f"[BLOCKED] Dependency {dep} is not passed")

    st = state["features"][fid]
    if st["origin_base_sha"] is None:
        st["origin_base_sha"] = git_head()
        # JIT red check before coding
        rc, _, _ = run_acceptance_target(spec["project_rules"]["python_bin"], f["verify_target"])
        if rc == 0:
            st["state"] = "wait_confirm"
            save_state(state)
            sys.exit(f"[BLOCKED] JIT red check failed: {fid} already passes before coding!")
        print(f"[JIT RED OK] {fid} fails as expected before coding (rc={rc}).")

    st["state"] = "processing"
    save_state(state)
    print(f"[STARTED] {fid} | origin_base_sha={st['origin_base_sha'][:8]}")


def _verify_core(fid, enforce_write_gate: bool):
    spec = load_spec()
    state = load_state()
    fmap = {f["id"]: f for f in spec["features"]}
    f = fmap[fid]
    st = state["features"][fid]
    py = spec["project_rules"]["python_bin"]

    if state["spec_sha256"] != spec_sha256():
        sys.exit("[FAIL] features.spec.json hash tampered!")

    base_sha = st.get("origin_base_sha") or git_head()
    changed = changed_files_since(base_sha)
    tampered = [p for p in changed if matches_any(p, spec["project_rules"]["protected_paths"])]
    if tampered:
        sys.exit(f"[FAIL] Protected paths tampered: {tampered}")

    if len(changed) > f["max_changed_files"]:
        sys.exit(f"[FAIL] Diff scope exceeded ({len(changed)} > {f['max_changed_files']}): {changed}")

    logs = []
    # 1. Target acceptance test
    rc, out, err = run_acceptance_target(py, f["verify_target"])
    logs.append(f"=== TARGET {fid} (rc={rc}) ===\n{out}\n{err}")
    if rc != 0:
        print(logs[-1])
        return False, "\n".join(logs), changed

    # 2. Dynamic regression on already passed features (never runs unimplemented red tests!)
    for other in spec["features"]:
        oid = other["id"]
        if oid != fid and state["features"][oid]["state"] == "passed":
            rrc, rout, rerr = run_acceptance_target(py, other["verify_target"])
            logs.append(f"=== REGRESSION {oid} (rc={rrc}) ===\n{rout}\n{rerr}")
            if rrc != 0:
                print(logs[-1])
                return False, "\n".join(logs), changed

    # 3. Existing 11 offline baseline tests
    orc, oout, oerr = run_cmd(spec["project_rules"]["existing_offline_test_cmd"])
    logs.append(f"=== EXISTING OFFLINE BASELINE (rc={orc}) ===\n{oout}\n{oerr}")
    if orc != 0:
        print(logs[-1])
        return False, "\n".join(logs), changed

    return True, "\n".join(logs), changed


def cmd_precheck(fid):
    ok, _, changed = _verify_core(fid, enforce_write_gate=False)
    print(f"[PRECHECK {'PASS' if ok else 'FAIL'}] {fid} | changed_files={changed}")
    sys.exit(0 if ok else 1)


def cmd_accept(fid):
    state = load_state()
    st = state["features"][fid]
    ok, full_log, changed = _verify_core(fid, enforce_write_gate=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOGS_DIR / f"{fid}_{ts}.log"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file.write_text(full_log, encoding="utf-8")

    if not ok:
        st["attempts"] += 1
        st["log_path"] = str(log_file)
        save_state(state)
        print(f"[ACCEPT FAIL] {fid} | attempts={st['attempts']} | log={log_file}")
        sys.exit(1)

    st["state"] = "passed"
    st["ever_passed"] = True
    st["log_path"] = str(log_file)
    st["evidence_commit"] = git_head()
    save_state(state)
    print(f"[ACCEPT PASS] {fid} | changed={changed} | log={log_file}")
    sys.exit(0)


def cmd_sync_spec():
    spec = load_spec()
    state = load_state()
    state["spec_sha256"] = spec_sha256()
    added = []
    for f in spec["features"]:
        fid = f["id"]
        if fid not in state["features"]:
            state["features"][fid] = {
                "state": "not_active",
                "ever_passed": False,
                "attempts": 0,
                "origin_base_sha": None,
                "evidence_commit": None,
                "log_path": None,
            }
            added.append(fid)
    save_state(state)
    print(f"[SYNC SPEC OK] added={added} | spec_sha256={state['spec_sha256'][:16]}...")


def cmd_stamp(fid):
    state = load_state()
    st = state["features"][fid]
    if st["state"] != "passed":
        sys.exit(f"[ERROR] {fid} is not passed")
    st["evidence_commit"] = git_head()
    save_state(state)
    print(f"[STAMPED] {fid} -> evidence_commit={st['evidence_commit'][:8]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: gate_check.py [init|sync-spec|status|start|precheck|accept|stamp] [ID]")
    cmd = sys.argv[1]
    if cmd == "init":
        cmd_init()
    elif cmd == "sync-spec":
        cmd_sync_spec()
    elif cmd == "status":
        cmd_status()
    elif cmd == "start":
        cmd_start(sys.argv[2])
    elif cmd == "precheck":
        cmd_precheck(sys.argv[2])
    elif cmd == "accept":
        cmd_accept(sys.argv[2])
    elif cmd == "stamp":
        cmd_stamp(sys.argv[2])
    else:
        sys.exit(f"Unknown command: {cmd}")
