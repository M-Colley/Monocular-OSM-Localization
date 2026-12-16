"""Drive test8 unseen-city screening & GT building until 20 QC-passed clips across 20 cities are built.

Never executes localization or scoring. Stops immediately on any anti-bot / sign-in gate.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PAUSE_S = 10
MAX_INFRA_STREAK = 8
MAX_NONBOT_BUILD_RETRIES = 2


def attempts() -> list[dict]:
    d = HERE / "build_attempts"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.exists() else []


def unbuilt_passes() -> list[str]:
    res_path = HERE / "screen_results.json"
    rows = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else []
    atts = attempts()
    final = {a["id"] for a in atts if a["status"] != "UNVERIFIED_INFRASTRUCTURE"}
    nonbot_retries: dict[str, int] = {}
    for a in atts:
        if a["status"] == "UNVERIFIED_INFRASTRUCTURE" and not a.get("bot_check"):
            nonbot_retries[a["id"]] = nonbot_retries.get(a["id"], 0) + 1
    for vid, cnt in nonbot_retries.items():
        if cnt >= MAX_NONBOT_BUILD_RETRIES:
            final.add(vid)
    out = []
    for r in rows:
        if r.get("ok") and r["id"] not in final and r["id"] not in out:
            out.append(r["id"])
    return out


def last_was_bot_check() -> bool:
    res_path = HERE / "screen_results.json"
    if res_path.exists():
        rows = json.loads(res_path.read_text(encoding="utf-8"))
        if rows and rows[-1].get("bot_check"):
            return True
    atts = attempts()
    return bool(atts and atts[-1].get("bot_check"))


def run_sub(args: list[str], timeout_s: int = 1800) -> int:
    print("$", sys.executable, *args, flush=True)
    proc = subprocess.Popen([sys.executable, *args])
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
        proc.wait()
        print(f"TIMEOUT ({timeout_s}s) running: {args}", flush=True)
        return 75


def main() -> int:
    sel = json.loads((HERE / "selection_preregistration.json").read_text(encoding="utf-8"))
    target = int(sel["target"])
    infra_streak = 0
    while True:
        passed = [a for a in attempts() if a["status"] == "AVAILABLE_GT_QC_PASSED"]
        unique_passed = {a["id"]: a for a in passed}
        print(
            f"[test8] available {len(unique_passed)}/{target} cities: "
            + ", ".join(f"{a['city'].split(',')[0]}({vid})" for vid, a in unique_passed.items()),
            flush=True,
        )
        if len(unique_passed) >= target:
            print(f"[test8] DONE: {len(unique_passed)}/{target} unseen-city clips passed GT QC.", flush=True)
            return 0

        pending = unbuilt_passes()
        if pending:
            rc = run_sub([str(HERE / "build_one.py"), pending[0]])
            if rc == 0:
                infra_streak = 0
            elif rc == 75:
                if last_was_bot_check():
                    print("STOPPED: YouTube anti-bot / sign-in gate encountered (not bypassed).", flush=True)
                    return 75
                infra_streak += 1
                if infra_streak >= MAX_INFRA_STREAK:
                    print("STOPPED: repeated infrastructure errors.", flush=True)
                    return 75
                time.sleep(PAUSE_S)
            else:
                infra_streak = 0
            continue

        rc = run_sub([str(HERE / "screen.py")], timeout_s=1800)
        if rc == 2:
            print("pool or target exhausted", flush=True)
            return 0
        if rc in (0, 1):
            infra_streak = 0
        else:
            if last_was_bot_check():
                print("STOPPED: YouTube anti-bot / sign-in gate encountered (not bypassed).", flush=True)
                return 75
            infra_streak += 1
            if infra_streak >= MAX_INFRA_STREAK:
                print("STOPPED: repeated infrastructure errors.", flush=True)
                return 75
            time.sleep(PAUSE_S)


if __name__ == "__main__":
    raise SystemExit(main())
