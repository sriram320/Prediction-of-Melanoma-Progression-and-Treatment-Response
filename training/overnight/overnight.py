"""Overnight run, 23-24 Dec 2026: runs the steps in order, unattended. A failed step is logged and the next one runs.

Resumable: steps marked "done" in training/data/overnight/state.json are skipped; every other step runs again and
resumes its own downloads and partial work. Commits locally on each step's branch (git worktrees under D:/MT-wt);
never pushes. Keeps at least 10 GB free: a step whose download would break that is skipped.

    powershell -NoExit -ExecutionPolicy Bypass -File training\\overnight\\run_overnight.ps1
"""
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
WT = Path("D:/MT-wt")
PY = sys.executable
STATE = MAIN / "training" / "data" / "overnight" / "state.json"
LOGF = MAIN / "training" / "data" / "logs" / f"overnight_{datetime.now():%Y%m%d_%H%M%S}.log"
SUMMARY = MAIN / "results" / "overnight_2026-12-24" / "summary.md"
MIN_FREE = 10 * 1024 ** 3
GB = 1024 ** 3

# name, branch, working tree, command, results to commit, estimated download bytes still needed
STEPS = [
    ("1_wp2_finish", "wp2-clinical", MAIN, None, [], 0),
    ("2_wp3_slice3d", "wp3-3dtbp", WT / "wp3", ["training/wp3/wp3.py"], ["results/wp3_2026-12-24"], int(1.33 * GB)),
    ("3_wp4_flags", "wp4-flags", WT / "wp4", ["training/wp4/flags.py"], ["results/wp4_2026-12-24"], 0),
    ("4_milk10k_padufes", "datasets-audit", WT / "data", ["training/datasets/audit.py", "milk_pad"], ["results/datasets_2026-12-24"], int(1.5 * GB)),
    ("5_scin", "datasets-audit", WT / "data", ["training/datasets/audit.py", "scin"], ["results/datasets_2026-12-24"], int(12.7 * GB)),
    ("6_wp2_visits", "wp2-clinical", MAIN, ["training/wp2/ablation_visits.py"], ["results/wp2_2026-12-23/visits_ablation"], 0),
]


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    LOGF.parent.mkdir(parents=True, exist_ok=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def header(msg):
    log("#" * 78)
    log(msg)
    log("#" * 78)


def free():
    return shutil.disk_usage("D:/").free


def load_state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1), encoding="utf-8")


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)


def commit(cwd, branch, paths, message):
    cur = git(cwd, "branch", "--show-current").stdout.strip()
    if cur != branch:
        return f"not committed: {cwd} is on {cur}, expected {branch}"
    have = [p for p in paths if (Path(cwd) / p).exists()]
    if not have:
        return "nothing to commit"
    git(cwd, "add", "--", *have)
    staged = git(cwd, "diff", "--cached", "--name-only").stdout.split()
    bad = [p for p in staged if p.startswith(("training/data/", "storage/", "ml_service/models/")) or p.endswith((".env", ".onnx", ".pkl", ".npz", ".zip", ".jpg", ".jpeg"))]
    big = [p for p in staged if (Path(cwd) / p).exists() and (Path(cwd) / p).stat().st_size > 50 * 1024 ** 2]
    if bad or big:
        git(cwd, "reset", "-q")
        return f"NOT committed: refused files {bad + big}"
    if not staged:
        return "nothing new to commit"
    r = git(cwd, "commit", "-q", "-m", message)
    return f"committed {git(cwd, 'rev-parse', '--short', 'HEAD').stdout.strip()}" if r.returncode == 0 else f"commit failed: {r.stderr.strip()[:300]}"


def run(cmd, cwd):
    p = subprocess.Popen([PY, "-u", *cmd], cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env={**__import__("os").environ, "MT_MAIN": str(MAIN)})
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        print(line, flush=True)
        with open(LOGF, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        tail = (tail + [line])[-25:]
    return p.wait(), tail


NOW = dict(step="starting", i=0, t_step=time.time(), t_run=time.time())


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def heartbeat():
    import ctypes
    import threading

    def loop():
        while True:
            t = time.time()
            title = f"MelanoTrack overnight: step {NOW['i']}/{len(STEPS)} {NOW['step']} | {hms(t - NOW['t_step'])} (total {hms(t - NOW['t_run'])})"
            try:
                ctypes.windll.kernel32.SetConsoleTitleW(title + " - do not close")
            except Exception:  # noqa: BLE001
                pass
            if int(t - NOW["t_run"]) % 60 < 5:
                log(f"OVERNIGHT: step {NOW['i']}/{len(STEPS)} {NOW['step']} | step elapsed {hms(t - NOW['t_step'])} | "
                    f"total elapsed {hms(t - NOW['t_run'])} | free on D: {free() / GB:.1f} GB")
            time.sleep(5)
    threading.Thread(target=loop, daemon=True).start()


def main():
    state = load_state()
    free0 = free()
    heartbeat()
    header(f"OVERNIGHT RUN: {len(STEPS)} steps | free on D: {free0 / GB:.1f} GB | log {LOGF}")
    for i, (name, branch, cwd, cmd, results, need) in enumerate(STEPS, 1):
        NOW.update(step=name, i=i, t_step=time.time())
        if state.get(name, {}).get("status") == "done":
            log(f"{name}: already done ({state[name].get('note', '')}); skipped")
            continue
        header(f"STEP {name} (branch {branch}, folder {cwd})")
        t0 = time.time()
        entry = dict(started=datetime.now().isoformat(timespec="seconds"), branch=branch)
        try:
            if cmd is None:   # step 1: WP2 finished earlier tonight?
                ok = (MAIN / "results" / "wp2_2026-12-23" / "results.json").exists() and \
                     git(MAIN, "log", "--oneline", "-1", "--", "results/wp2_2026-12-23/results.json").stdout.strip()
                entry |= dict(status="done" if ok else "failed",
                              note=f"WP2 had already finished and was committed ({ok})" if ok else "WP2 results not found")
                log(entry["note"])
            elif free() - need < MIN_FREE:
                entry |= dict(status="skipped", note=f"would leave less than 10 GB free (free {free() / GB:.1f} GB, needs {need / GB:.1f} GB)")
                log(f"SKIPPED: {entry['note']}")
            else:
                code, tail = run(cmd, cwd)
                if code == 0:
                    entry |= dict(status="done", note="finished")
                else:
                    entry |= dict(status="failed", note=f"exit {code}; last lines: " + " | ".join(tail[-6:])[:1500])
                    log(f"FAILED ({name}): exit {code}; going on to the next step")
                if results:
                    entry["commit"] = commit(cwd, branch, results, f"{name.split('_', 1)[1]}: results of the overnight run "
                                             f"({'finished' if code == 0 else 'partial, step failed'}); see results.md")
                    log(f"{name}: {entry['commit']}")
        except Exception as e:  # noqa: BLE001 - one step must not stop the night
            entry |= dict(status="failed", note=f"orchestrator error: {e!r}")
            log(f"FAILED ({name}): {e!r}")
        entry["minutes"] = round((time.time() - t0) / 60, 1)
        entry["free_gb_after"] = round(free() / GB, 1)
        state[name] = entry
        save_state(state)
    summary(state, free0)
    header("OVERNIGHT RUN FINISHED. See results/overnight_2026-12-24/summary.md")


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def summary(state, free0):
    L = ["# Overnight run, 23-24 December 2026", "",
         f"Finished {datetime.now():%Y-%m-%d %H:%M}. Nothing was pushed. Log: `{LOGF.relative_to(MAIN).as_posix()}`.", "",
         "| Step | Branch | Status | Minutes | Note |", "|---|---|---|---|---|"]
    for name, *_ in STEPS:
        e = state.get(name, {})
        note = (e.get("note", "") + (f"; {e['commit']}" if e.get("commit") else "")).replace("|", "/")[:400]
        L.append(f"| {name} | {e.get('branch', '')} | {e.get('status', 'not run')} | {e.get('minutes', '')} | {note} |")
    L += ["", "## Main numbers", ""]
    r = read(WT / "wp3" / "results" / "wp3_2026-12-24" / "results.json")
    if r and "model_A" in r:
        a = r["model_A"]
        L.append(f"- **WP3 Model A** ({a['family']}): CV AUROC {a['auroc']:.4f}, pAUC80 {a['pauc80']:.4f}, melanoma vs benign {a['melanoma_vs_benign_auroc']:.4f}.")
        b = r.get("model_B", {})
        if "difference_B_minus_A" in b:
            dd = b["difference_B_minus_A"]
            L.append(f"- **WP3 Model B − A**: {dd['difference']:+.4f} ({dd['ci'][0]:+.4f} to {dd['ci'][1]:+.4f}) on {b['subset']['lesions']:,} lesions.")
        elif b:
            L.append(f"- WP3 Model B: {b.get('error', 'not available')}")
    r = read(WT / "wp4" / "results" / "wp4_2026-12-24" / "results.json")
    if r:
        c = r["check"]["all_pairs"]
        L.append(f"- **WP4 flags** (calibration, any flag): benign {c['benign']['any_flag']['rate']:.1%}, "
                 f"melanoma {c['melanoma']['any_flag']['rate'] if c['melanoma']['any_flag']['rate'] is not None else float('nan'):.1%} "
                 f"({c['pairs']:,} pairs, {c['melanomas']} melanomas).")
        for k in r["thresholds"]:
            L.append(f"  - {k}: benign {c['benign'][k]['rate']:.1%} ({c['benign'][k]['fired']}/{c['benign'][k]['n']}), "
                     f"melanoma {c['melanoma'][k]['fired']}/{c['melanoma'][k]['n']}")
    r = read(WT / "data" / "results" / "datasets_2026-12-24" / "results.json")
    if r:
        for k in ("MILK10k", "PAD_UFES_20", "SCIN"):
            if k in r:
                v = r[k]
                n = v.get("images") or v.get("images_downloaded") or v.get("images_on_disk")
                if "overlap_by_isic_id" in v:
                    ids = "; ".join(f"{a} {b:,}" for a, b in v["overlap_by_isic_id"].items())
                    ov = f"image IDs shared with ({ids}); byte-identical files shared with the v3 serial images: {v['overlap_by_md5_with_v3_serial_images']}"
                else:
                    o = v.get("overlap_check", {})
                    ov = (f"byte-identical files shared with the v3 serial images: {o.get('matches_v3_serial_images', 'not checked')}, "
                          f"with MILK10k: {o.get('matches_MILK10k', 'not checked')}, with PAD-UFES-20: {o.get('matches_PAD_UFES_20', 'not checked')}. "
                          f"SCIN has no ISIC IDs, so ID overlap cannot be checked")
                L.append(f"- **{k}**: {n:,} images; {ov}.")
    r = read(MAIN / "results" / "wp2_2026-12-23" / "visits_ablation" / "results.json")
    if r:
        for k, v in r["sets"].items():
            L.append(f"- **Stage 1 {k}**: pooled CV AUROC {v['chosen_pooled_auroc']:.4f}, MSK {v['chosen_auroc_MSK']:.3f}, ViDIR {v['chosen_auroc_ViDIR']:.3f}.")
    sizes = {}
    for sub in ("wp3", "datasets", "overnight"):
        p = MAIN / "training" / "data" / sub
        sizes[sub] = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / GB if p.exists() else 0.0
    L += ["", "## Disk", "",
          f"- Free on D: at the start {free0 / GB:.1f} GB, at the end {free() / GB:.1f} GB.",
          "- New data (git-ignored): " + ", ".join(f"`training/data/{k}` {v:.2f} GB" for k, v in sizes.items()) + ".", "",
          "## Resume", "", "From `D:\\MAJOR__PROJECT_WEB_DEV` in PowerShell (finished steps are skipped):", "",
          "```powershell", "powershell -NoExit -ExecutionPolicy Bypass -File training\\overnight\\run_overnight.ps1", "```", ""]
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text("\n".join(L), encoding="utf-8")
    log(commit(MAIN, "wp2-clinical", ["results/overnight_2026-12-24"], "Overnight run summary (23-24 Dec 2026)"))
    for line in L:
        log(line)


if __name__ == "__main__":
    main()
