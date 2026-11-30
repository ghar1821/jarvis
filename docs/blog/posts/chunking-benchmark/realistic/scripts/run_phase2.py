"""Run every Phase 2 step of the realistic-search benchmark in priority order, within a fixed wall-clock budget.

The first run writes DEADLINE.txt with the start time and a deadline 10 hours
later. A re-run keeps that deadline. Each step runs as its own process group
with a time limit of whatever is left, and is killed (with everything it
started) if it runs past the deadline. Steps run one at a time, so only one
job uses the GPU at once. Every benchmark script saves its results after each
variant, so a step cut short still leaves the variants it finished.

Order: convert the LitSearch PDFs; LitSearch A, B, F; Qasper A, B, F;
SciFact and NFCorpus with and without the title; LitSearch C, D, E;
Qasper C, D, E.
Logs go to logs/<step>.log. A step whose log ends in "step finished" is
skipped on a re-run.

Usage (from the jarvis repo root): python3 -I run_phase2.py [--only STEP,STEP]
The preparation steps come first; see run_all.sh.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set REALISTIC_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("REALISTIC_BENCH_DIR", Path.home() / "jarvis-realistic-benchmark"))
SCRIPTS = Path(__file__).resolve().parent
# Run from the repository root, so jarvis is importable.
REPO = Path.cwd()
BUDGET_SECONDS = 10 * 3600
UV = ["uv", "run"]
DATASETS = ["--with", "datasets==5.0.1", "--with", "huggingface-hub==0.36.2"]
PY = ["python", "-I"]

STEPS = [
    ("convert_litsearch", UV + PY + [str(SCRIPTS / "convert_litsearch.py"), "4", "600"]),
    ("litsearch_ABF", UV + PY + [str(SCRIPTS / "litsearch_bench.py"), "A,B,F"]),
    ("qasper_ABF", UV + PY + [str(SCRIPTS / "qasper_bench.py"), "A,B,F"]),
    ("beir_scifact_title", UV + DATASETS + PY + [str(SCRIPTS / "beir_bench.py"), "--dataset", "scifact",
                                                 "--query-prefix", "", "--header", "title",
                                                 "--out", str(BASE / "results/beir_scifact_title.json")]),
    ("beir_scifact_none", UV + DATASETS + PY + [str(SCRIPTS / "beir_bench.py"), "--dataset", "scifact",
                                                "--query-prefix", "", "--header", "none",
                                                "--out", str(BASE / "results/beir_scifact_none.json")]),
    ("beir_nfcorpus_title", UV + DATASETS + PY + [str(SCRIPTS / "beir_bench.py"), "--dataset", "nfcorpus",
                                                  "--query-prefix", "", "--header", "title",
                                                  "--out", str(BASE / "results/beir_nfcorpus_title.json")]),
    ("beir_nfcorpus_none", UV + DATASETS + PY + [str(SCRIPTS / "beir_bench.py"), "--dataset", "nfcorpus",
                                                 "--query-prefix", "", "--header", "none",
                                                 "--out", str(BASE / "results/beir_nfcorpus_none.json")]),
    ("litsearch_CDE", UV + PY + [str(SCRIPTS / "litsearch_bench.py"), "C,D,E"]),
    ("qasper_CDE", UV + PY + [str(SCRIPTS / "qasper_bench.py"), "C,D,E"]),
]


def deadline() -> float:
    """The deadline in seconds since the epoch, written to DEADLINE.txt on the first run."""
    path = BASE / "DEADLINE.txt"
    if path.exists():
        return float(path.read_text().split("deadline_epoch=")[1].split()[0])
    start = time.time()
    end = start + BUDGET_SECONDS
    path.write_text(
        f"start_epoch={start:.0f} start={time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(start))}\n"
        f"deadline_epoch={end:.0f} deadline={time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(end))}\n")
    return end


def run_step(name: str, command: list[str], end: float) -> str:
    """Run one step with the time that is left. Returns "done", "failed", "killed at the deadline" or "skipped"."""
    log_path = BASE / "logs" / f"{name}.log"
    if log_path.exists() and log_path.read_text().rstrip().endswith("step finished"):
        return "skipped (already finished)"
    remaining = end - time.time()
    if remaining < 60:
        return "not run: the deadline had passed"
    env = dict(os.environ)
    with open(log_path, "w") as log:
        log.write(f"$ {' '.join(command)}\nstarted {time.ctime()}, {remaining / 3600:.2f} h left\n")
        log.flush()
        process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            # Kill the step and everything it started (its own process group only).
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            log.write(f"\nkilled at the deadline, {time.ctime()}\n")
            return "killed at the deadline"
        if code != 0:
            log.write(f"\nexited with code {code}, {time.ctime()}\n")
            return f"failed (exit code {code})"
        log.write(f"\n{time.ctime()} step finished\n")
        return "done"


def main() -> None:
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[1] == "--only" else None
    end = deadline()
    (BASE / "logs").mkdir(exist_ok=True)
    status_path = BASE / "logs/phase2_status.txt"
    for name, command in STEPS:
        if only and name not in only:
            continue
        started = time.time()
        result = run_step(name, command, end)
        with open(status_path, "a") as status:
            status.write(f"{time.ctime()} {name}: {result} ({(time.time() - started) / 60:.1f} min)\n")
        print(f"{name}: {result}", flush=True)
    summary = subprocess.run(UV + PY + [str(SCRIPTS / "summarise.py")], cwd=REPO, capture_output=True, text=True)
    (BASE / "logs/summarise.log").write_text(summary.stdout + summary.stderr)
    print("summary written to results/summary.txt" if summary.returncode == 0 else "summarise.py failed; see logs/summarise.log")


if __name__ == "__main__":
    main()
