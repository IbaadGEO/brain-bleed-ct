"""Show live training progress: the current model and all runs, with time left.

Usage: python progress.py runs/<date> [number of runs, default 6]   (refreshes every 5 s; Ctrl+C to stop)
"""
import json
import sys
import time
from pathlib import Path


def _bar(frac: float, width: int = 30) -> str:
    n = round(frac * width)
    return "[" + "#" * n + "-" * (width - n) + f"] {frac:4.0%}"


def _hms(seconds: float) -> str:
    m = int(seconds) // 60
    return f"{m // 60}h {m % 60:02d}m"


def render(runs_dir: Path, n_runs: int = 6) -> str:
    runs_dir = Path(runs_dir)
    done = len(list(runs_dir.glob("*/test_preds.npz")))
    live = [p for p in runs_dir.glob("*/progress.json") if not (p.parent / "test_preds.npz").exists()]
    if not live:
        return f"Overall {_bar(done / n_runs)}  {done}/{n_runs} done  (waiting for the next run to start)"
    p = json.loads(max(live, key=lambda f: f.stat().st_mtime).read_text())
    frac = p["step"] / p["total"]
    elapsed = time.time() - p["started"]
    run_left = elapsed / frac - elapsed if frac else 0
    all_left = run_left + (elapsed / frac if frac else 0) * (n_runs - done - 1)
    return (f"{p['run']:<10} {_bar(frac)}  epoch {p['epoch']}/{p['epochs']}  ~{_hms(run_left)} left\n"
            f"{'Overall':<10} {_bar((done + frac) / n_runs)}  {done}/{n_runs} done  ~{_hms(all_left)} left")


if __name__ == "__main__":
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else max(Path("runs").glob("*"), key=lambda d: d.stat().st_mtime)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    try:
        while True:
            print("\033[2J\033[H" + f"Watching {runs}\n\n" + render(runs, n), flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        pass
