from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEAM_B_RUN = "run_teamB_jiaozuo_YYYYMMDD_HHMMSS"

ENTRY = str(PROJECT_ROOT / "teamC_aurora" / "predict_teamC_aurora.py")
PROCESSED_DIR = str(PROJECT_ROOT / "teamB" / "outputs" / TEAM_B_RUN / "processed")
CLOUD_IMG_DIR = str(PROJECT_ROOT / "dataset" / "cloud_img")
WINDOW_TEXT_CSV = str(PROJECT_ROOT / "teamD" / "outputs" / "aurora_inputs" / "text_desc" / "window_text.csv")
ROBUST_CSV = str(Path(PROCESSED_DIR) / "window_scores_and_weights.csv")
OUTPUT_ROOT = PROJECT_ROOT / "ABLATION" / "outputs" / "aurora_main_ablation"

ROBUST_KEY_COL = "label_start"
ROBUST_VALUE_COL = "weight"
TARGETS = ["agri", "resident", "proxy_industry"]
DRY_RUN = False


def build_cmd(target: str, use_robust: bool) -> tuple[str, list[str], Path]:
    target_flag_map = {
        "agri": "--y_agri",
        "resident": "--y_resident",
        "proxy_industry": "--y_proxy_industry",
    }
    name = f"robust_aurora_{target}" if use_robust else f"aurora_{target}"
    output_dir = OUTPUT_ROOT / name
    cmd = [
        sys.executable,
        ENTRY,
        "--processed_dir", PROCESSED_DIR,
        "--cloud_img_dir", CLOUD_IMG_DIR,
        "--window_text_csv", WINDOW_TEXT_CSV,
        target_flag_map[target],
        "--output_dir", str(output_dir),
    ]
    if use_robust:
        cmd += [
            "--use_robust",
            "--robust_csv", ROBUST_CSV,
            "--robust_key_col", ROBUST_KEY_COL,
            "--robust_value_col", ROBUST_VALUE_COL,
        ]
    return name, cmd, output_dir


def run_one(name: str, cmd: list[str]) -> dict:
    log_dir = OUTPUT_ROOT / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{name}.stdout.txt"
    stderr_path = log_dir / f"{name}.stderr.txt"
    print("\n" + "=" * 100)
    print(f"[RUN] {name}")
    print("[CMD]", " ".join(cmd))
    print("=" * 100)
    if DRY_RUN:
        stdout_path.write_text("DRY_RUN\n" + " ".join(cmd), encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        return {"name": name, "status": "dry_run", "returncode": 0, "cmd": cmd, "stdout": str(stdout_path), "stderr": str(stderr_path)}
    proc = subprocess.run(cmd, text=True, capture_output=True)
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")
    stderr_path.write_text(proc.stderr or "", encoding="utf-8")
    return {"name": name, "status": "ok" if proc.returncode == 0 else "failed", "returncode": proc.returncode, "cmd": cmd, "stdout": str(stdout_path), "stderr": str(stderr_path)}


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []
    for target in TARGETS:
        for use_robust in (False, True):
            name, cmd, _ = build_cmd(target, use_robust)
            summary.append(run_one(name, cmd))
    summary_path = OUTPUT_ROOT / "run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVE] {summary_path}")
    failed = [x for x in summary if x["status"] == "failed"]
    if failed:
        print("\n[FAILED]")
        for x in failed:
            print(f"- {x['name']}: {x['stderr']}")


if __name__ == "__main__":
    main()
