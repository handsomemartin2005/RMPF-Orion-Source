from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEAM_B_RUN = "run_teamB_jiaozuo_20260228_184032"

ENTRY = PROJECT_ROOT / "teamC_aurora" / "predict_teamC_aurora.py"
PROCESSED_DIR = PROJECT_ROOT / "teamB" / "outputs" / TEAM_B_RUN / "processed"
CLOUD_IMG_DIR = PROJECT_ROOT / "dataset" / "cloud_img"
WINDOW_TEXT_CSV = PROJECT_ROOT / "teamD" / "outputs" / "aurora_inputs" / "text_desc" / "window_text.csv"
ROBUST_CSV = PROCESSED_DIR / "window_scores_and_weights.csv"
OUTPUT_ROOT = PROJECT_ROOT / "ABLATION" / "outputs" / "aurora_unified_ablation"

ROBUST_KEY_COL = "label_start"
ROBUST_VALUE_COL = "weight"

TARGET_FLAGS = {
    "agri": "--y_agri",
    "resident": "--y_resident",
    "proxy_industry": "--y_proxy_industry",
}

TARGET_ALIASES = {
    "all": ["agri", "resident", "proxy_industry"],
    "agri": ["agri"],
    "agriculture": ["agri"],
    "resident": ["resident"],
    "res": ["resident"],
    "proxy": ["proxy_industry"],
    "industry": ["proxy_industry"],
    "proxy_industry": ["proxy_industry"],
}

MODALITIES = [
    ("ts", False, False),
    ("ts_text", True, False),
    ("ts_cloud", False, True),
    ("ts_text_cloud", True, True),
]


def parse_targets(raw: str) -> list[str]:
    targets: list[str] = []
    for part in raw.split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in TARGET_ALIASES:
            raise ValueError(f"unknown target '{part}'. Use all/agri/resident/proxy_industry.")
        for target in TARGET_ALIASES[key]:
            if target not in targets:
                targets.append(target)
    return targets


def build_base_cmd(target: str, output_dir: Path) -> list[str]:
    return [
        sys.executable,
        str(ENTRY),
        "--processed_dir",
        str(PROCESSED_DIR),
        "--cloud_img_dir",
        str(CLOUD_IMG_DIR),
        "--window_text_csv",
        str(WINDOW_TEXT_CSV),
        "--outputs_root",
        str(PROJECT_ROOT / "teamC_aurora" / "outputs"),
        TARGET_FLAGS[target],
        "--output_dir",
        str(output_dir),
        "--seq_len",
        "7",
        "--fit_stride",
        "1",
        "--fit_points",
        "0",
        "--weight_min",
        "0.6",
    ]


def add_robust_args(cmd: list[str]) -> list[str]:
    return cmd + [
        "--use_robust",
        "--robust_csv",
        str(ROBUST_CSV),
        "--robust_key_col",
        ROBUST_KEY_COL,
        "--robust_value_col",
        ROBUST_VALUE_COL,
    ]


def build_jobs(experiment: str, targets: list[str]) -> list[tuple[str, list[str], Path]]:
    jobs: list[tuple[str, list[str], Path]] = []

    if experiment in {"all", "robust"}:
        for target in targets:
            for use_robust in (False, True):
                name = f"robust_aurora_{target}" if use_robust else f"aurora_{target}"
                output_dir = OUTPUT_ROOT / "robust" / name
                cmd = build_base_cmd(target, output_dir)
                if use_robust:
                    cmd = add_robust_args(cmd)
                jobs.append((name, cmd, output_dir))

    if experiment in {"all", "modality"}:
        for target in targets:
            for modality, use_text, use_cloud in MODALITIES:
                name = f"robust_aurora_{modality}_{target}"
                output_dir = OUTPUT_ROOT / "modality" / name
                cmd = add_robust_args(build_base_cmd(target, output_dir))
                if not use_text:
                    cmd.append("--disable_text")
                if not use_cloud:
                    cmd.append("--disable_cloud")
                jobs.append((name, cmd, output_dir))

    return jobs


def format_seconds(seconds: float) -> str:
    seconds_i = int(seconds)
    h, rem = divmod(seconds_i, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def safe_decode(data: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def run_one(name: str, cmd: list[str], index: int, total: int, dry_run: bool) -> dict:
    log_dir = OUTPUT_ROOT / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{name}.stdout.txt"
    stderr_path = log_dir / f"{name}.stderr.txt"
    combined_path = log_dir / f"{name}.combined.txt"

    print("\n" + "=" * 100)
    print(f"[RUN {index}/{total}] {name}")
    print("[CMD]", " ".join(cmd))
    print("=" * 100)

    if dry_run:
        text = "DRY_RUN\n" + " ".join(cmd) + "\n"
        stdout_path.write_text(text, encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        combined_path.write_text(text, encoding="utf-8")
        return {
            "name": name,
            "status": "dry_run",
            "returncode": 0,
            "cmd": cmd,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "combined": str(combined_path),
        }

    start = time.time()
    chunks: list[str] = []
    with combined_path.open("w", encoding="utf-8", errors="replace") as f_combined:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        last_tick = time.time()
        try:
            while True:
                if proc.stdout is None:
                    break
                raw = proc.stdout.readline()
                if raw:
                    text = safe_decode(raw)
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    f_combined.write(text)
                    f_combined.flush()
                    chunks.append(text)
                elif proc.poll() is not None:
                    break
                else:
                    now = time.time()
                    if now - last_tick >= 30:
                        elapsed = format_seconds(now - start)
                        print(f"[RUNNING] {name} elapsed={elapsed}")
                        last_tick = now
                    time.sleep(0.2)

            if proc.stdout is not None:
                remainder = proc.stdout.read()
                if remainder:
                    text = safe_decode(remainder)
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    f_combined.write(text)
                    f_combined.flush()
                    chunks.append(text)

            returncode = proc.wait()
        finally:
            if proc.stdout is not None:
                proc.stdout.close()

    elapsed = format_seconds(time.time() - start)
    combined_text = "".join(chunks)
    stdout_path.write_text(combined_text, encoding="utf-8", errors="replace")
    stderr_path.write_text(combined_text if returncode != 0 else "", encoding="utf-8", errors="replace")
    return {
        "name": name,
        "status": "ok" if returncode == 0 else "failed",
        "returncode": returncode,
        "elapsed": elapsed,
        "cmd": cmd,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "combined": str(combined_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser("Unified Aurora internal ablation runner")
    parser.add_argument("--experiment", choices=["all", "robust", "modality"], default="all")
    parser.add_argument("--targets", type=str, default="all")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    targets = parse_targets(args.targets)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(args.experiment, targets)
    print("[PLAN]")
    print(f"- output_root = {OUTPUT_ROOT}")
    print(f"- experiment = {args.experiment}")
    print(f"- targets = {targets}")
    print("- protocol = seq_len=7, fit_stride=1, fit_points=0, weight_min=0.6")
    print(f"- total_jobs = {len(jobs)}")

    iterator = enumerate(jobs, start=1)
    if tqdm is not None:
        iterator = tqdm(list(iterator), desc="overall", unit="job")

    summary: list[dict] = []
    total = len(jobs)
    for index, (name, cmd, _) in iterator:
        result = run_one(name, cmd, index, total, args.dry_run)
        summary.append(result)

    summary_path = OUTPUT_ROOT / "run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVE] {summary_path}")

    failed = [item for item in summary if item["status"] == "failed"]
    if failed:
        print("\n[FAILED]")
        for item in failed:
            print(f"- {item['name']}: {item['stderr']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
