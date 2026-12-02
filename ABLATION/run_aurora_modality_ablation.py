from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# =========================
# 固定路径：按你当前项目写死
# 以后只改这里
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEAM_B_RUN = "run_teamB_jiaozuo_YYYYMMDD_HHMMSS"

ENTRY = str(PROJECT_ROOT / "teamC_aurora" / "predict_teamC_aurora.py")
PROCESSED_DIR = str(PROJECT_ROOT / "teamB" / "outputs" / TEAM_B_RUN / "processed")
CLOUD_IMG_DIR = str(PROJECT_ROOT / "dataset" / "cloud_img")
WINDOW_TEXT_CSV = str(PROJECT_ROOT / "teamD" / "outputs" / "aurora_inputs" / "text_desc" / "window_text.csv")
ROBUST_CSV = str(Path(PROCESSED_DIR) / "window_scores_and_weights.csv")
OUTPUT_ROOT = PROJECT_ROOT / "ABLATION" / "outputs" / "aurora_modality_ablation"

ROBUST_KEY_COL = "label_start"
ROBUST_VALUE_COL = "weight"

# 只跑一个目标时改这里。可选：['agri'] / ['resident'] / ['agri', 'resident']
TARGETS = ["proxy_industry"]
DRY_RUN = False

# 固定为 RobustTSF + Aurora，只做 Aurora 内部模态消融
# 时序必须始终保留，所以这里只切文本/云图
MODALITIES = [
    ("ts", False, False),
    ("ts_text", True, False),
    ("ts_cloud", False, True),
    ("ts_text_cloud", True, True),
]


def build_cmd(target: str, use_text: bool, use_cloud: bool) -> tuple[str, list[str], Path]:
    target_flag_map = {
        "agri": "--y_agri",
        "resident": "--y_resident",
        "proxy_industry": "--y_proxy_industry",
    }
    if target not in target_flag_map:
        raise ValueError(f"unsupported target: {target}")

    modality_name = "ts"
    if use_text and use_cloud:
        modality_name = "ts_text_cloud"
    elif use_text:
        modality_name = "ts_text"
    elif use_cloud:
        modality_name = "ts_cloud"

    name = f"robust_aurora_{modality_name}_{target}"
    output_dir = OUTPUT_ROOT / name

    cmd = [
        sys.executable,
        ENTRY,
        "--processed_dir", PROCESSED_DIR,
        "--cloud_img_dir", CLOUD_IMG_DIR,
        "--window_text_csv", WINDOW_TEXT_CSV,
        target_flag_map[target],
        "--output_dir", str(output_dir),
        "--use_robust",
        "--robust_csv", ROBUST_CSV,
        "--robust_key_col", ROBUST_KEY_COL,
        "--robust_value_col", ROBUST_VALUE_COL,
    ]

    if not use_text:
        cmd.append("--disable_text")
    if not use_cloud:
        cmd.append("--disable_cloud")

    return name, cmd, output_dir


def _format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _safe_decode(data: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            return data.decode(enc)
        except Exception:
            pass
    return data.decode("utf-8", errors="replace")


def run_one(name: str, cmd: list[str], index: int, total: int) -> dict:
    log_dir = OUTPUT_ROOT / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{name}.stdout.txt"
    stderr_path = log_dir / f"{name}.stderr.txt"
    combined_path = log_dir / f"{name}.combined.txt"

    print("\n" + "=" * 100)
    print(f"[RUN {index}/{total}] {name}")
    print("[CMD]", " ".join(cmd))
    print("=" * 100)

    if DRY_RUN:
        dry_text = "DRY_RUN\n" + " ".join(cmd)
        stdout_path.write_text(dry_text, encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        combined_path.write_text(dry_text, encoding="utf-8")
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
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )

        if tqdm is not None:
            live_bar = tqdm(
                total=1,
                desc=f"{name}",
                bar_format="{desc}: [{bar}] elapsed={postfix}",
                leave=True,
            )
            live_bar.set_postfix_str("00:00")
        else:
            live_bar = None
            print(f"[INFO] running {name} ...")

        last_tick = time.time()
        try:
            while True:
                if process.stdout is None:
                    break
                raw = process.stdout.readline()
                if raw:
                    text = _safe_decode(raw)
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    f_combined.write(text)
                    f_combined.flush()
                    chunks.append(text)
                elif process.poll() is not None:
                    break
                else:
                    now = time.time()
                    if now - last_tick >= 1.0:
                        elapsed = _format_seconds(now - start)
                        if live_bar is not None:
                            live_bar.set_postfix_str(elapsed)
                            live_bar.refresh()
                        else:
                            print(f"[RUNNING] {name} elapsed={elapsed}")
                        last_tick = now
                    time.sleep(0.1)

            if process.stdout is not None:
                remainder = process.stdout.read()
                if remainder:
                    text = _safe_decode(remainder)
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    f_combined.write(text)
                    f_combined.flush()
                    chunks.append(text)

            returncode = process.wait()
            elapsed = _format_seconds(time.time() - start)
            if live_bar is not None:
                live_bar.n = 1
                live_bar.set_postfix_str(elapsed)
                live_bar.refresh()
                live_bar.close()
        finally:
            if process.stdout is not None:
                process.stdout.close()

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
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, list[str], Path]] = []
    for target in TARGETS:
        for _, use_text, use_cloud in MODALITIES:
            jobs.append(build_cmd(target, use_text, use_cloud))

    summary: list[dict] = []
    total = len(jobs)

    print("\n[PLAN]")
    print(f"- OUTPUT_ROOT = {OUTPUT_ROOT}")
    print(f"- TARGETS = {TARGETS}")
    print("- MODALITIES = ['ts', 'ts_text', 'ts_cloud', 'ts_text_cloud']")
    print("- fixed outer framework = RobustTSF + Aurora")

    if tqdm is not None:
        overall = tqdm(total=total, desc="overall", unit="job")
    else:
        overall = None
        print(f"[INFO] total jobs = {total}")

    for i, (name, cmd, _) in enumerate(jobs, start=1):
        result = run_one(name, cmd, i, total)
        summary.append(result)
        if overall is not None:
            overall.update(1)
            overall.set_postfix_str(name)
        else:
            print(f"[DONE {i}/{total}] {name} -> {result['status']}")

    if overall is not None:
        overall.close()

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
