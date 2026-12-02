r'''
(.venv) PS E:\pycharm\Agno_prediction> python teamA/run_teamA.py
'''
# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import yaml
from typing import Any, Dict

from tools.autoindex_sync_tools import (
    list_remote_files_autoindex,
    list_local_files,
    diff_remote_local,
    confirm_cli,
    download_files,
    write_sync_reports,
)


def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_cfg(os.path.join("teamA", "config.yaml"))

    base_url = cfg["site"]["base_url"]
    roots = cfg["site"]["roots"]
    timeout_sec = int(cfg["site"].get("timeout_sec", 60))

    sync_cfg = cfg["sync"]
    raw_root = sync_cfg["raw_root"]
    manifest_dir = sync_cfg["manifest_dir"]
    sync_dir = sync_cfg["sync_dir"]

    os.makedirs(raw_root, exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)
    os.makedirs(sync_dir, exist_ok=True)

    allowed_ext = sync_cfg.get("allowed_ext", [])
    max_files = int(sync_cfg.get("max_files", 200000))
    max_depth = int(sync_cfg.get("max_depth", 50))
    confirm_before = bool(sync_cfg.get("confirm_before_download", True))

    progress_every = int(cfg.get("logging", {}).get("progress_every", 50))

    print("=== TeamA Sync (autoindex) ===")
    print(f"base_url: {base_url}")
    print(f"roots: {roots}")
    print(f"raw_root: {raw_root}")
    print(f"allowed_ext: {allowed_ext}")
    print("Step1) 扫描远端目录...")

    remote = list_remote_files_autoindex(
        base_url=base_url,
        roots=roots,
        timeout_sec=timeout_sec,
        allowed_ext=allowed_ext,
        max_files=max_files,
        max_depth=max_depth,
    )
    print(f"远端文件数: {len(remote)}")

    print("Step2) 扫描本地目录...")
    local = list_local_files(raw_root=raw_root, compute_md5=False)
    print(f"本地文件数: {len(local)}")

    print("Step3) 计算差异...")
    diff = diff_remote_local(remote=remote, local=local)
    s = diff["summary"]
    print(f"差异汇总: remote={s['remote_files']} local={s['local_files']} missing={s['missing']} orphan={s['orphan']}")

    if s["missing"] == 0:
        print("✅ 本地已是最全（至少在‘缺失补全’意义下）。")
        reports = write_sync_reports(diff=diff, downloaded_result=None, sync_dir=sync_dir)
        print("已写出报告：")
        for k, v in reports.items():
            print(f"- {k}: {v}")
        return

    print("\n缺失文件预览(top20)：")
    for x in diff["missing"][:20]:
        print(" -", x["rel_path"])

    do_download = True
    if confirm_before:
        do_download = confirm_cli(f"\n发现缺失 {s['missing']} 个文件，是否下载补全？(y/n): ")

    downloaded_result = None
    if do_download:
        print("Step4) 开始增量下载 missing 文件...")
        downloaded_result = download_files(
            items=diff["missing"],
            raw_root=raw_root,
            timeout_sec=timeout_sec,
            progress_every=progress_every,
        )
        print(f"下载完成：ok={downloaded_result['ok']} err={downloaded_result['err']}")
    else:
        print("已取消下载，仅生成差异报告。")

    reports = write_sync_reports(diff=diff, downloaded_result=downloaded_result, sync_dir=sync_dir)
    print("\n已写出报告：")
    for k, v in reports.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
