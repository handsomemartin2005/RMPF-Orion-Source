# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import re
import json
import csv
import time
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, urldefrag, unquote

import requests
from bs4 import BeautifulSoup


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _md5_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _get_ext(path: str) -> str:
    base = os.path.basename(path)
    if "." not in base:
        return ""
    return "." + base.split(".")[-1].lower()


def _is_dir_url(url: str) -> bool:
    return urlparse(url).path.endswith("/")


def _url_path(url: str) -> str:
    return unquote(urlparse(url).path)


def _rel_path_from_url(url: str) -> str:
    # 保留站点目录结构：/forecast_40_days/a.nc -> forecast_40_days/a.nc
    p = _url_path(url).lstrip("/")
    if p.endswith("/"):
        # 目录不用当文件
        return p
    return p


def _local_path(raw_root: str, rel_path: str) -> str:
    return os.path.join(raw_root, rel_path.replace("/", os.sep))


def _parse_autoindex_links(html: str, page_url: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    out: List[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href in ("../", "./", "/"):
            continue
        full = urljoin(page_url, href)
        full, _ = urldefrag(full)
        out.append(full)

    # 去重
    seen = set()
    uniq = []
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def list_remote_files_autoindex(
    base_url: str,
    roots: List[str],
    timeout_sec: int = 60,
    allowed_ext: Optional[List[str]] = None,
    max_files: int = 200000,
    max_depth: int = 50,
) -> List[Dict[str, Any]]:
    """
    递归扫描 autoindex 目录，返回远端文件清单（不下载）：
    每条：{url, rel_path, ext}
    """
    if allowed_ext is None:
        allowed_ext = [".nc", ".xlsx", ".xls", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".txt", ".html", ".csv", ".json", ".zip", ".pdf"]

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
    })

    queue: List[Tuple[str, int]] = []
    for r in roots:
        start = urljoin(base_url.rstrip("/") + "/", r.lstrip("/"))
        if not start.endswith("/"):
            start += "/"
        queue.append((start, 0))

    visited_dirs: Set[str] = set()
    files: List[Dict[str, Any]] = []

    while queue:
        dir_url, depth = queue.pop(0)
        if dir_url in visited_dirs:
            continue
        visited_dirs.add(dir_url)

        if depth > max_depth:
            continue
        if len(files) >= max_files:
            break

        resp = session.get(dir_url, timeout=timeout_sec)
        resp.raise_for_status()
        ct = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" not in ct:
            # 非目录页，跳过
            continue

        links = _parse_autoindex_links(resp.text, dir_url)
        for lk in links:
            path = _url_path(lk)
            if path.endswith("/"):
                # 子目录
                if lk not in visited_dirs:
                    queue.append((lk, depth + 1))
                continue

            ext = _get_ext(path)
            if ext and ext not in allowed_ext:
                continue
            if not ext:
                # 没扩展名默认不抓，避免误抓
                continue

            rel_path = _rel_path_from_url(lk)
            files.append({"url": lk, "rel_path": rel_path, "ext": ext})
            if len(files) >= max_files:
                break

    return files


def list_local_files(
    raw_root: str,
    compute_md5: bool = False,
) -> List[Dict[str, Any]]:
    """
    扫描本地 raw_root，返回本地文件索引（相对路径、大小、mtime、可选md5）
    """
    out: List[Dict[str, Any]] = []
    if not os.path.exists(raw_root):
        return out

    for root, _, files in os.walk(raw_root):
        for fn in files:
            abs_path = os.path.join(root, fn)
            rel_path = os.path.relpath(abs_path, raw_root).replace("\\", "/")
            st = os.stat(abs_path)
            item = {
                "rel_path": rel_path,
                "size": int(st.st_size),
                "mtime": float(st.st_mtime),
            }
            if compute_md5:
                item["md5"] = _md5_file(abs_path)
            out.append(item)
    return out


def diff_remote_local(
    remote: List[Dict[str, Any]],
    local: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    差异计算：
    - missing：远端有、本地没有
    - orphan：本地有、远端没有（可忽略）
    - outdated：需要额外校验（默认空，除非你启用 head 校验）
    """
    remote_map = {x["rel_path"]: x for x in remote}
    local_map = {x["rel_path"]: x for x in local}

    missing = []
    for rp, r in remote_map.items():
        if rp not in local_map:
            missing.append(r)

    orphan = []
    for rp, l in local_map.items():
        if rp not in remote_map:
            orphan.append(l)

    return {
        "summary": {
            "remote_files": len(remote),
            "local_files": len(local),
            "missing": len(missing),
            "orphan": len(orphan),
            "outdated": 0,
        },
        "missing": missing,
        "outdated": [],
        "orphan": orphan,
    }


def confirm_cli(prompt: str) -> bool:
    while True:
        ans = input(prompt).strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("请输入 y 或 n")


def download_files(
    items: List[Dict[str, Any]],
    raw_root: str,
    timeout_sec: int = 60,
    progress_every: int = 50,
) -> Dict[str, Any]:
    """
    增量下载（missing/outdated 列表），保持目录结构。
    items: [{"url":..., "rel_path":...}, ...]
    """
    _ensure_dir(raw_root)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
    })

    ok = 0
    err = 0
    downloaded: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for i, it in enumerate(items, 1):
        url = it["url"]
        rel_path = it["rel_path"]
        save_path = _local_path(raw_root, rel_path)

        try:
            r = session.get(url, timeout=timeout_sec, allow_redirects=True)
            r.raise_for_status()
            content = r.content

            _ensure_dir(os.path.dirname(save_path))
            with open(save_path, "wb") as f:
                f.write(content)

            md5 = hashlib.md5(content).hexdigest()
            downloaded.append({
                "url": url,
                "final_url": r.url,
                "rel_path": rel_path,
                "saved_path": os.path.abspath(save_path),
                "bytes": len(content),
                "content_type": r.headers.get("Content-Type", ""),
                "md5": md5,
            })
            ok += 1

            if progress_every > 0 and i % progress_every == 0:
                print(f"[download] {i}/{len(items)} done, ok={ok}, err={err}")

        except Exception as e:
            err += 1
            errors.append({"url": url, "rel_path": rel_path, "error": repr(e)})

    return {"ok": ok, "err": err, "downloaded": downloaded, "errors": errors}


def write_sync_reports(
    diff: Dict[str, Any],
    downloaded_result: Optional[Dict[str, Any]],
    sync_dir: str,
) -> Dict[str, Any]:
    _ensure_dir(sync_dir)
    tag = _now_tag()

    # summary txt
    summary_path = os.path.join(sync_dir, f"sync_summary_{tag}.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(diff["summary"], ensure_ascii=False, indent=2))
        f.write("\n\n")
        f.write(f"missing_preview(top20):\n")
        for x in diff["missing"][:20]:
            f.write(f"- {x['rel_path']}\n")

    # diff csv
    csv_path = os.path.join(sync_dir, f"diff_report_{tag}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["status", "rel_path", "url"])
        for x in diff["missing"]:
            w.writerow(["missing", x["rel_path"], x["url"]])
        for x in diff.get("outdated", []):
            w.writerow(["outdated", x["rel_path"], x["url"]])

    # downloaded json
    dl_path = os.path.join(sync_dir, f"downloaded_{tag}.json")
    with open(dl_path, "w", encoding="utf-8") as f:
        json.dump(downloaded_result or {}, f, ensure_ascii=False, indent=2)

    # diff json
    diff_path = os.path.join(sync_dir, f"diff_{tag}.json")
    with open(diff_path, "w", encoding="utf-8") as f:
        json.dump(diff, f, ensure_ascii=False, indent=2)

    return {
        "summary_path": os.path.abspath(summary_path),
        "diff_csv_path": os.path.abspath(csv_path),
        "diff_json_path": os.path.abspath(diff_path),
        "downloaded_json_path": os.path.abspath(dl_path),
    }