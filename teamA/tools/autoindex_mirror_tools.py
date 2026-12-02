# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import json
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, unquote

import requests
from bs4 import BeautifulSoup

from agno.tools import tool


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _md5_bytes(b: bytes) -> str:
    h = hashlib.md5()
    h.update(b)
    return h.hexdigest()


def _url_to_local_path(url: str, raw_root: str) -> str:
    """
    保留原目录结构：
    http://dianlijiliang.cn/forecast_40_days/a.nc -> raw_root/forecast_40_days/a.nc
    """
    u = urlparse(url)
    path = unquote(u.path.lstrip("/"))  # 解码中文路径
    if path.endswith("/"):
        path = path + "index.html"
    return os.path.join(raw_root, path)


def _is_dir_href(href: str) -> bool:
    return href.endswith("/")


def _get_ext(path: str) -> str:
    base = os.path.basename(path)
    if "." not in base:
        return ""
    return "." + base.split(".")[-1].lower()


def _parse_autoindex_links(html: str, page_url: str) -> List[str]:
    """
    解析 autoindex 页面中的 <a href="..."> 列表。
    """
    soup = BeautifulSoup(html, "html.parser")
    out: List[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href in ("../", "./", "/"):
            continue
        # 有些 autoindex 会把当前目录写成相对路径
        full = urljoin(page_url, href)
        out.append(full)
    # 去重保持顺序
    seen = set()
    uniq = []
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def _download_file(session: requests.Session, url: str, timeout_sec: int, raw_root: str) -> Dict[str, Any]:
    r = session.get(url, timeout=timeout_sec, allow_redirects=True)
    r.raise_for_status()

    content = r.content
    md5 = _md5_bytes(content)
    ct = r.headers.get("Content-Type", "")

    local_path = _url_to_local_path(url, raw_root)
    _ensure_dir(os.path.dirname(local_path))
    with open(local_path, "wb") as f:
        f.write(content)

    return {
        "url": url,
        "final_url": r.url,
        "content_type": ct,
        "bytes": len(content),
        "md5": md5,
        "saved_path": os.path.abspath(local_path),
    }


@tool
def mirror_autoindex_roots(
    base_url: str,
    roots: List[str],
    raw_root: str = "teamA/outputs/raw_site",
    manifest_dir: str = "teamA/outputs/manifest",
    timeout_sec: int = 60,
    allowed_ext: Optional[List[str]] = None,
    max_files: int = 200000,
    max_depth: int = 50,
) -> Dict[str, Any]:
    """
    针对 autoindex 目录列表的“全量下载器”：
    - 从 roots 目录开始递归
    - 子目录继续递归
    - 文件按 allowed_ext 过滤后下载
    - 保留原目录结构写入 raw_root
    - 输出 manifest.json
    """
    if allowed_ext is None:
        allowed_ext = [".nc", ".xlsx", ".xls", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".txt", ".html", ".csv", ".json", ".zip", ".pdf"]

    _ensure_dir(raw_root)
    _ensure_dir(manifest_dir)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
    })

    # queue: (url, depth, parent)
    queue: List[Tuple[str, int, str]] = []
    for r in roots:
        start = urljoin(base_url.rstrip("/") + "/", r.lstrip("/"))
        if not start.endswith("/"):
            start += "/"
        queue.append((start, 0, "seed"))

    visited_dirs: Set[str] = set()
    downloaded = 0
    items: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    while queue:
        dir_url, depth, parent = queue.pop(0)
        if dir_url in visited_dirs:
            continue
        visited_dirs.add(dir_url)

        if depth > max_depth:
            continue
        if downloaded >= max_files:
            break

        try:
            resp = session.get(dir_url, timeout=timeout_sec)
            resp.raise_for_status()
            ct = resp.headers.get("Content-Type", "").lower()

            # 目录页一般是 text/html
            if "text/html" not in ct:
                # 有些服务器目录URL直接返回文件流（少见），当文件处理
                ext = _get_ext(urlparse(dir_url).path)
                if ext in allowed_ext:
                    one = _download_file(session, dir_url, timeout_sec, raw_root)
                    one.update({"type": "file", "referrer": parent, "depth": depth})
                    items.append(one)
                    downloaded += 1
                continue

            links = _parse_autoindex_links(resp.text, dir_url)

            for lk in links:
                path = urlparse(lk).path
                if _is_dir_href(path):
                    # 子目录递归
                    if lk not in visited_dirs:
                        queue.append((lk, depth + 1, dir_url))
                else:
                    ext = _get_ext(path)
                    if ext and (ext not in allowed_ext):
                        continue
                    # 没扩展名的文件（少见）默认不下，避免误抓；需要再加规则
                    if not ext:
                        continue

                    try:
                        one = _download_file(session, lk, timeout_sec, raw_root)
                        one.update({"type": "file", "referrer": dir_url, "depth": depth})
                        items.append(one)
                        downloaded += 1
                        if downloaded >= max_files:
                            break
                    except Exception as e:
                        errors.append({"url": lk, "error": repr(e), "referrer": dir_url})

        except Exception as e:
            errors.append({"url": dir_url, "error": repr(e), "referrer": parent})

    manifest = {
        "project": "teamA_autoindex_mirror",
        "time": datetime.now().isoformat(),
        "base_url": base_url,
        "roots": roots,
        "raw_root": os.path.abspath(raw_root),
        "downloaded_files": downloaded,
        "visited_dirs": len(visited_dirs),
        "items": items,
        "errors": errors,
        "limits": {"max_files": max_files, "max_depth": max_depth, "allowed_ext": allowed_ext},
    }

    mf_path = os.path.join(manifest_dir, f"manifest_{_now_tag()}.json")
    with open(mf_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return {
        "manifest_path": os.path.abspath(mf_path),
        "raw_root": os.path.abspath(raw_root),
        "downloaded_files": downloaded,
        "visited_dirs": len(visited_dirs),
        "errors_count": len(errors),
    }