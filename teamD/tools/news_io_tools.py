from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def list_txt_files(raw_txt_dir: str) -> List[str]:
    root = Path(raw_txt_dir)
    if not root.exists():
        return []
    return [str(p) for p in sorted(root.rglob("*.txt"))]


def read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def split_long_text(text: str, max_chars: int = 3500) -> List[str]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    if len(text) <= max_chars:
        return [text]

    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[str] = []
    cur = ""
    for p in paras:
        if not cur:
            cur = p
        elif len(cur) + 2 + len(p) <= max_chars:
            cur += "\n\n" + p
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)

    if len(chunks) == 1 and len(chunks[0]) > max_chars:
        lines = []
        s = chunks[0]
        for i in range(0, len(s), max_chars):
            lines.append(s[i:i + max_chars])
        return lines
    return chunks


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]], mode: str = "w") -> None:
    ensure_parent(path)
    with Path(path).open(mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def dedup_events(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for row in rows:
        region = row.get("region", "")
        et = row.get("event_type", "")
        tw = row.get("time_window", {}) or {}
        start = tw.get("start", "")
        end = tw.get("end", "")
        ev0 = "|".join(row.get("evidence", [])[:1])
        key = (region, et, start, end, ev0)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def render_event_line(ev: Dict[str, Any]) -> str:
    tw = ev.get("time_window", {}) or {}
    evi = ""
    if ev.get("evidence"):
        e0 = re.sub(r"\s+", " ", str(ev["evidence"][0])).strip()
        evi = e0[:60] + ("…" if len(e0) > 60 else "")
    line = (
        f"REG={ev.get('region', '')}; "
        f"EVT={ev.get('event_type', 'Other')}; "
        f"WIN={tw.get('start', '')}~{tw.get('end', '')}; "
        f"INT={float(ev.get('intensity', 0.0)):.2f}; "
        f"IMP={ev.get('direction', 'unknown')}; "
        f"SCOPE={ev.get('scope', 'unknown')}; "
        f"CONF={float(ev.get('confidence', 0.0)):.2f}"
    )
    if evi:
        line += f"; EVID={evi}"
    return line


def events_to_window_text_csv(
    events: List[Dict[str, Any]],
    out_csv: str | Path,
    max_events_per_day: int = 4,
) -> pd.DataFrame:
    rows = []
    for ev in events:
        tw = ev.get("time_window", {}) or {}
        start = str(tw.get("start", "")).strip()
        if not start:
            continue
        date = start.split(" ")[0].replace("-", "")
        rows.append({"date": date, "region": ev.get("region", ""), "event": ev})

    if not rows:
        df = pd.DataFrame(columns=["date", "region", "text", "n_events"])
        ensure_parent(out_csv)
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        return df

    df = pd.DataFrame(rows)
    out_rows = []
    for (date, region), g in df.groupby(["date", "region"]):
        evs = list(g["event"])
        evs.sort(key=lambda x: (float(x.get("confidence", 0)), float(x.get("intensity", 0))), reverse=True)
        evs = evs[:max_events_per_day]
        out_rows.append(
            {
                "date": date,
                "region": region,
                "text": "\n".join(render_event_line(e) for e in evs),
                "n_events": len(g),
            }
        )

    out_df = pd.DataFrame(out_rows).sort_values(["date", "region"]).reset_index(drop=True)
    ensure_parent(out_csv)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_df
