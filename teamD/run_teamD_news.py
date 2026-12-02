from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List

import yaml

from teamD.agents.news_event_agent import NewsEventExtractorAgent
from teamD.tools.news_io_tools import (
    dedup_events,
    events_to_window_text_csv,
    list_txt_files,
    load_jsonl,
    read_text,
    sha1_text,
    split_long_text,
    write_jsonl,
)
'''
# TeamD news agent template

运行前：
1. 把 `teamD/` 复制到你的项目根目录。
2. 修改 `teamD/configs/teamD_news.yaml` 里的模型配置。
3. 确保 `E:/pycharm/Agno_prediction/dataset/news` 里有 txt。

运行：
```bash
python -m teamD.run_teamD_news --config teamD/configs/teamD_news.yaml```

输出：
- `data/processed/news/events_llm/events.jsonl`
- `data/processed/aurora_inputs/text_desc/window_text.csv`
'''

# 按你自己环境改模型导入。这里先给 OpenAIChat 模板。
def build_model(provider: str, model_id: str):
    provider = provider.lower().strip()
    if provider == "openai":
        from agno.models.openai import OpenAIChat
        return OpenAIChat(id=model_id)
    if provider == "deepseek":
        from agno.models.deepseek import DeepSeek
        return DeepSeek(id=model_id)
    if provider == "openrouter":
        from agno.models.openai import OpenAIChat
        # 如你走 OpenRouter/OpenAI 兼容接口，可在这里补 base_url/api_key
        return OpenAIChat(id=model_id)
    raise ValueError(f"暂不支持 provider={provider}，请在 build_model() 里补充。")


def try_date_hint(text: str) -> str:
    m = re.search(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})", text)
    if not m:
        return ""
    y, mo, d = m.groups()
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"

def is_likely_text(text: str) -> bool:
    if not text or len(text.strip()) < 20:
        return False
    bad = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t")
    ratio = bad / max(len(text), 1)
    return ratio < 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="teamD/configs/teamD_news.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    raw_txt_dir = cfg["input"]["raw_txt_dir"]
    region_default = cfg["input"].get("region_default", "焦作")
    events_jsonl = cfg["output"]["events_jsonl"]
    window_text_csv = cfg["output"]["window_text_csv"]

    provider = cfg["llm"].get("provider", "openai")
    model_id = cfg["llm"].get("model_id", "gpt-4.1-mini")
    max_events_per_day = int(cfg["llm"].get("max_events_per_day", 4))
    chunk_chars = int(cfg["llm"].get("chunk_chars", 3500))
    force_rerun = bool(cfg["llm"].get("force_rerun", False))

    files = list_txt_files(raw_txt_dir)
    if not files:
        raise SystemExit(f"没有找到 txt: {raw_txt_dir}")

    existing = load_jsonl(events_jsonl)
    done_hashes = {row.get("doc_sha1", "") for row in existing if row.get("doc_sha1")}

    model = build_model(provider, model_id)
    agent = NewsEventExtractorAgent(model=model, region_default=region_default)

    new_rows: List[Dict[str, Any]] = []
    for fp in files:
        text = read_text(fp)
        if not is_likely_text(text):
            print(f"[skip] not clean text: {fp}")
            continue
        doc_sha1 = sha1_text(text)
        if (not force_rerun) and doc_sha1 in done_hashes:
            print(f"[skip] already processed: {fp}")
            continue

        chunks = split_long_text(text, max_chars=chunk_chars)
        title = Path(fp).stem
        date_hint = try_date_hint(text)
        doc_events: List[Dict[str, Any]] = []

        for idx, chunk in enumerate(chunks, start=1):
            evs = agent.extract_events(
                chunk,
                source_file=fp,
                title=title if len(chunks) == 1 else f"{title}#chunk{idx}",
                publish_date_hint=date_hint,
            )
            for ev in evs:
                ev["doc_sha1"] = doc_sha1
                ev["chunk_id"] = idx
            doc_events.extend(evs)

        doc_events = dedup_events(doc_events)
        print(f"[ok] {fp} -> events={len(doc_events)}")
        new_rows.extend(doc_events)

    if new_rows:
        write_jsonl(events_jsonl, new_rows, mode="a" if Path(events_jsonl).exists() else "w")

    all_events = dedup_events(load_jsonl(events_jsonl))
    write_jsonl(events_jsonl, all_events, mode="w")
    df = events_to_window_text_csv(all_events, window_text_csv, max_events_per_day=max_events_per_day)

    print(f"[save] events_jsonl = {events_jsonl}")
    print(f"[save] window_text_csv = {window_text_csv}")
    print(f"[done] docs={len(files)}, total_events={len(all_events)}, window_rows={len(df)}")


if __name__ == "__main__":
    main()
