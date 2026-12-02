from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from agno.agent import Agent
from pydantic import ValidationError

from teamD.tools.news_schema import Event, EventBatch


class NewsEventExtractorAgent:
    def __init__(self, model: Any, region_default: str = "焦作"):
        self.region_default = region_default
        self.agent = Agent(
            model=model,
            description="把新闻、公告、调度通知抽取成可用于购电预测的事件结构。",
            instructions=[
                "你只做事件抽取，不写散文总结。",
                "输出必须严格符合 EventBatch schema。",
                "优先抽取会影响购电/负荷的事件：天气预警、停电检修、调度保供、节假日、政策与能耗管控。",
                f"若文本没明确地区，则 region 默认填 {region_default}。",
                "若时间窗口不明确，使用发布日期所在自然日 00:00 到 23:59。",
                "intensity 表示影响强度，0 到 1。",
                "confidence 表示抽取可信度，0 到 1。",
                "direction 只能填 up/down/volatile/unknown。",
                "scope 只能填 industry/resident/agri/all/unknown。",
                "evidence 保留 1 到 3 条原文关键句，不要编造。",
                "一篇文档可以抽取多条事件；没有有效事件时返回空 events。",
            ],
            output_schema=EventBatch,
            structured_outputs=True,
            use_json_mode=True,
            markdown=False,
            parse_response=True,
            retries=1,
        )

    def _coerce_batch(self, resp: Any) -> EventBatch:
        if isinstance(resp, EventBatch):
            return resp

        if hasattr(resp, "content"):
            content = resp.content
            if isinstance(content, EventBatch):
                return content
            if isinstance(content, dict):
                return EventBatch.model_validate(content)
            if isinstance(content, str):
                return EventBatch.model_validate(json.loads(content))

        if hasattr(resp, "response"):
            content = resp.response
            if isinstance(content, EventBatch):
                return content
            if isinstance(content, dict):
                return EventBatch.model_validate(content)
            if isinstance(content, str):
                return EventBatch.model_validate(json.loads(content))

        if isinstance(resp, dict):
            return EventBatch.model_validate(resp)

        if isinstance(resp, str):
            return EventBatch.model_validate(json.loads(resp))

        raise TypeError(f"无法解析 Agno 返回类型: {type(resp)}")

    def extract_events(
        self,
        text: str,
        *,
        source_file: str,
        title: Optional[str] = None,
        publish_date_hint: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        payload = {
            "task": "从输入文本抽取影响购电/负荷的事件",
            "publish_date_hint": publish_date_hint or "",
            "source_file": source_file,
            "title": title or "",
            "text": text,
        }

        # 关键修复：传给 Agno 的必须是字符串，不要直接传 dict
        prompt = (
            "请根据下面的输入抽取事件，并严格输出 EventBatch JSON。\n"
            "不要输出解释，不要输出 markdown。\n\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

        resp = self.agent.run(prompt)
        batch = self._coerce_batch(resp)

        out: List[Dict[str, Any]] = []
        for ev in batch.events:
            data = ev.model_dump()
            if not data.get("region"):
                data["region"] = self.region_default
            data["source_file"] = source_file
            data["title"] = title or ""
            try:
                data = Event.model_validate(data).model_dump()
            except ValidationError:
                continue
            out.append(data)
        return out