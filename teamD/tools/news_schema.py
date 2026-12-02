from __future__ import annotations

from typing import Dict, List, Literal
from pydantic import BaseModel, Field

EventType = Literal[
    "WeatherWarning", "Outage", "DispatchNotice", "Holiday", "Policy", "Other"
]
Direction = Literal["up", "down", "volatile", "unknown"]
Scope = Literal["industry", "resident", "agri", "all", "unknown"]


class Event(BaseModel):
    region: str = Field(..., description="地区，例如 焦作")
    event_type: EventType = Field(..., description="事件类型")
    time_window: Dict[str, str] = Field(
        ..., description='{"start":"YYYY-MM-DD HH:MM","end":"YYYY-MM-DD HH:MM"}'
    )
    intensity: float = Field(..., ge=0.0, le=1.0, description="事件强度或影响程度")
    direction: Direction = Field(..., description="对购电/负荷的方向影响")
    scope: Scope = Field(..., description="主要影响对象")
    confidence: float = Field(..., ge=0.0, le=1.0, description="抽取可信度")
    evidence: List[str] = Field(default_factory=list, description="原文中的证据句")
    source_file: str = Field(default="", description="来源文件路径")
    title: str = Field(default="", description="标题或文件名")


class EventBatch(BaseModel):
    events: List[Event] = Field(default_factory=list)
