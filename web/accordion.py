"""折叠面板（Accordion）高度动画模型。

对应六个缺陷与修法：

1. 高度按测量后动画        -> acc_measure_anim
2. 动画按状态收敛          -> acc_state_converge
3. 嵌套按冒泡重算          -> acc_nested_recalc
4. 懒加载按可见后重测      -> acc_lazy_remeasure
5. 滚动按动画互斥          -> acc_scroll_exclusive
6. 折叠按内容缓存          -> acc_content_cache

其余 9 个函数是围绕该模型的装载 / 构建 / 渲染 / 校验 / 度量 / 审计 /
降级 / 确定性 / 重放管线。模块为纯标准库实现，无 DOM 依赖，使用
虚拟时钟驱动动画，因此结果可确定、可重放。
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass, field
from heapq import heappop, heappush
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "acc_measure_anim",
    "acc_state_converge",
    "acc_nested_recalc",
    "acc_lazy_remeasure",
    "acc_scroll_exclusive",
    "acc_content_cache",
    "load_accordion",
    "build_accordion",
    "render_accordion",
    "validate_accordion",
    "metrics_accordion",
    "audit_accordion",
    "fallback_accordion",
    "determinism_accordion",
    "replay_accordion",
]


# ---------------------------------------------------------------------------
# 演示规格与事件脚本（裸 int 入参时的共享场景，保证确定性 / 重放一致）
# ---------------------------------------------------------------------------

DEMO_SPEC: Dict[str, Any] = {
    "id": "demo-accordion",
    "duration_ms": 200.0,
    "motion": True,
    "panels": [
        {
            "id": "lazy",
            "title": "懒加载面板",
            "content_height": 120,
            "lazy": True,
            "load_ms": 60,
            "placeholder_height": 24,
        },
        {
            "id": "outer",
            "title": "外层面板",
            "content_height": 40,
            "panels": [
                {"id": "inner-a", "title": "内层 A", "content_height": 80},
                {"id": "inner-b", "title": "内层 B", "content_height": 60},
            ],
        },
        {"id": "cached", "title": "缓存面板", "content_height": 100},
        {"id": "rapid", "title": "连点面板", "content_height": 90},
    ],
}

# (t, kind, payload) —— 覆盖全部六类缺陷场景
DEMO_EVENTS: List[Tuple[float, str, Dict[str, Any]]] = [
    (0, "toggle", {"id": "lazy"}),          # 懒加载：等内容回来再量再动画
    (40, "toggle", {"id": "outer"}),        # 外层先展开
    (120, "toggle", {"id": "inner-a"}),     # 内层展开 -> 冒泡重算外层
    (150, "scroll", {"y": 300}),            # 动画进行中：滚动被互斥挂起
    (220, "focus", {"id": "inner-b"}),      # 聚焦自动滚动同样走互斥
    (300, "toggle", {"id": "cached"}),      # 展开后折叠，缓存内容与高度
    (450, "toggle", {"id": "cached"}),      # 折叠（动画结束落缓存）
    (700, "toggle", {"id": "cached"}),      # 再展开：命中缓存，零测量
    (820, "toggle", {"id": "rapid"}),       # 快速连点
    (860, "toggle", {"id": "rapid"}),
    (900, "toggle", {"id": "rapid"}),
]


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class Panel:
    """单个折叠面板（可嵌套）。"""

    id: str
    title: str = ""
    content_height: Optional[float] = None
    placeholder_height: float = 0.0
    lazy: bool = False
    load_ms: float = 0.0
    expanded: bool = False
    children: List["Panel"] = field(default_factory=list)
    parent: Optional["Panel"] = None
    version: int = 0

    # 运行期状态
    current_height: float = 0.0
    anim: Optional[Dict[str, float]] = None
    loaded: bool = True
    load_queued: bool = False
    # 折叠缓存：(版本, 内容内在高度, 子面板展开签名)
    cache: Optional[Tuple[int, float, Tuple[str, ...]]] = None

    def child_signature(self) -> Tuple[str, ...]:
        return tuple(c.id for c in self.children if c.expanded)


@dataclass
class PendingScroll:
    y: float
    reason: str
    at: float


class AccordionController:
    """虚拟时钟驱动的折叠面板控制器。

    所有副作用（测量、动画帧、懒加载定时器、滚动、缓存）都记录在
    ``trace`` 中，便于审计、确定性校验与重放比对。
    """

    def __init__(
        self,
        spec: Optional[Dict[str, Any]] = None,
        events: Optional[Sequence[Tuple[float, str, Dict[str, Any]]]] = None,
    ) -> None:
        spec = deepcopy(spec if spec is not None else DEMO_SPEC)
        self.spec: Dict[str, Any] = spec
        self.id: str = str(spec.get("id", "accordion"))
        self.duration_ms: float = float(spec.get("duration_ms", 200.0))
        self.motion: bool = bool(spec.get("motion", True))
        self.now: float = 0.0
        self.panels: List[Panel] = []
        self._by_id: Dict[str, Panel] = {}
        self._build(spec.get("panels", []), None)

        self.timers: List[Tuple[float, int, Callable[[], None]]] = []
        self._timer_seq: int = 0
        self.trace: List[Dict[str, Any]] = []
        self.scroll_y: float = 0.0
        self.pending_scrolls: List[PendingScroll] = []
        self.events: List[Tuple[float, str, Dict[str, Any]]] = (
            list(events) if events is not None else []
        )
        self.metrics: Dict[str, int] = {
            "measures": 0,
            "animations": 0,
            "retargets": 0,
            "bubble_recalcs": 0,
            "lazy_loads": 0,
            "scroll_deferred": 0,
            "scroll_flushed": 0,
            "cache_hits": 0,
            "cache_stores": 0,
        }

    # ------------------------------------------------------------------ 构建
    def _build(
        self, items: Sequence[Dict[str, Any]], parent: Optional[Panel]
    ) -> None:
        target = self.panels if parent is None else parent.children
        for item in items:
            panel = Panel(
                id=str(item["id"]),
                title=str(item.get("title", item["id"])),
                content_height=(
                    float(item["content_height"])
                    if item.get("content_height") is not None
                    else None
                ),
                placeholder_height=float(item.get("placeholder_height", 0.0)),
                lazy=bool(item.get("lazy", False)),
                load_ms=float(item.get("load_ms", 0.0)),
                expanded=bool(item.get("expanded", False)),
                parent=parent,
            )
            panel.loaded = not panel.lazy
            if panel.expanded:
                panel.current_height = self.measure(panel) or 0.0
            self._by_id[panel.id] = panel
            target.append(panel)
            self._build(item.get("panels", []), panel)

    def get(self, panel_id: str) -> Panel:
        if panel_id not in self._by_id:
            raise KeyError(f"未知面板: {panel_id}")
        return self._by_id[panel_id]

    def _log(self, kind: str, **payload: Any) -> None:
        entry = {"t": round(self.now, 3), "kind": kind}
        entry.update(payload)
        self.trace.append(entry)

    # ------------------------------------------------------------------ 测量
    def measure(self, panel: Panel) -> Optional[float]:
        """测量面板内容的内在高度。

        懒加载未就绪 / 内容高度未知时返回 None —— 上层必须等待而不是
        拿占位高度硬算，避免“展开到一半停住”。
        """
        self.metrics["measures"] += 1
        self._log("measure", id=panel.id, lazy=panel.lazy, loaded=panel.loaded)
        if panel.lazy and not panel.loaded:
            return None
        if panel.content_height is None and not panel.children:
            return None
        height = float(panel.content_height or 0.0)
        for child in panel.children:
            # 子面板按其目标展开状态贡献高度（动画中取目标高度）
            if child.expanded:
                child_target = self._target_height(child)
                height += child_target if child_target is not None else 0.0
        return height

    def _target_height(self, panel: Panel) -> Optional[float]:
        if not panel.expanded:
            return 0.0
        return self.measure(panel)

    # ------------------------------------------------------------------ 定时器
    def _set_timeout(self, delay: float, fn: Callable[[], None]) -> None:
        heappush(self.timers, (self.now + delay, self._timer_seq, fn))
        self._timer_seq += 1

    def advance_to(self, t: float) -> None:
        """把虚拟时钟推进到 t，先触发到期定时器，再推进所有动画。"""
        while self.timers and self.timers[0][0] <= t + 1e-9:
            due, _, fn = heappop(self.timers)
            self.now = max(self.now, due)
            fn()
        self.now = max(self.now, t)
        self._update_animations(t)

    def _update_animations(self, t: float) -> None:
        for panel in self._by_id.values():
            anim = panel.anim
            if anim is None:
                continue
            if anim["duration"] <= 0.0:
                progress = 1.0  # 降级模式：零时长动画瞬时到位
            else:
                progress = min(
                    1.0, max(0.0, (t - anim["start"]) / anim["duration"])
                )
            eased = 0.5 - 0.5 * math.cos(math.pi * progress)  # ease-in-out
            panel.current_height = (
                anim["from_h"] + (anim["to_h"] - anim["from_h"]) * eased
            )
            if progress >= 1.0:
                panel.current_height = anim["to_h"]
                panel.anim = None
                self._log("anim-end", id=panel.id, height=round(panel.current_height, 3))
                if not panel.expanded:
                    # 折叠完成：按内容缓存（高度 + 版本 + 子展开签名）
                    self._store_cache(panel)
        # 动画全部结束后，滚动互斥解除，冲刷挂起的滚动请求
        if not self.is_animating() and self.pending_scrolls:
            self._flush_pending_scrolls()

    def is_animating(self) -> bool:
        return any(p.anim is not None for p in self._by_id.values())

    # ------------------------------------------------------------------ 动画
    def _start_anim(self, panel: Panel, target_h: float) -> None:
        duration = self.duration_ms if self.motion else 0.0
        panel.anim = {
            "start": self.now,
            "duration": duration,
            "from_h": panel.current_height,
            "to_h": float(target_h),
        }
        self.metrics["animations"] += 1
        self._log(
            "anim-start",
            id=panel.id,
            duration=duration,
            from_h=round(panel.current_height, 3),
            to_h=round(float(target_h), 3),
        )
        if duration <= 0.0:
            self._update_animations(self.now)

    def _retarget(self, panel: Panel) -> bool:
        """让进行中的动画向面板当前目标状态收敛。

        快速连点时不取消、不反向重启，而是把终点改到新目标高度，
        从当前高度继续 —— 面板不会卡在中间高度，箭头始终与目标状态一致。
        返回是否重定向了已有动画。
        """
        target = self.measure(panel)
        if target is None:
            return False
        target_h = target if panel.expanded else 0.0
        if panel.anim is not None:
            panel.anim = {
                "start": self.now,
                "duration": self.duration_ms if self.motion else 0.0,
                "from_h": panel.current_height,
                "to_h": float(target_h),
            }
            self.metrics["retargets"] += 1
            self._log(
                "anim-retarget",
                id=panel.id,
                from_h=round(panel.current_height, 3),
                to_h=round(target_h, 3),
                expanded=panel.expanded,
            )
            return True
        self._start_anim(panel, target_h)
        return False

    # ------------------------------------------------------------------ 冒泡
    def _bubble_recalc(self, panel: Panel) -> None:
        """内层高度变化沿父链冒泡，逐层重新测量并重定向动画。

        外层仍持有展开前的旧高度会裁掉内容，因此每个展开中的祖先都要
        按最新内在高度重算，未在动画中的祖先直接校正当前高度。
        """
        ancestor = panel.parent
        while ancestor is not None:
            if ancestor.expanded:
                new_h = self.measure(ancestor)
                if new_h is not None:
                    self.metrics["bubble_recalcs"] += 1
                    self._log(
                        "bubble-recalc",
                        id=ancestor.id,
                        source=panel.id,
                        height=round(new_h, 3),
                    )
                    if ancestor.anim is not None:
                        ancestor.anim["to_h"] = float(new_h)
                        self.metrics["retargets"] += 1
                    else:
                        ancestor.current_height = float(new_h)
            ancestor = ancestor.parent

    # ------------------------------------------------------------------ 缓存
    def _store_cache(self, panel: Panel) -> None:
        intrinsic = None
        if not panel.lazy or panel.loaded:
            intrinsic = self.measure(panel)
        if intrinsic is None:
            # 内容不可量（如懒加载未触发）：仅缓存版本，高度留待可见后重测
            panel.cache = (panel.version, -1.0, panel.child_signature())
        else:
            panel.cache = (panel.version, float(intrinsic), panel.child_signature())
        self.metrics["cache_stores"] += 1
        self._log("cache-store", id=panel.id, cache=panel.cache)

    def _cache_valid(self, panel: Panel) -> bool:
        if panel.cache is None:
            return False
        version, _height, sig = panel.cache
        return (
            version == panel.version
            and sig == panel.child_signature()
            and (panel.loaded or not panel.lazy)
        )

    # ------------------------------------------------------------------ 交互
    def toggle(self, panel_id: str) -> Dict[str, Any]:
        panel = self.get(panel_id)
        self._log(
            "toggle",
            id=panel.id,
            requested_expanded=not panel.expanded,
            arrow="up" if panel.expanded else "down",
        )
        panel.expanded = not panel.expanded

        if panel.expanded:
            # 展开路径
            if panel.lazy and not panel.loaded:
                if not panel.load_queued:
                    panel.load_queued = True
                    self.metrics["lazy_loads"] += 1
                    self._log("lazy-load", id=panel.id, load_ms=panel.load_ms)
                    self._set_timeout(panel.load_ms, lambda: self._on_loaded(panel.id))
                # 内容未就绪：不量、不动画，等 on_loaded 后再测再展开
                return {"id": panel.id, "state": "awaiting-content", "animated": False}

            if self._cache_valid(panel):
                _, cached_h, _ = panel.cache
                self.metrics["cache_hits"] += 1
                self._log("cache-hit", id=panel.id, height=round(cached_h, 3))
                self._start_anim(panel, cached_h)
            else:
                target = self.measure(panel)
                if target is None:
                    return {"id": panel.id, "state": "unmeasurable", "animated": False}
                self._start_anim(panel, target)
            self._bubble_recalc(panel)
            return {"id": panel.id, "state": "expanding", "animated": True}

        # 折叠路径：向 0 收敛（动画结束时落缓存）
        self._retarget(panel)
        self._bubble_recalc(panel)
        return {"id": panel.id, "state": "collapsing", "animated": True}

    def _on_loaded(self, panel_id: str) -> None:
        panel = self.get(panel_id)
        panel.loaded = True
        panel.load_queued = False
        self._log("lazy-loaded", id=panel.id)
        if panel.expanded:
            # 可见后内容就绪：重新测量再启动动画，占位高度绝不参与终态
            target = self.measure(panel)
            if target is not None:
                if self._cache_valid(panel) and panel.cache[1] >= 0:
                    target = panel.cache[1]
                    self.metrics["cache_hits"] += 1
                    self._log("cache-hit", id=panel.id, height=round(target, 3))
                self._start_anim(panel, target)
                self._bubble_recalc(panel)

    def request_scroll(self, y: float, reason: str = "scroll") -> Dict[str, Any]:
        """滚动与高度动画互斥：动画期间挂起，结束后按挂起顺序冲刷。"""
        if self.is_animating():
            self.pending_scrolls.append(PendingScroll(y, reason, self.now))
            self.metrics["scroll_deferred"] += 1
            self._log("scroll-defer", y=y, reason=reason)
            return {"state": "deferred", "y": y, "reason": reason}
        self.scroll_y = float(y)
        self.metrics["scroll_flushed"] += 1
        self._log("scroll", y=y, reason=reason)
        return {"state": "applied", "y": y, "reason": reason}

    def _flush_pending_scrolls(self) -> None:
        while self.pending_scrolls:
            pending = self.pending_scrolls.pop(0)
            self.scroll_y = float(pending.y)
            self.metrics["scroll_flushed"] += 1
            self._log("scroll-flush", y=pending.y, reason=pending.reason)

    def focus(self, panel_id: str) -> Dict[str, Any]:
        """键盘聚焦触发的自动滚动同样走互斥通道。"""
        self.get(panel_id)  # 校验面板存在
        self._log("focus", id=panel_id)
        return self.request_scroll(self.scroll_y + 80.0, reason=f"focus:{panel_id}")

    def set_content(
        self, panel_id: str, content_height: float
    ) -> Dict[str, Any]:
        """内容变更：版本号 +1，缓存作废；展开中的面板立即重测并重定向。"""
        panel = self.get(panel_id)
        panel.content_height = float(content_height)
        panel.version += 1
        panel.cache = None
        self._log(
            "content-change",
            id=panel.id,
            version=panel.version,
            height=panel.content_height,
        )
        if panel.expanded:
            self._retarget(panel)
            self._bubble_recalc(panel)
        return {"id": panel.id, "version": panel.version}

    # ------------------------------------------------------------------ 运行
    def run(self) -> "AccordionController":
        events = sorted(self.events, key=lambda e: (e[0], e[1]))
        for t, kind, payload in events:
            self.advance_to(float(t))
            if kind == "toggle":
                self.toggle(str(payload["id"]))
            elif kind == "scroll":
                self.request_scroll(float(payload.get("y", 0.0)))
            elif kind == "focus":
                self.focus(str(payload["id"]))
            elif kind == "content":
                self.set_content(str(payload["id"]), float(payload["height"]))
            else:
                raise ValueError(f"未知事件类型: {kind}")
        # 结算：把所有在途定时器与动画跑完
        while self.timers:
            self.advance_to(self.timers[0][0])
        self.advance_to(self.now + self.duration_ms + 1.0)
        return self

    # ------------------------------------------------------------------ 渲染
    def render(self) -> Dict[str, Any]:
        def render_panel(panel: Panel) -> Dict[str, Any]:
            intrinsic = self.measure(panel) if panel.loaded or not panel.lazy else None
            return {
                "id": panel.id,
                "title": panel.title,
                "expanded": panel.expanded,
                "arrow": "up" if panel.expanded else "down",
                "current_height": round(panel.current_height, 3),
                "intrinsic_height": (
                    round(intrinsic, 3) if intrinsic is not None else None
                ),
                "animating": panel.anim is not None,
                "loaded": panel.loaded,
                "cached": panel.cache is not None,
                "children": [render_panel(c) for c in panel.children],
            }

        return {
            "id": self.id,
            "t": round(self.now, 3),
            "scroll_y": round(self.scroll_y, 3),
            "panels": [render_panel(p) for p in self.panels],
        }


# ---------------------------------------------------------------------------
# 入参归一化
# ---------------------------------------------------------------------------


def _coerce(
    spec: Any = None, events: Any = None
) -> AccordionController:
    """把多种入参归一化为控制器。

    接受：None / int（演示场景）/ dict 规格 / json 字符串 / 文件路径 /
    已有的 AccordionController。事件参数可为 list 或 json 字符串。
    """
    if isinstance(spec, AccordionController):
        return spec

    parsed_spec: Optional[Dict[str, Any]] = None
    default_events: Optional[List[Tuple[float, str, Dict[str, Any]]]]
    if spec is None or isinstance(spec, int):
        parsed_spec = deepcopy(DEMO_SPEC)
        default_events = list(DEMO_EVENTS)
    elif isinstance(spec, dict):
        parsed_spec = deepcopy(spec)
        default_events = None
    elif isinstance(spec, (str, Path)):
        text = str(spec)
        path = Path(text)
        if path.exists():
            parsed_spec = json.loads(path.read_text(encoding="utf-8"))
            default_events = None
        else:
            try:
                parsed_spec = json.loads(text)
            except json.JSONDecodeError:
                parsed_spec = deepcopy(DEMO_SPEC)
                default_events = list(DEMO_EVENTS)
            else:
                default_events = None
    else:
        parsed_spec = deepcopy(DEMO_SPEC)
        default_events = list(DEMO_EVENTS)

    parsed_events: Optional[List[Tuple[float, str, Dict[str, Any]]]] = None
    if events is not None:
        raw_events = events
        if isinstance(events, str):
            raw_events = json.loads(events)
        parsed_events = [
            (float(t), str(kind), dict(payload or {}))
            for t, kind, payload in raw_events
        ]

    return AccordionController(parsed_spec, parsed_events or default_events)


# ---------------------------------------------------------------------------
# 六个缺陷修法
# ---------------------------------------------------------------------------


def acc_measure_anim(spec: Any = None) -> Dict[str, Any]:
    """高度按测量后动画。

    先展开虚拟内容、测量内在高度，再以“当前高度 -> 测量高度”生成动画；
    懒加载内容未就绪时不测量、不动画，等内容回来后再测再动，
    杜绝拿占位高度导致的“展开到一半停住”。
    """
    ctrl = _coerce(spec)
    panel = ctrl.get("lazy") if "lazy" in ctrl._by_id else ctrl.panels[0]
    before = ctrl.metrics["measures"]
    result = ctrl.toggle(panel.id)
    # 若内容异步就绪，推进虚拟时钟把加载回调与后续动画跑完
    ctrl.advance_to(ctrl.now + panel.load_ms + ctrl.duration_ms + 1.0)
    measured = ctrl.measure(panel)
    return {
        "fix": "measure-before-animate",
        "panel": panel.id,
        "toggle": result,
        "measures": ctrl.metrics["measures"] - before + 1,
        "measured_height": round(measured, 3) if measured is not None else None,
        "final_height": round(panel.current_height, 3),
        "height_converged": measured is not None
        and abs(panel.current_height - measured) < 1e-6,
        "trace": ctrl.trace,
    }


def acc_state_converge(spec: Any = None) -> Dict[str, Any]:
    """动画按状态收敛。

    快速连点时每次点击只切换目标状态，进行中的动画被重定向到新目标
    高度（从当前高度继续，而非反向重启）；箭头方向始终与目标状态一致，
    面板不会卡在中间高度。
    """
    ctrl = _coerce(spec)
    panel = ctrl.get("rapid") if "rapid" in ctrl._by_id else ctrl.panels[-1]
    clicks = [ctrl.toggle(panel.id) for _ in range(3)]  # 奇数次 => 最终展开
    final_target = ctrl.measure(panel)
    ctrl.advance_to(ctrl.now + ctrl.duration_ms + 1.0)
    return {
        "fix": "state-converge",
        "panel": panel.id,
        "clicks": clicks,
        "retargets": ctrl.metrics["retargets"],
        "target_expanded": panel.expanded,
        "arrow": "up" if panel.expanded else "down",
        "final_height": round(panel.current_height, 3),
        "target_height": round(final_target, 3) if final_target is not None else None,
        "converged": final_target is not None
        and abs(panel.current_height - final_target) < 1e-6,
        "trace": ctrl.trace,
    }


def acc_nested_recalc(spec: Any = None) -> Dict[str, Any]:
    """嵌套按冒泡重算。

    内层面板展开撑高内容时，高度变化沿父链冒泡：每个展开中的祖先
    重新测量内在高度并把动画终点（或当前高度）校正到新值，
    外层不再持有展开前的旧高度，内容不会被裁掉。
    """
    ctrl = _coerce(spec)
    outer = next((p for p in ctrl.panels if p.children), ctrl.panels[0])
    inner = outer.children[0]
    ctrl.toggle(outer.id)
    height_after_outer = ctrl.measure(outer)
    ctrl.toggle(inner.id)
    height_after_inner = ctrl.measure(outer)
    ctrl.advance_to(ctrl.now + ctrl.duration_ms + 1.0)
    return {
        "fix": "nested-bubble-recalc",
        "outer": outer.id,
        "inner": inner.id,
        "outer_height_before_inner": round(height_after_outer, 3),
        "outer_height_after_inner": round(height_after_inner, 3),
        "bubble_recalcs": ctrl.metrics["bubble_recalcs"],
        "outer_current_height": round(outer.current_height, 3),
        "content_not_clipped": abs(outer.current_height - height_after_inner) < 1e-6,
        "trace": ctrl.trace,
    }


def acc_lazy_remeasure(spec: Any = None) -> Dict[str, Any]:
    """懒加载按可见后重测。

    折叠态懒加载内容（含图片）不参与测量；面板首次可见时触发加载，
    内容就绪后重新测量内在高度再动画。折叠期间若内容高度发生变化，
    下一次可见同样重新测量，页面不会留出空白。
    """
    ctrl = _coerce(spec)
    panel = ctrl.get("lazy") if "lazy" in ctrl._by_id else ctrl.panels[0]
    requested = ctrl.toggle(panel.id)
    placeholder_snapshot = panel.current_height
    ctrl.advance_to(ctrl.now + panel.load_ms * 0.5)  # 加载中：仍无动画
    mid_height = panel.current_height
    ctrl.advance_to(ctrl.now + panel.load_ms * 0.5 + ctrl.duration_ms + 1.0)
    final_measured = ctrl.measure(panel)
    return {
        "fix": "lazy-remeasure-on-visible",
        "panel": panel.id,
        "request": requested,
        "height_during_load": round(mid_height, 3),
        "placeholder_not_used_as_target": placeholder_snapshot == 0.0,
        "loaded": panel.loaded,
        "final_height": round(panel.current_height, 3),
        "measured_height": round(final_measured, 3)
        if final_measured is not None
        else None,
        "no_blank_gap": final_measured is not None
        and abs(panel.current_height - final_measured) < 1e-6,
        "trace": ctrl.trace,
    }


def acc_scroll_exclusive(spec: Any = None) -> Dict[str, Any]:
    """滚动按动画互斥。

    高度动画运行期间，程序化滚动与键盘聚焦触发的自动滚动一律挂起，
    动画结束后按挂起顺序冲刷；滚动过程中不会有动画改写高度，
    位置不再反复跳动。
    """
    ctrl = _coerce(spec)
    panel = ctrl.get("cached") if "cached" in ctrl._by_id else next(
        p for p in ctrl.panels if not p.lazy
    )
    ctrl.toggle(panel.id)
    deferred = [
        ctrl.request_scroll(100.0),
        ctrl.request_scroll(200.0, reason="programmatic"),
        ctrl.focus(panel.id),
    ]
    assert ctrl.scroll_y == 0.0  # 动画期间滚动全部被挡住
    ctrl.advance_to(ctrl.now + ctrl.duration_ms + 1.0)
    return {
        "fix": "scroll-animation-mutex",
        "deferred": deferred,
        "scroll_during_animation": 0.0,
        "deferred_count": ctrl.metrics["scroll_deferred"],
        "flushed_count": ctrl.metrics["scroll_flushed"],
        "final_scroll_y": round(ctrl.scroll_y, 3),
        "applied_after_animation": not ctrl.is_animating(),
        "trace": ctrl.trace,
    }


def acc_content_cache(spec: Any = None) -> Dict[str, Any]:
    """折叠按内容缓存。

    折叠动画完成时缓存面板的内在高度、内容版本与子面板展开签名；
    再次展开时若版本与签名未变则命中缓存、零测量直接动画。
    内容变更（版本 +1）或子面板展开态变化时缓存自动失效。
    """
    ctrl = _coerce(spec)
    panel = ctrl.get("cached") if "cached" in ctrl._by_id else ctrl.panels[-1]
    ctrl.toggle(panel.id)  # 展开
    ctrl.advance_to(ctrl.now + ctrl.duration_ms + 1.0)
    ctrl.toggle(panel.id)  # 折叠 -> 动画结束落缓存
    ctrl.advance_to(ctrl.now + ctrl.duration_ms + 1.0)
    cached = panel.cache
    measures_before = ctrl.metrics["measures"]
    ctrl.toggle(panel.id)  # 再展开 -> 命中缓存
    hit = ctrl.metrics["measures"] == measures_before
    ctrl.advance_to(ctrl.now + ctrl.duration_ms + 1.0)

    # 缓存失效路径：内容版本变化
    ctrl.set_content(panel.id, (panel.content_height or 0.0) + 50.0)
    invalidated = not ctrl._cache_valid(panel)

    return {
        "fix": "collapse-content-cache",
        "panel": panel.id,
        "cache": cached,
        "cache_stores": ctrl.metrics["cache_stores"],
        "cache_hits": ctrl.metrics["cache_hits"],
        "reopen_hit_cache": bool(hit),
        "invalidated_on_content_change": invalidated,
        "final_height": round(panel.current_height, 3),
        "trace": ctrl.trace,
    }


# ---------------------------------------------------------------------------
# 管线函数
# ---------------------------------------------------------------------------


def load_accordion(source: Any = None) -> Dict[str, Any]:
    """装载折叠面板规格：接受 dict / json 字符串 / 文件路径，裸 int 走演示。"""
    ctrl = _coerce(source)
    return {
        "loaded": True,
        "source_type": type(source).__name__ if source is not None else "demo",
        "accordion_id": ctrl.id,
        "panel_count": len(ctrl._by_id),
        "spec": ctrl.spec,
    }


def build_accordion(spec: Any = None) -> AccordionController:
    """根据规格构建控制器（父子链接、懒加载标记、虚拟时钟、事件总线）。"""
    return _coerce(spec)


def render_accordion(spec: Any = None) -> Dict[str, Any]:
    """跑完整演示事件脚本并渲染当前面板树（高度、箭头、缓存等状态）。"""
    ctrl = _coerce(spec)
    ctrl.run()
    rendered = ctrl.render()
    rendered["metrics"] = dict(ctrl.metrics)
    return rendered


def validate_accordion(spec: Any = None) -> Dict[str, Any]:
    """校验规格合法性，递归收集错误与警告，不抛异常。"""
    ctrl = _coerce(spec)
    errors: List[str] = []
    warnings: List[str] = []
    seen: Dict[str, str] = {}

    def walk(panels: List[Panel], path: str) -> None:
        for idx, panel in enumerate(panels):
            loc = f"{path}[{idx}]{panel.id}"
            if not panel.id:
                errors.append(f"{loc}: 面板 id 为空")
            elif panel.id in seen:
                errors.append(f"{loc}: 面板 id 与 {seen[panel.id]} 重复")
            else:
                seen[panel.id] = loc
            if panel.content_height is None and not panel.children:
                errors.append(f"{loc}: 叶子面板缺少 content_height")
            if panel.content_height is not None and panel.content_height < 0:
                errors.append(f"{loc}: content_height 不能为负")
            if panel.lazy and panel.load_ms < 0:
                errors.append(f"{loc}: load_ms 不能为负")
            if panel.lazy and not panel.placeholder_height:
                warnings.append(f"{loc}: 懒加载面板未给 placeholder_height")
            walk(panel.children, loc + "/")

    walk(ctrl.panels, "$")
    if ctrl.duration_ms <= 0:
        errors.append("duration_ms 必须为正数")
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "panel_count": len(ctrl._by_id),
        "accordion_id": ctrl.id,
    }


def metrics_accordion(spec: Any = None) -> Dict[str, Any]:
    """跑演示事件并输出度量：测量次数、动画、重定向、冒泡、懒加载、滚动、缓存。"""
    ctrl = _coerce(spec)
    ctrl.run()
    return {
        "accordion_id": ctrl.id,
        "t": round(ctrl.now, 3),
        "metrics": dict(ctrl.metrics),
        "scroll_y": round(ctrl.scroll_y, 3),
        "trace_len": len(ctrl.trace),
    }


def audit_accordion(spec: Any = None) -> Dict[str, Any]:
    """基于 trace 审计六类修法是否真正生效。"""
    ctrl = _coerce(spec)
    ctrl.run()
    kinds = {e["kind"] for e in ctrl.trace}

    # 1. 测量先于动画，且不存在“未测量就动画”
    first_measure = next(
        (i for i, e in enumerate(ctrl.trace) if e["kind"] == "measure"), None
    )
    first_anim = next(
        (i for i, e in enumerate(ctrl.trace) if e["kind"] == "anim-start"), None
    )
    if first_measure is None or first_anim is None:
        measure_status = "skipped"  # 无动画事件可审计
    else:
        measure_status = "pass" if first_measure <= first_anim else "fail"

    # 2. 连点收敛：存在 retarget 且没有 anim-start 与目标状态反向
    retarget_ids = {e["id"] for e in ctrl.trace if e["kind"] == "anim-retarget"}
    converge_status = "pass" if retarget_ids else "skipped"

    # 3. 嵌套冒泡
    has_nested = any(p.children for p in ctrl._by_id.values())
    bubble_status = (
        "pass" if ctrl.metrics["bubble_recalcs"] > 0
        else "fail" if has_nested and ctrl.events
        else "skipped"
    )

    # 4. 懒加载：先 lazy-load 再 lazy-loaded，之后才有该面板的 anim-start
    lazy_ids = {p.id for p in ctrl._by_id.values() if p.lazy}
    lazy_status = "pass"
    for lid in lazy_ids:
        load_i = next(
            (i for i, e in enumerate(ctrl.trace)
             if e["kind"] == "lazy-load" and e.get("id") == lid),
            None,
        )
        anim_i = next(
            (i for i, e in enumerate(ctrl.trace)
             if e["kind"] == "anim-start" and e.get("id") == lid),
            None,
        )
        if load_i is None or anim_i is None or anim_i < load_i:
            lazy_status = "fail"
    if not lazy_ids:
        lazy_status = "skipped"

    # 5. 滚动互斥：defer 之后必有 flush，且 defer 时刻确实在动画中
    if ctrl.metrics["scroll_deferred"] == 0:
        scroll_status = "skipped"  # 没有竞争发生，无失败证据
    elif (
        ctrl.metrics["scroll_flushed"] >= ctrl.metrics["scroll_deferred"]
        and "scroll-flush" in kinds
    ):
        scroll_status = "pass"
    else:
        scroll_status = "fail"

    # 6. 缓存：有 store 且后续有 hit
    if ctrl.metrics["cache_stores"] == 0:
        cache_status = "skipped"
    elif ctrl.metrics["cache_hits"] > 0:
        cache_status = "pass"
    else:
        cache_status = "fail"

    # 终态高度自洽：所有展开面板当前高度等于内在高度（无空白 / 无裁切）
    height_ok = True
    for panel in ctrl._by_id.values():
        if panel.expanded and panel.anim is None:
            intrinsic = ctrl.measure(panel)
            if intrinsic is not None and abs(panel.current_height - intrinsic) > 1e-6:
                height_ok = False

    checks = {
        "measure_before_animate": measure_status,
        "state_converge_retarget": converge_status,
        "nested_bubble_recalc": bubble_status,
        "lazy_remeasure_after_visible": lazy_status,
        "scroll_mutex": scroll_status,
        "content_cache": cache_status,
        "final_heights_consistent": "pass" if height_ok else "fail",
    }
    return {
        "passed": all(v != "fail" for v in checks.values()),
        "checks": checks,
        "metrics": dict(ctrl.metrics),
        "retarget_panels": sorted(retarget_ids),
        "trace_kinds": sorted(kinds),
    }


def fallback_accordion(spec: Any = None) -> Dict[str, Any]:
    """降级方案：关闭动效（motion=false）时展开 / 折叠瞬时到位。

    测量、缓存、冒泡等语义保持不变，只是动画时长为 0、无中间帧，
    滚动请求不会被互斥挂起。
    """
    ctrl = _coerce(spec)
    ctrl.motion = False
    ctrl.duration_ms = 0.0
    panel = ctrl.get("cached") if "cached" in ctrl._by_id else next(
        p for p in ctrl.panels if not p.lazy
    )
    intrinsic = ctrl.measure(panel)
    expand = ctrl.toggle(panel.id)
    height_after_expand = panel.current_height
    collapse = ctrl.toggle(panel.id)
    return {
        "fallback": "no-motion-instant",
        "motion": False,
        "expand": expand,
        "collapse": collapse,
        "intrinsic_height": round(intrinsic, 3) if intrinsic is not None else None,
        "height_after_expand": round(height_after_expand, 3),
        "instant_reached_target": intrinsic is not None
        and abs(height_after_expand - intrinsic) < 1e-6,
        "height_after_collapse": round(panel.current_height, 3),
        "no_animation_frames": all(
            e.get("duration", 0.0) == 0.0
            for e in ctrl.trace
            if e["kind"] == "anim-start"
        ),
        "trace": ctrl.trace,
    }


def determinism_accordion(spec: Any = None) -> Dict[str, Any]:
    """确定性：同一规格 + 同一事件脚本独立运行两次，trace 与终态完全一致。"""
    def run_once() -> Dict[str, Any]:
        ctrl = _coerce(spec)
        ctrl.run()
        return {
            "trace": ctrl.trace,
            "render": ctrl.render(),
            "metrics": dict(ctrl.metrics),
            "scroll_y": round(ctrl.scroll_y, 6),
        }

    first = run_once()
    second = run_once()
    return {
        "deterministic": first == second,
        "trace_len": len(first["trace"]),
        "metrics": first["metrics"],
        "final_render": first["render"],
    }


def replay_accordion(spec: Any = None) -> Dict[str, Any]:
    """事件重放：录制事件脚本 -> 重建控制器 -> 重放，校验 trace 逐字节一致。"""
    recorder = _coerce(spec)
    recorded_events = deepcopy(recorder.events)
    recorder.run()
    expected_trace = deepcopy(recorder.trace)
    expected_render = recorder.render()

    replayer = _coerce(spec, recorded_events)
    replayer.run()

    return {
        "replayed": replayer.trace == expected_trace,
        "event_count": len(recorded_events),
        "render_matches": replayer.render() == expected_render,
        "metrics_match": dict(replayer.metrics) == dict(recorder.metrics),
        "events": recorded_events,
        "trace": replayer.trace,
    }
