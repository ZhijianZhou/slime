#!/usr/bin/env python3
"""Render SWE rollout timeline JSONL files as a standalone HTML report."""

import argparse
import html
import json
import statistics
from datetime import datetime
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union


START_TO_KIND = {
    "rollout_start": "rollout",
    "sandbox_boot_start": "sandbox_boot",
    "sandbox_enter_start": "sandbox_enter",
    "sandbox_toolchain_install_start": "sandbox_toolchain_install",
    "workspace_init_start": "workspace_init",
    "workspace_swepro_assets_start": "workspace_swepro_assets",
    "workspace_before_repo_set_start": "workspace_before_repo_set",
    "workspace_pre_commands_start": "workspace_pre_commands",
    "claude_run_start": "claude_run",
    "sglang_generate_start": "sglang_generate",
    "ags_exec_start": "ags_exec",
    "git_diff_start": "git_diff",
    "eval_start": "eval",
    "eval_workspace_init_start": "eval_workspace_init",
    "eval_workspace_swepro_assets_start": "eval_workspace_swepro_assets",
    "eval_workspace_before_repo_set_start": "eval_workspace_before_repo_set",
    "eval_workspace_pre_commands_start": "eval_workspace_pre_commands",
    "finish_session_start": "finish_session",
    "finish_session_cleanup_start": "finish_session_cleanup",
}

END_TO_KIND = {
    "rollout_end": "rollout",
    "rollout_abort": "rollout",
    "sandbox_boot_end": "sandbox_boot",
    "sandbox_enter_end": "sandbox_enter",
    "sandbox_toolchain_install_end": "sandbox_toolchain_install",
    "sandbox_toolchain_install_error": "sandbox_toolchain_install",
    "workspace_init_end": "workspace_init",
    "workspace_init_error": "workspace_init",
    "workspace_swepro_assets_end": "workspace_swepro_assets",
    "workspace_before_repo_set_end": "workspace_before_repo_set",
    "workspace_pre_commands_end": "workspace_pre_commands",
    "claude_run_end": "claude_run",
    "sglang_generate_end": "sglang_generate",
    "sglang_generate_error": "sglang_generate",
    "ags_exec_end": "ags_exec",
    "ags_exec_error": "ags_exec",
    "git_diff_end": "git_diff",
    "eval_end": "eval",
    "eval_workspace_init_end": "eval_workspace_init",
    "eval_workspace_init_error": "eval_workspace_init",
    "eval_workspace_swepro_assets_end": "eval_workspace_swepro_assets",
    "eval_workspace_before_repo_set_end": "eval_workspace_before_repo_set",
    "eval_workspace_pre_commands_end": "eval_workspace_pre_commands",
    "finish_session_end": "finish_session",
    "finish_session_cleanup_end": "finish_session_cleanup",
}

ERROR_EVENTS = {
    "rollout_abort",
    "sandbox_toolchain_install_error",
    "workspace_init_error",
    "eval_workspace_init_error",
    "sglang_generate_error",
    "sglang_generate_skipped",
    "ags_exec_error",
}

AGS_EXEC_POLL_PREFIXES = (
    "test -f /testbed/.cagent_done && cat /testbed/.cagent_done",
)


@dataclass
class TimelineReport:
    timeline_dir: str
    sessions: list[dict[str, Any]]
    spans: list[dict[str, Any]]
    markers: list[dict[str, Any]]
    summary: dict[str, Any]
    concurrency: list[dict[str, Any]]


def load_timelines(timeline_dir: Union[str, Path]) -> TimelineReport:
    root = Path(timeline_dir)
    sessions: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []

    for path in sorted(root.glob("*.jsonl")):
        events = _read_jsonl(path)
        if not events:
            continue
        session = _summarize_session(path, events)
        sessions.append(session)
        session_spans, session_markers = _extract_session_timeline(session, events)
        spans.extend(session_spans)
        markers.extend(session_markers)

    spans.sort(key=lambda item: (item["start"], item["session_id"], item["kind"]))
    markers.sort(key=lambda item: (item["monotonic"], item["session_id"], item["event"]))
    sessions.sort(key=lambda item: (item["start"], item["session_id"]))
    summary = _build_summary(sessions, spans, markers)
    concurrency = _build_concurrency(spans)
    return TimelineReport(
        timeline_dir=str(root),
        sessions=sessions,
        spans=spans,
        markers=markers,
        summary=summary,
        concurrency=concurrency,
    )


def render_html(report: TimelineReport, title: str = "Rollout Timeline Report") -> str:
    data = {
        "timeline_dir": report.timeline_dir,
        "sessions": report.sessions,
        "spans": report.spans,
        "markers": report.markers,
        "summary": report.summary,
        "concurrency": report.concurrency,
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str).replace("</", "<\\/")
    safe_title = html.escape(title)
    template = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__SAFE_TITLE__</title>
  <style>
    :root {{
      color-scheme: light;
      --text: #20242a;
      --muted: #5b6573;
      --line: #d8dee8;
      --panel: #f7f9fb;
      --rollout: #5468ff;
      --sandbox: #0f9d8a;
      --claude: #c05621;
      --sglang: #7c3aed;
      --ags: #d12f5b;
      --eval: #2f7d32;
      --cleanup: #667085;
      --error: #b42318;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background: #ffffff;
      line-height: 1.45;
    }}
    header {{
      padding: 24px 32px 16px;
      border-bottom: 1px solid var(--line);
    }}
    h1 {{ margin: 0 0 6px; font-size: 24px; font-weight: 700; }}
    h2 {{ margin: 28px 0 12px; font-size: 18px; }}
    main {{ padding: 0 32px 32px; }}
    .muted {{ color: var(--muted); }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 10px;
    }}
    .metric {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: var(--panel);
      min-height: 82px;
    }}
    .metric .value {{ font-size: 24px; font-weight: 700; }}
    .metric .label {{ color: var(--muted); font-size: 12px; }}
    .toolbar {{
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }}
    input, select {{
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 7px 9px;
      min-height: 34px;
      background: #ffffff;
    }}
    .chart {{
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #ffffff;
    }}
    .gantt-row {{
      display: grid;
      grid-template-columns: 260px minmax(720px, 1fr);
      min-height: 32px;
      border-bottom: 1px solid #eef1f5;
    }}
    .gantt-axis {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: #ffffff;
      min-height: 40px;
      border-bottom: 1px solid var(--line);
    }}
    .gantt-label {{
      padding: 7px 10px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      border-right: 1px solid #eef1f5;
      font-size: 12px;
    }}
    .gantt-track {{
      position: relative;
      min-height: 32px;
      background-image: linear-gradient(to right, rgba(0,0,0,.06) 1px, transparent 1px);
      background-size: 10% 100%;
    }}
    .tick {{
      position: absolute;
      top: 0;
      bottom: 0;
      border-left: 1px solid #cfd6e1;
      color: var(--muted);
      font-size: 11px;
      padding-left: 4px;
      white-space: nowrap;
    }}
    .tick span {{
      position: absolute;
      top: 5px;
      transform: translateX(-1px);
    }}
    .bar {{
      position: absolute;
      top: 8px;
      height: 16px;
      border-radius: 4px;
      min-width: 2px;
    }}
    .marker {{
      position: absolute;
      top: 5px;
      width: 8px;
      height: 22px;
      border-radius: 3px;
      background: var(--error);
      opacity: .85;
    }}
    .legend {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 8px 0 12px; font-size: 12px; }}
    .legend span::before {{
      content: "";
      display: inline-block;
      width: 10px;
      height: 10px;
      margin-right: 5px;
      border-radius: 2px;
      vertical-align: -1px;
      background: var(--color);
    }}
    table {{ width: 100%; border-collapse: collapse; border: 1px solid var(--line); }}
    th, td {{ padding: 7px 9px; border-bottom: 1px solid #eef1f5; text-align: left; font-size: 12px; }}
    th {{ background: var(--panel); font-weight: 650; }}
    td {{ vertical-align: top; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
    .scroll {{ max-height: 520px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; }}
  </style>
</head>
<body>
  <header>
    <h1>__SAFE_TITLE__</h1>
    <div class="muted" id="subtitle"></div>
  </header>
  <main>
    <h2>Overview</h2>
    <section class="grid" id="overview"></section>

    <h2>Duration Distribution</h2>
    <div class="scroll"><table id="duration-table"></table></div>

    <h2>Concurrency</h2>
    <div class="chart"><canvas id="concurrency" width="1400" height="320"></canvas></div>

    <h2>Per-Rollout Gantt</h2>
    <div class="toolbar">
      <input id="filter" placeholder="Filter session or instance">
      <select id="time-mode">
        <option value="wall">Wall clock absolute time</option>
        <option value="elapsed">Elapsed since first event</option>
      </select>
      <select id="sort">
        <option value="start">Sort by start time</option>
        <option value="total">Sort by total duration</option>
        <option value="sglang_generate">Sort by sglang time</option>
        <option value="ags_exec">Sort by AGS exec time</option>
        <option value="sandbox_boot">Sort by sandbox boot time</option>
      </select>
    </div>
    <div class="legend" id="legend"></div>
    <div class="chart" id="gantt"></div>

    <h2>Failure / Slow Cases</h2>
    <div class="scroll"><table id="markers"></table></div>
  </main>
  <script>
    window.TIMELINE_REPORT = __PAYLOAD__;
    const COLORS = {{
      rollout: '#5468ff',
      sandbox_boot: '#0f9d8a',
      claude_run: '#c05621',
      sglang_generate: '#7c3aed',
      ags_exec: '#d12f5b',
      git_diff: '#475467',
      eval: '#2f7d32',
      finish_session: '#667085',
      finish_session_cleanup: '#98a2b3'
    }};
    const data = window.TIMELINE_REPORT;
    const fmt = (n) => Number.isFinite(n) ? n.toFixed(n >= 10 ? 1 : 2) + 's' : '-';
    const fmtClock = (t) => Number.isFinite(t) ? new Date(t * 1000).toISOString().slice(11, 19) : '-';
    const esc = (v) => String(v ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
    document.getElementById('subtitle').textContent = data.timeline_dir;

    function metric(label, value) {{
      return `<div class="metric"><div class="value">${{esc(value)}}</div><div class="label">${{esc(label)}}</div></div>`;
    }}

    function renderOverview() {{
      const s = data.summary;
      document.getElementById('overview').innerHTML = [
        metric('sessions', s.sessions),
        metric('aborted sessions', s.aborted_sessions),
        metric('error events', s.error_events),
        metric('AGS /execute 404', s.ags_execute_404),
        metric('skipped sglang', s.skipped_sglang),
        metric('total p50', fmt(s.duration_by_kind.rollout?.p50)),
        metric('total p90', fmt(s.duration_by_kind.rollout?.p90)),
        metric('total max', fmt(s.duration_by_kind.rollout?.max))
      ].join('');
    }}

    function renderDurationTable() {{
      const rows = Object.entries(data.summary.duration_by_kind || {{}}).sort((a, b) => a[0].localeCompare(b[0]));
      document.getElementById('duration-table').innerHTML = `
        <thead><tr><th>kind</th><th>count</th><th>p50</th><th>p90</th><th>p99</th><th>max</th><th>sum</th></tr></thead>
        <tbody>${{rows.map(([kind, v]) => `<tr><td><code>${{esc(kind)}}</code></td><td>${{v.count}}</td><td>${{fmt(v.p50)}}</td><td>${{fmt(v.p90)}}</td><td>${{fmt(v.p99)}}</td><td>${{fmt(v.max)}}</td><td>${{fmt(v.sum)}}</td></tr>`).join('')}}</tbody>`;
    }}

    function renderLegend() {{
      document.getElementById('legend').innerHTML = Object.entries(COLORS)
        .map(([kind, color]) => `<span style="--color:${{color}}"><code>${{esc(kind)}}</code></span>`)
        .join('');
    }}

    function sessionDurationByKind(sessionId, kind) {{
      return data.spans.filter(s => s.session_id === sessionId && s.kind === kind)
        .reduce((sum, span) => sum + (span.duration || 0), 0);
    }}

    function timeBounds(mode) {{
      if (mode === 'wall' && Number.isFinite(data.summary.ts_min) && Number.isFinite(data.summary.ts_max)) {{
        return {{ min: data.summary.ts_min, max: data.summary.ts_max, keyStart: 'start_ts', keyEnd: 'end_ts', markerKey: 'ts' }};
      }}
      return {{ min: data.summary.time_min ?? 0, max: data.summary.time_max ?? 1, keyStart: 'start', keyEnd: 'end', markerKey: 'monotonic' }};
    }}

    function timeLabel(t, mode, min) {{
      return mode === 'wall' ? fmtClock(t) : fmt(t - min);
    }}

    function renderAxis(min, max, mode) {{
      const width = Math.max(max - min, 1);
      const ticks = [];
      for (let i = 0; i <= 10; i++) {{
        const t = min + width * (i / 10);
        ticks.push(`<div class="tick" style="left:${{i * 10}}%"><span>${{esc(timeLabel(t, mode, min))}}</span></div>`);
      }}
      return `<div class="gantt-row gantt-axis"><div class="gantt-label">${{mode === 'wall' ? 'absolute time (UTC)' : 'elapsed time'}}</div><div class="gantt-track">${{ticks.join('')}}</div></div>`;
    }}

    function renderGantt() {{
      const filter = document.getElementById('filter').value.toLowerCase();
      const sort = document.getElementById('sort').value;
      const mode = document.getElementById('time-mode').value;
      const bounds = timeBounds(mode);
      const min = bounds.min;
      const max = bounds.max;
      const width = Math.max(max - min, 1);
      let sessions = data.sessions.filter(s => `${{s.session_id}} ${{s.instance_id || ''}}`.toLowerCase().includes(filter));
      sessions = sessions.slice().sort((a, b) => {{
        if (sort === 'start') return (a[bounds.keyStart] ?? a.start) - (b[bounds.keyStart] ?? b.start);
        if (sort === 'total') return (b.duration || 0) - (a.duration || 0);
        return sessionDurationByKind(b.session_id, sort) - sessionDurationByKind(a.session_id, sort);
      }});
      const spansBySession = new Map();
      for (const span of data.spans) {{
        if (!spansBySession.has(span.session_id)) spansBySession.set(span.session_id, []);
        spansBySession.get(span.session_id).push(span);
      }}
      const markersBySession = new Map();
      for (const marker of data.markers) {{
        if (!markersBySession.has(marker.session_id)) markersBySession.set(marker.session_id, []);
        markersBySession.get(marker.session_id).push(marker);
      }}
      const rows = sessions.map(session => {{
        const bars = (spansBySession.get(session.session_id) || []).map(span => {{
          const spanStart = span[bounds.keyStart] ?? span.start;
          const spanEnd = span[bounds.keyEnd] ?? span.end;
          const left = ((spanStart - min) / width) * 100;
          const barWidth = Math.max(((spanEnd - spanStart) / width) * 100, 0.15);
          const title = `${{span.kind}} ${{fmt(span.duration)}}\\n${{timeLabel(spanStart, mode, min)}} -> ${{timeLabel(spanEnd, mode, min)}}\\n${{span.session_id}}\\n${{span.instance_id || ''}}\\n${{span.error_event || ''}}`;
          return `<div class="bar" title="${{esc(title)}}" style="left:${{left}}%;width:${{barWidth}}%;background:${{COLORS[span.kind] || '#667085'}}"></div>`;
        }).join('');
        const marks = (markersBySession.get(session.session_id) || []).map(marker => {{
          const markerTime = marker[bounds.markerKey] ?? marker.monotonic;
          const left = ((markerTime - min) / width) * 100;
          return `<div class="marker" title="${{esc(marker.event + '\\n' + (marker.reason || marker.error_type || marker.url || ''))}}" style="left:${{left}}%"></div>`;
        }).join('');
        const sessionStart = session[bounds.keyStart] ?? session.start;
        const label = `${{session.instance_id || session.session_id}} · ${{timeLabel(sessionStart, mode, min)}} · ${{fmt(session.duration)}}`;
        return `<div class="gantt-row"><div class="gantt-label" title="${{esc(session.session_id)}}">${{esc(label)}}</div><div class="gantt-track">${{bars}}${{marks}}</div></div>`;
      }});
      document.getElementById('gantt').innerHTML = renderAxis(min, max, mode) + rows.join('');
    }}

    function renderMarkers() {{
      const rows = data.markers.map(m => `<tr>
        <td><code>${{esc(m.event)}}</code></td>
        <td>${{esc(m.instance_id || '')}}</td>
        <td><code>${{esc(m.session_id)}}</code></td>
        <td>${{esc(m.reason || m.error_type || '')}}</td>
        <td>${{esc(m.status || '')}}</td>
        <td>${{esc(m.url || '')}}</td>
        <td>${{esc(m.cmd_preview || '')}}</td>
      </tr>`).join('');
      document.getElementById('markers').innerHTML = `
        <thead><tr><th>event</th><th>instance</th><th>session</th><th>reason/type</th><th>status</th><th>url</th><th>cmd</th></tr></thead>
        <tbody>${{rows || '<tr><td colspan="7" class="muted">No failure markers.</td></tr>'}}</tbody>`;
    }}

    function drawConcurrency() {{
      const canvas = document.getElementById('concurrency');
      const ctx = canvas.getContext('2d');
      const points = data.concurrency || [];
      const kinds = Object.keys(COLORS).filter(k => points.some(p => p[k]));
      const min = data.summary.time_min ?? 0;
      const max = data.summary.time_max ?? min + 1;
      const yMax = Math.max(1, ...points.flatMap(p => kinds.map(k => p[k] || 0)));
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = '#d0d5dd';
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {{
        const y = 20 + i * 65;
        ctx.beginPath(); ctx.moveTo(48, y); ctx.lineTo(canvas.width - 20, y); ctx.stroke();
        ctx.fillStyle = '#667085';
        ctx.fillText(String(Math.round(yMax * (1 - i / 4))), 8, y + 4);
      }}
      for (const kind of kinds) {{
        ctx.strokeStyle = COLORS[kind];
        ctx.lineWidth = 2;
        ctx.beginPath();
        points.forEach((p, i) => {{
          const x = 48 + ((p.t - min) / Math.max(max - min, 1)) * (canvas.width - 68);
          const y = 280 - ((p[kind] || 0) / yMax) * 260;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
      }}
    }}

    renderOverview();
    renderDurationTable();
    renderLegend();
    renderGantt();
    renderMarkers();
    drawConcurrency();
    document.getElementById('filter').addEventListener('input', renderGantt);
    document.getElementById('sort').addEventListener('change', renderGantt);
    document.getElementById('time-mode').addEventListener('change', renderGantt);
  </script>
</body>
</html>
"""
    template = template.replace("{{", "{").replace("}}", "}")
    return template.replace("__SAFE_TITLE__", safe_title).replace("__PAYLOAD__", payload)


def write_report(
    timeline_dir: Union[str, Path], output: Union[str, Path], title: str = "Rollout Timeline Report"
) -> TimelineReport:
    report = load_timelines(timeline_dir)
    Path(output).write_text(render_html(report, title=title), encoding="utf-8")
    return report


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(event, dict) and "event" in event and "monotonic" in event:
                events.append(event)
    return sorted(events, key=lambda item: float(item.get("monotonic", 0.0)))


def _summarize_session(path: Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    first = events[0]
    last = events[-1]
    session_id = str(first.get("session_id") or path.stem)
    instance_id = _first_field(events, "instance_id")
    start = float(first.get("monotonic", 0.0))
    end = float(last.get("monotonic", start))
    start_ts = float(first.get("ts", 0.0) or 0.0)
    end_ts = float(last.get("ts", start_ts) or start_ts)
    rollout_end = _last_event(events, {"rollout_end", "rollout_abort"})
    if rollout_end is not None:
        end = float(rollout_end.get("monotonic", end))
        end_ts = float(rollout_end.get("ts", end_ts) or end_ts)
    return {
        "session_id": session_id,
        "instance_id": instance_id,
        "path": str(path),
        "start": start,
        "end": end,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "start_iso": _iso_utc(start_ts),
        "end_iso": _iso_utc(end_ts),
        "duration": max(end - start, 0.0),
        "aborted": any(event.get("event") == "rollout_abort" for event in events),
        "is_solved": _first_field(events, "is_solved"),
        "reward": _first_field(events, "reward"),
        "event_count": len(events),
    }


def _extract_session_timeline(
    session: dict[str, Any], events: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    active: dict[str, list[dict[str, Any]]] = defaultdict(list)
    spans: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []

    for event in events:
        name = str(event.get("event"))
        if name in START_TO_KIND:
            active[_start_kind(name, event)].append(event)
        if name in END_TO_KIND:
            kind = _end_kind(name, event, active)
            if kind == "ags_exec_poll":
                if active[kind]:
                    active[kind].pop()
                continue
            start_event = active[kind].pop() if active[kind] else event
            spans.append(_make_span(session, kind, start_event, event))
        if name in ERROR_EVENTS and not (name == "ags_exec_error" and _is_ags_exec_poll(event)):
            markers.append(_make_marker(session, event))

    for kind, starts in active.items():
        if kind == "ags_exec_poll":
            continue
        for start_event in starts:
            span = _make_span(session, kind, start_event, events[-1])
            span["incomplete"] = True
            spans.append(span)

    return spans, markers


def _is_ags_exec_poll(event: dict[str, Any]) -> bool:
    preview = str(event.get("cmd_preview") or "").strip()
    return any(preview.startswith(prefix) for prefix in AGS_EXEC_POLL_PREFIXES)


def _start_kind(event_name: str, event: dict[str, Any]) -> str:
    kind = START_TO_KIND[event_name]
    if kind == "ags_exec" and _is_ags_exec_poll(event):
        return "ags_exec_poll"
    return kind


def _end_kind(event_name: str, event: dict[str, Any], active: dict[str, list[dict[str, Any]]]) -> str:
    kind = END_TO_KIND[event_name]
    if kind == "ags_exec" and (_is_ags_exec_poll(event) or active.get("ags_exec_poll")):
        return "ags_exec_poll"
    return kind


def _make_span(
    session: dict[str, Any], kind: str, start_event: dict[str, Any], end_event: dict[str, Any]
) -> dict[str, Any]:
    start = float(start_event.get("monotonic", 0.0))
    end = float(end_event.get("monotonic", start))
    start_ts = float(start_event.get("ts", 0.0) or 0.0)
    end_ts = float(end_event.get("ts", start_ts) or start_ts)
    span = {
        "session_id": session["session_id"],
        "instance_id": session.get("instance_id"),
        "kind": kind,
        "start": start,
        "end": end,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "start_iso": _iso_utc(start_ts),
        "end_iso": _iso_utc(end_ts),
        "duration": max(end - start, 0.0),
        "start_event": start_event.get("event"),
        "end_event": end_event.get("event"),
    }
    for key in (
        "sandbox_id",
        "request_id",
        "exit_code",
        "status",
        "url",
        "reason",
        "error_type",
        "cmd_preview",
        "input_tokens",
        "output_tokens",
        "contains_pip",
        "initialized",
    ):
        value = end_event.get(key, start_event.get(key))
        if value is not None:
            span[key] = value
    if end_event.get("event") in ERROR_EVENTS:
        span["error_event"] = end_event.get("event")
    return span


def _make_marker(session: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    marker = {
        "session_id": session["session_id"],
        "instance_id": session.get("instance_id"),
        "event": event.get("event"),
        "monotonic": float(event.get("monotonic", 0.0)),
        "ts": float(event.get("ts", 0.0) or 0.0),
    }
    for key in ("reason", "error_type", "status", "url", "cmd_preview", "prompt_tokens", "sandbox_id"):
        if event.get(key) is not None:
            marker[key] = event[key]
    return marker


def _build_summary(
    sessions: list[dict[str, Any]], spans: list[dict[str, Any]], markers: list[dict[str, Any]]
) -> dict[str, Any]:
    duration_by_kind: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[float]] = defaultdict(list)
    for span in spans:
        grouped[span["kind"]].append(float(span["duration"]))
    for kind, values in grouped.items():
        duration_by_kind[kind] = _duration_stats(values)

    all_times = [item["start"] for item in sessions] + [item["end"] for item in sessions]
    all_ts = [item["start_ts"] for item in sessions if item.get("start_ts")] + [
        item["end_ts"] for item in sessions if item.get("end_ts")
    ]
    marker_counter = Counter(marker["event"] for marker in markers)
    return {
        "sessions": len(sessions),
        "aborted_sessions": sum(1 for session in sessions if session["aborted"]),
        "error_events": len(markers),
        "skipped_sglang": marker_counter.get("sglang_generate_skipped", 0),
        "ags_execute_404": sum(
            1
            for marker in markers
            if marker.get("event") == "ags_exec_error" and int(marker.get("status") or 0) == 404
        ),
        "time_min": min(all_times) if all_times else 0.0,
        "time_max": max(all_times) if all_times else 1.0,
        "ts_min": min(all_ts) if all_ts else 0.0,
        "ts_max": max(all_ts) if all_ts else 1.0,
        "ts_min_iso": _iso_utc(min(all_ts)) if all_ts else "",
        "ts_max_iso": _iso_utc(max(all_ts)) if all_ts else "",
        "duration_by_kind": duration_by_kind,
        "markers_by_event": dict(marker_counter),
    }


def _duration_stats(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "sum": sum(ordered),
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "p90": _percentile(ordered, 0.90),
        "p99": _percentile(ordered, 0.99),
        "max": ordered[-1],
    }


def _percentile(ordered: list[float], ratio: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * ratio
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    frac = index - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _build_concurrency(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    changes: list[tuple[float, str, int]] = []
    for span in spans:
        if span["duration"] <= 0:
            continue
        changes.append((float(span["start"]), span["kind"], 1))
        changes.append((float(span["end"]), span["kind"], -1))
    changes.sort(key=lambda item: (item[0], -item[2]))

    current: Counter[str] = Counter()
    points: list[dict[str, Any]] = []
    for t, kind, delta in changes:
        current[kind] += delta
        if current[kind] <= 0:
            current.pop(kind, None)
        point = {"t": t}
        point.update(dict(current))
        points.append(point)
    return points


def _first_field(events: list[dict[str, Any]], field: str) -> Any:
    for event in events:
        if event.get(field) is not None:
            return event[field]
    return None


def _last_event(events: list[dict[str, Any]], names: set[str]) -> Optional[dict[str, Any]]:
    for event in reversed(events):
        if event.get("event") in names:
            return event
    return None


def _iso_utc(ts: float) -> str:
    if not ts:
        return ""
    return datetime.utcfromtimestamp(ts).isoformat(timespec="milliseconds") + "Z"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline-dir", required=True, help="Directory containing per-rollout *.jsonl timeline files.")
    parser.add_argument("--output", required=True, help="Path to write the standalone HTML report.")
    parser.add_argument("--title", default="Rollout Timeline Report", help="HTML report title.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = write_report(args.timeline_dir, args.output, title=args.title)
    print(
        f"Wrote {args.output} with {report.summary['sessions']} sessions, "
        f"{len(report.spans)} spans, {report.summary['error_events']} error markers."
    )


if __name__ == "__main__":
    main()
