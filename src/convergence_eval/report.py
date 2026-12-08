from __future__ import annotations

from collections.abc import Sequence
from xml.sax.saxutils import escape

from convergence_eval.graders_efficiency import compute_pareto_frontier
from convergence_eval.models import (
    GateVerdict,
    JudgeCalibrationReport,
    RegressionDiff,
    SuiteResult,
)


def _fmt_pct(value: float) -> str:
    return f"{float(value) * 100.0:.1f}%"


def _fmt_num(value: float, decimals: int = 3) -> str:
    return f"{float(value):.{decimals}f}"


def _fmt_signed(value: float, decimals: int = 4) -> str:
    return f"{float(value):+.{decimals}f}"


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _render_quality_table(suites: Sequence[SuiteResult]) -> list[str]:
    lines = [
        "## Quality, Grounding, and Reliability",
        "",
        (
            "| Config | Cases | Trials | Avg Quality | Citation Faithfulness | "
            "Claim Support | Trap Resistance | Constraint Flip | Pass Rate | pass@k | pass^k |"
        ),
        (
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        ),
    ]
    for suite in suites:
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_md_cell(suite.config_name),
                    str(suite.case_count),
                    str(suite.trials_per_case),
                    _fmt_num(suite.avg_quality, 3),
                    _fmt_pct(suite.avg_citation_faithfulness),
                    _fmt_pct(suite.avg_claim_support),
                    _fmt_pct(suite.trap_resistance_rate),
                    _fmt_pct(suite.constraint_flip_rate),
                    _fmt_pct(suite.pass_rate),
                    _fmt_pct(suite.pass_at_k),
                    _fmt_pct(suite.pass_pow_k),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _render_efficiency_table(
    suites: Sequence[SuiteResult],
    frontier: set[str],
) -> list[str]:
    lines = [
        "## Meta-Convergence Efficiency",
        "",
        (
            "| Config | Avg Cycles | Stabilization Cycle | Wasted Cycles | "
            "Premature Stop | Avg Tokens | Quality / 1k Tokens | Pareto Frontier |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for suite in suites:
        on_frontier = "Yes" if suite.config_name in frontier else "No"
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_md_cell(suite.config_name),
                    _fmt_num(suite.avg_cycles, 2),
                    _fmt_num(suite.avg_stabilization_cycle, 2),
                    _fmt_num(suite.avg_wasted_cycles, 2),
                    _fmt_pct(suite.premature_stop_rate),
                    f"{suite.avg_tokens:,.1f}",
                    _fmt_num(suite.avg_quality_per_1k_tokens, 4),
                    on_frontier,
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _render_constraint_flip_table(suites: Sequence[SuiteResult]) -> list[str]:
    pair_order: list[str] = []
    pair_case_ids: dict[str, list[str]] = {}
    for suite in suites:
        for pair_id, info in suite.pair_results.items():
            if pair_id not in pair_case_ids:
                pair_order.append(pair_id)
                raw_ids = info.get("case_ids") or []
                pair_case_ids[pair_id] = [str(cid) for cid in raw_ids]

    if not pair_order:
        return []

    headers = ["Pair ID", "Cases"] + [_escape_md_cell(s.config_name) for s in suites]
    align = ["---", "---"] + [":---:" for _ in suites]
    lines = [
        "## Constraint-Flip Pairs",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for pair_id in pair_order:
        cases_str = ", ".join(pair_case_ids.get(pair_id, [])) or "-"
        cells = [_escape_md_cell(pair_id), _escape_md_cell(cases_str)]
        for suite in suites:
            info = suite.pair_results.get(pair_id)
            if not isinstance(info, dict):
                cells.append("-")
                continue
            passed = bool(info.get("passed", False))
            rate = float(info.get("flip_rate", 1.0 if passed else 0.0))
            status = "PASS" if passed else "FAIL"
            cells.append(f"{status} ({_fmt_pct(rate)})")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _render_regression_diff_section(diff: RegressionDiff) -> list[str]:
    lines = [
        f"## Regression Diff: `{diff.baseline_config}` -> `{diff.candidate_config}`",
        "",
        (
            f"- Shared cases: **{len(diff.shared_case_ids)}** | "
            f"Added cases: **{len(diff.added_case_ids)}** | "
            f"Removed cases: **{len(diff.removed_case_ids)}**"
        ),
    ]
    if diff.added_case_ids:
        lines.append(f"- Added case IDs: {', '.join(diff.added_case_ids)}")
    if diff.removed_case_ids:
        lines.append(f"- Removed case IDs: {', '.join(diff.removed_case_ids)}")

    lines.extend(
        [
            "",
            "| Metric | Delta (Candidate - Baseline) |",
            "| --- | ---: |",
            f"| Avg Quality | {_fmt_signed(diff.quality_delta, 4)} |",
            f"| Citation Faithfulness | {_fmt_signed(diff.citation_faithfulness_delta, 4)} |",
            f"| Claim Support | {_fmt_signed(diff.claim_support_delta, 4)} |",
            f"| Trap Resistance | {_fmt_signed(diff.trap_resistance_delta, 4)} |",
            f"| Constraint Flip | {_fmt_signed(diff.constraint_flip_delta, 4)} |",
            f"| pass^k | {_fmt_signed(diff.pass_pow_k_delta, 4)} |",
            f"| Avg Cycles | {_fmt_signed(diff.avg_cycles_delta, 3)} |",
            f"| Avg Wasted Cycles | {_fmt_signed(diff.avg_wasted_cycles_delta, 3)} |",
            f"| Avg Tokens | {_fmt_signed(diff.avg_tokens_delta, 1)} |",
            f"| Quality / 1k Tokens | {_fmt_signed(diff.quality_per_1k_tokens_delta, 4)} |",
            "",
        ]
    )

    if diff.case_deltas:
        lines.extend(
            [
                "### Per-Case Deltas",
                "",
                (
                    "| Case ID | Category | Baseline Quality | Candidate Quality | "
                    "Quality Delta | Wasted Cycles Delta | Tokens Delta |"
                ),
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in diff.case_deltas:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _escape_md_cell(str(item.get("case_id", ""))),
                        _escape_md_cell(str(item.get("category", ""))),
                        _fmt_num(float(item.get("baseline_quality", 0.0)), 3),
                        _fmt_num(float(item.get("candidate_quality", 0.0)), 3),
                        _fmt_signed(float(item.get("quality_delta", 0.0)), 4),
                        _fmt_signed(float(item.get("avg_wasted_cycles_delta", 0.0)), 2),
                        _fmt_signed(float(item.get("avg_tokens_delta", 0.0)), 1),
                    ]
                )
                + " |"
            )
        lines.append("")

    return lines


def _render_gate_verdict_section(verdict: GateVerdict) -> list[str]:
    status = "PASS" if verdict.passed else ("INVALID INPUT" if verdict.exit_code == 2 else "FAIL")
    lines = [
        "## CI Gate Verdict",
        "",
        f"- Status: **{status}** (exit code `{verdict.exit_code}`)",
    ]
    if verdict.reasons:
        lines.append("- Failure reasons:")
        for reason in verdict.reasons:
            lines.append(f"  - {reason}")
    else:
        lines.append("- All configured regression and efficiency thresholds passed.")

    if verdict.checked_metrics:
        lines.extend(
            [
                "",
                "| Checked Metric | Value |",
                "| --- | ---: |",
            ]
        )
        for key, value in verdict.checked_metrics.items():
            if isinstance(value, float):
                formatted = f"{value:.4f}"
            else:
                formatted = str(value)
            lines.append(f"| {_escape_md_cell(str(key))} | {formatted} |")
    lines.append("")
    return lines


def render_suite_markdown(
    suites: Sequence[SuiteResult],
    diff: RegressionDiff | None = None,
    *,
    gate_verdict: GateVerdict | None = None,
    pareto_svg_path: str | None = None,
) -> str:
    """Render a complete Markdown benchmark report for one or more SuiteResults."""
    suite_list = list(suites)
    frontier_list = compute_pareto_frontier(suite_list) if suite_list else []
    frontier_set = set(frontier_list)

    lines: list[str] = ["# Convergence Eval Benchmark Report", ""]

    if suite_list:
        versions = sorted({s.dataset_version for s in suite_list})
        lines.append(f"- Dataset version: `{', '.join(versions)}`")
        lines.append(f"- Configs evaluated: `{', '.join(s.config_name for s in suite_list)}`")
        lines.append(
            f"- Pareto-optimal configs: `{', '.join(frontier_list) if frontier_list else 'none'}`"
        )
        lines.append("")

        lines.extend(_render_quality_table(suite_list))
        lines.extend(_render_efficiency_table(suite_list, frontier_set))
        lines.extend(_render_constraint_flip_table(suite_list))

        if pareto_svg_path:
            lines.extend(
                [
                    "## Pareto Frontier Chart",
                    "",
                    f"![Quality vs. Token Cost Pareto Frontier]({pareto_svg_path})",
                    "",
                ]
            )
    else:
        lines.extend(["No suite results were provided.", ""])

    if diff is not None:
        lines.extend(_render_regression_diff_section(diff))

    if gate_verdict is not None:
        lines.extend(_render_gate_verdict_section(gate_verdict))

    return "\n".join(lines).rstrip() + "\n"


def render_calibration_markdown(report: JudgeCalibrationReport) -> str:
    """Render a Markdown summary of a JudgeCalibrationReport."""
    status = "PASS" if report.passed_calibration else "FAIL"
    lines = [
        "# Judge Calibration Report",
        "",
        f"- Status: **{status}**",
        f"- Aligned samples: **{report.sample_count}**",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Cohen's Kappa | {report.cohens_kappa:.4f} |",
        f"| Spearman Rho | {report.spearman_rho:.4f} |",
        f"| Mean Absolute Error | {report.mean_absolute_error:.4f} |",
        "",
    ]
    if report.notes:
        lines.append("## Notes")
        lines.append("")
        for note in report.notes:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _compute_axis_bounds(
    values: Sequence[float],
    *,
    min_floor: float | None = None,
    max_ceil: float | None = None,
    pad_fraction: float = 0.12,
    default_span: float = 1.0,
) -> tuple[float, float]:
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-9:
        pad = max(abs(lo) * 0.15, default_span * 0.5)
        lo -= pad
        hi += pad
    else:
        pad = span * pad_fraction
        lo -= pad
        hi += pad

    if min_floor is not None:
        lo = max(min_floor, lo)
    if max_ceil is not None:
        hi = min(max_ceil, hi)

    if hi - lo <= 1e-9:
        hi = lo + default_span
    return lo, hi


def _format_token_tick(value: float) -> str:
    if abs(value) >= 1000.0:
        return f"{value / 1000.0:.1f}k"
    return f"{value:.0f}"


def render_pareto_svg(
    suites: Sequence[SuiteResult],
    *,
    width: int = 760,
    height: int = 440,
    title: str = "Quality vs. Token Cost Pareto Frontier",
) -> str:
    """Render a self-contained SVG scatter plot of avg_tokens vs. avg_quality."""
    if width < 320 or height < 220:
        raise ValueError(f"SVG dimensions must be at least 320x220, got {width}x{height}")

    suite_list = list(suites)
    safe_title = escape(title)

    if not suite_list:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{safe_title}">\n'
            f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" '
            f'stroke="#d0d7de" stroke-width="1" rx="8"/>\n'
            f'  <text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="15" fill="#57606a">'
            f"No suite results available for Pareto plot</text>\n"
            "</svg>\n"
        )

    frontier_names = set(compute_pareto_frontier(suite_list))

    margin_left = 76.0
    margin_right = 44.0
    margin_top = 56.0
    margin_bottom = 72.0
    plot_w = float(width) - margin_left - margin_right
    plot_h = float(height) - margin_top - margin_bottom

    tokens = [max(0.0, float(s.avg_tokens)) for s in suite_list]
    qualities = [float(s.avg_quality) for s in suite_list]

    x_min, x_max = _compute_axis_bounds(
        tokens,
        min_floor=0.0,
        pad_fraction=0.14,
        default_span=1000.0,
    )
    y_min, y_max = _compute_axis_bounds(
        qualities,
        min_floor=0.0,
        max_ceil=1.0,
        pad_fraction=0.14,
        default_span=0.2,
    )

    inner_pad = 14.0

    def map_x(val: float) -> float:
        return (
            margin_left
            + inner_pad
            + ((val - x_min) / (x_max - x_min)) * (plot_w - 2.0 * inner_pad)
        )

    def map_y(val: float) -> float:
        return (
            margin_top
            + plot_h
            - inner_pad
            - ((val - y_min) / (y_max - y_min)) * (plot_h - 2.0 * inner_pad)
        )

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{safe_title}">'
        ),
        (
            f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" '
            f'stroke="#d0d7de" stroke-width="1" rx="8"/>'
        ),
        (
            f'  <text x="{margin_left:.1f}" y="30" font-family="sans-serif" '
            f'font-size="16" font-weight="600" fill="#1f2328">{safe_title}</text>'
        ),
        (
            f'  <rect x="{margin_left:.1f}" y="{margin_top:.1f}" '
            f'width="{plot_w:.1f}" height="{plot_h:.1f}" fill="#f8fafc" '
            f'stroke="#cbd5e1" stroke-width="1"/>'
        ),
    ]

    # Gridlines and tick labels (5 ticks per axis)
    tick_count = 5
    for idx in range(tick_count):
        frac = idx / float(tick_count - 1)
        x_val = x_min + frac * (x_max - x_min)
        x_pos = map_x(x_val)
        parts.append(
            f'  <line x1="{x_pos:.1f}" y1="{margin_top:.1f}" '
            f'x2="{x_pos:.1f}" y2="{margin_top + plot_h:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{x_pos:.1f}" y="{margin_top + plot_h + 20:.1f}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="11" fill="#475569">'
            f"{escape(_format_token_tick(x_val))}</text>"
        )

        y_val = y_min + frac * (y_max - y_min)
        y_pos = map_y(y_val)
        parts.append(
            f'  <line x1="{margin_left:.1f}" y1="{y_pos:.1f}" '
            f'x2="{margin_left + plot_w:.1f}" y2="{y_pos:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{margin_left - 10:.1f}" y="{y_pos + 4:.1f}" '
            f'text-anchor="end" font-family="sans-serif" font-size="11" fill="#475569">'
            f"{y_val:.2f}</text>"
        )

    # Axis titles
    parts.append(
        f'  <text x="{margin_left + plot_w / 2:.1f}" y="{height - 16:.1f}" '
        f'text-anchor="middle" font-family="sans-serif" font-size="12" '
        f'font-weight="600" fill="#334155">Average Tokens (lower is cheaper)</text>'
    )
    y_axis_cx = 22.0
    y_axis_cy = margin_top + plot_h / 2.0
    parts.append(
        f'  <text x="{y_axis_cx:.1f}" y="{y_axis_cy:.1f}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 {y_axis_cx:.1f} {y_axis_cy:.1f})">'
        f"Average Quality (higher is better)</text>"
    )

    # Pareto frontier polyline sorted by ascending avg_tokens
    frontier_suites = sorted(
        [s for s in suite_list if s.config_name in frontier_names],
        key=lambda s: (float(s.avg_tokens), -float(s.avg_quality)),
    )
    if len(frontier_suites) >= 2:
        poly_points = " ".join(
            f"{map_x(max(0.0, float(s.avg_tokens))):.1f},{map_y(float(s.avg_quality)):.1f}"
            for s in frontier_suites
        )
        parts.append(
            f'  <polyline fill="none" stroke="#0f766e" stroke-width="2.2" '
            f'stroke-dasharray="6,4" points="{poly_points}"/>'
        )

    # Scatter points and non-overlapping labels
    used_label_coords: list[tuple[float, float]] = []
    for suite in suite_list:
        px = map_x(max(0.0, float(suite.avg_tokens)))
        py = map_y(float(suite.avg_quality))
        is_frontier = suite.config_name in frontier_names
        safe_name = escape(suite.config_name)
        tooltip = escape(
            f"{suite.config_name}: quality={suite.avg_quality:.3f}, "
            f"tokens={suite.avg_tokens:.1f}, cycles={suite.avg_cycles:.2f}"
        )

        if is_frontier:
            parts.append(
                f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="10" fill="none" '
                f'stroke="#14b8a6" stroke-width="1.5" opacity="0.6"/>'
            )
            parts.append(
                f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="#0f766e" '
                f'stroke="#ffffff" stroke-width="1.5"><title>{tooltip}</title></circle>'
            )
        else:
            parts.append(
                f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#64748b" '
                f'stroke="#ffffff" stroke-width="1.5"><title>{tooltip}</title></circle>'
            )

        near_right = px > (margin_left + plot_w * 0.72)
        anchor = "end" if near_right else "start"
        lx = px - 12.0 if near_right else px + 12.0
        ly = py - 8.0 if py > (margin_top + 24.0) else py + 18.0

        # Nudge vertically if colliding with an earlier label
        for prev_x, prev_y in used_label_coords:
            if abs(lx - prev_x) < 110.0 and abs(ly - prev_y) < 16.0:
                ly = prev_y + 16.0
        ly = max(margin_top + 14.0, min(margin_top + plot_h - 6.0, ly))
        used_label_coords.append((lx, ly))

        label_fill = "#0f172a" if is_frontier else "#475569"
        weight = "600" if is_frontier else "400"
        parts.append(
            f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
            f'font-family="sans-serif" font-size="11.5" font-weight="{weight}" '
            f'fill="{label_fill}">{safe_name} ({suite.avg_quality:.2f})</text>'
        )

    # Legend in top-right header area
    legend_y = 26.0
    legend_x1 = float(width) - 245.0
    legend_x2 = float(width) - 115.0
    parts.extend(
        [
            f'  <circle cx="{legend_x1:.1f}" cy="{legend_y:.1f}" r="5" fill="#0f766e"/>',
            (
                f'  <text x="{legend_x1 + 10:.1f}" y="{legend_y + 4:.1f}" '
                f'font-family="sans-serif" font-size="11" fill="#334155">Pareto Frontier</text>'
            ),
            f'  <circle cx="{legend_x2:.1f}" cy="{legend_y:.1f}" r="5" fill="#64748b"/>',
            (
                f'  <text x="{legend_x2 + 10:.1f}" y="{legend_y + 4:.1f}" '
                f'font-family="sans-serif" font-size="11" fill="#334155">Dominated</text>'
            ),
        ]
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


__all__ = [
    "render_calibration_markdown",
    "render_pareto_svg",
    "render_suite_markdown",
]
