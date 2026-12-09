import streamlit as st
import plotly.graph_objects as go


_FLAGGED_COLOR = "#D9534F"
_NEUTRAL_COLOR = "#3B82F6"


def _formatting(unit: str, axis: str) -> tuple[str, str, str, str]:
    if unit == "pct":
        return f"%{{{axis}:.1f}}%", ".1f", "", "%"
    if unit == "inr":
        return f"₹%{{{axis}:,.0f}}", ",.0f", "₹", ""
    if unit == "number":
        return f"%{{{axis}:,.2f}}", ",.2f", "", ""
    if unit == "count":
        return f"%{{{axis}:.0f}}", ".0f", "", ""
    raise ValueError(f"Unsupported chart unit: {unit}")


def _point_colors(data: list[dict]) -> list[str]:
    return [
        _FLAGGED_COLOR if point.get("flagged") is True else _NEUTRAL_COLOR
        for point in data
    ]


def render_charts(charts: list[dict], key_prefix: str = "chart") -> None:
    for idx, chart in enumerate(charts[:3]):
        chart_type = chart["chart_type"]
        unit = chart["unit"]
        data = chart["data"]
        colors = _point_colors(data)
        fig = go.Figure()

        if chart_type == "bar":
            hover, tick_format, tick_prefix, tick_suffix = _formatting(unit, "y")
            fig.add_trace(
                go.Bar(
                    x=[point["label"] for point in data],
                    y=[point["value"] for point in data],
                    marker_color=colors,
                    hovertemplate=f"%{{x}}<br>{hover}<extra></extra>",
                )
            )
            fig.update_yaxes(
                tickformat=tick_format,
                tickprefix=tick_prefix,
                ticksuffix=tick_suffix,
            )
        elif chart_type == "horizontal_bar":
            hover, tick_format, tick_prefix, tick_suffix = _formatting(unit, "x")
            fig.add_trace(
                go.Bar(
                    x=[point["value"] for point in data],
                    y=[point["label"] for point in data],
                    orientation="h",
                    marker_color=colors,
                    hovertemplate=f"%{{y}}<br>{hover}<extra></extra>",
                )
            )
            fig.update_xaxes(
                tickformat=tick_format,
                tickprefix=tick_prefix,
                ticksuffix=tick_suffix,
            )
            fig.update_yaxes(autorange="reversed")
        elif chart_type == "grouped_bar":
            hover, tick_format, tick_prefix, tick_suffix = _formatting(unit, "y")
            series_names = list(
                dict.fromkeys(point.get("series") or "Other" for point in data)
            )
            for series_name in series_names:
                series_points = [
                    point
                    for point in data
                    if (point.get("series") or "Other") == series_name
                ]
                fig.add_trace(
                    go.Bar(
                        name=series_name,
                        x=[point["label"] for point in series_points],
                        y=[point["value"] for point in series_points],
                        marker_color=_point_colors(series_points),
                        hovertemplate=(
                            f"%{{x}}<br>{hover}<extra>%{{fullData.name}}</extra>"
                        ),
                    )
                )
            fig.update_layout(barmode="group")
            fig.update_yaxes(
                tickformat=tick_format,
                tickprefix=tick_prefix,
                ticksuffix=tick_suffix,
            )
        elif chart_type == "donut":
            hover, _, _, _ = _formatting(unit, "value")
            fig.add_trace(
                go.Pie(
                    labels=[point["label"] for point in data],
                    values=[point["value"] for point in data],
                    hole=0.45,
                    marker_colors=colors,
                    hovertemplate=f"%{{label}}<br>{hover}<extra></extra>",
                )
            )
        elif chart_type == "line":
            hover, tick_format, tick_prefix, tick_suffix = _formatting(unit, "y")
            fig.add_trace(
                go.Scatter(
                    x=[point["label"] for point in data],
                    y=[point["value"] for point in data],
                    mode="lines+markers",
                    line={"color": _NEUTRAL_COLOR},
                    marker={"color": colors},
                    hovertemplate=f"%{{x}}<br>{hover}<extra></extra>",
                )
            )
            fig.update_yaxes(
                tickformat=tick_format,
                tickprefix=tick_prefix,
                ticksuffix=tick_suffix,
            )
        else:
            raise ValueError(f"Unsupported chart type: {chart_type}")

        threshold = chart.get("threshold_value")
        if threshold is not None and chart_type != "donut":
            annotation = chart.get("threshold_label") or f"Threshold: {threshold}"
            if chart_type == "horizontal_bar":
                fig.add_vline(
                    x=threshold,
                    line_dash="dash",
                    annotation_text=annotation,
                )
            else:
                fig.add_hline(
                    y=threshold,
                    line_dash="dash",
                    annotation_text=annotation,
                )

        fig.update_layout(title=chart["title"], template="plotly_white")
        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"{key_prefix}_{idx}",
        )
        st.caption(chart["caption"])
