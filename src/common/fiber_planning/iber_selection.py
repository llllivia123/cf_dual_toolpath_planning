from __future__ import annotations


def select_curve_subset(
    curve_candidates,
    max_selected_length,
    min_selected_curve_length: float | None = None,
    selection_label: str = "default",
):
    eligible = [candidate for candidate in curve_candidates if candidate.metrics.is_cf_alignment_candidate]
    if min_selected_curve_length is not None:
        threshold = float(min_selected_curve_length)
        eligible = [candidate for candidate in eligible if candidate.metrics.length >= threshold]
    eligible.sort(key=lambda candidate: candidate.metrics.curve_score, reverse=True)
    selected = []
    total_length = 0.0
    for candidate in eligible:
        if total_length + candidate.metrics.length > max_selected_length and selected:
            continue
        selected.append(candidate)
        total_length += candidate.metrics.length
        if total_length >= max_selected_length:
            break
    return selected
