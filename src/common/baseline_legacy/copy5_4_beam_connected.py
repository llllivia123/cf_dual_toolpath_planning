import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


_BASELINE_PATH = Path(__file__).with_name("path_generation copy5.py")
_BASELINE_SPEC = importlib.util.spec_from_file_location(
    "path_generation_copy5_baseline", _BASELINE_PATH
)
if _BASELINE_SPEC is None or _BASELINE_SPEC.loader is None:
    raise ImportError(f"Cannot load baseline module from {_BASELINE_PATH}")
_BASELINE_MODULE = importlib.util.module_from_spec(_BASELINE_SPEC)
_BASELINE_SPEC.loader.exec_module(_BASELINE_MODULE)
_BaseHybridToolpathPlanner = _BASELINE_MODULE.HybridToolpathPlanner


class HybridToolpathPlanner(_BaseHybridToolpathPlanner):
    def __init__(
        self,
        df_layer,
        line_width=0.4,
        layer_height=0.2,
        flow_factor=1.0,
        filament_diameter=1.75,
        output_dir=r"D:\竞赛\FDM碳纤维3D打印\test example\output\output_gcode\copy5_4_beam_connected",
        image_dir=r"D:\竞赛\FDM碳纤维3D打印\test example\assets\images\copy5_4_beam_connected",
    ):
        super().__init__(
            df_layer=df_layer,
            line_width=line_width,
            layer_height=layer_height,
            flow_factor=flow_factor,
            filament_diameter=filament_diameter,
            output_dir=output_dir,
            image_dir=image_dir,
        )

    def build_connected_components_for_beam(
        self, hole_center=None, hole_radius=0.0, offset_factor=None, wash_dis=0.2
    ):
        if offset_factor is None:
            offset_factor = self.line_width

        raw_segments = self.generate_raw_segments(
            hole_center=hole_center,
            hole_radius=hole_radius,
            offset_factor=offset_factor,
        )
        filtered_segments = self.filter_short_segments(raw_segments, min_length=0.0)
        rows = self.generate_scanline_rows(filtered_segments)
        connected_segments, dbg = self.connect_scanline_rows_debug(
            rows,
            hole_center=hole_center,
            hole_radius=hole_radius,
            offset_factor=offset_factor,
            wash_dis=wash_dis,
        )
        ordered_segments = self.order_segments_by_nearest_endpoint(connected_segments)
        greedy_breaks = self.detect_component_breaks(ordered_segments)
        return connected_segments, ordered_segments, greedy_breaks, dbg

    def best_endpoint_connection(self, comp_i, comp_j):
        pi0 = np.asarray(comp_i[0], dtype=float)
        pi1 = np.asarray(comp_i[-1], dtype=float)
        pj0 = np.asarray(comp_j[0], dtype=float)
        pj1 = np.asarray(comp_j[-1], dtype=float)
        candidates = [
            {
                "distance": float(np.linalg.norm(pi0 - pj0)),
                "i_endpoint": "start",
                "j_endpoint": "start",
                "p_i": pi0,
                "p_j": pj0,
                "mode": "i_start_to_j_start",
            },
            {
                "distance": float(np.linalg.norm(pi0 - pj1)),
                "i_endpoint": "start",
                "j_endpoint": "end",
                "p_i": pi0,
                "p_j": pj1,
                "mode": "i_start_to_j_end",
            },
            {
                "distance": float(np.linalg.norm(pi1 - pj0)),
                "i_endpoint": "end",
                "j_endpoint": "start",
                "p_i": pi1,
                "p_j": pj0,
                "mode": "i_end_to_j_start",
            },
            {
                "distance": float(np.linalg.norm(pi1 - pj1)),
                "i_endpoint": "end",
                "j_endpoint": "end",
                "p_i": pi1,
                "p_j": pj1,
                "mode": "i_end_to_j_end",
            },
        ]
        return min(candidates, key=lambda x: x["distance"])

    def build_feasible_graph(self, components, max_gap=3.0):
        comps = [np.asarray(seg, dtype=float) for seg in components if len(seg) >= 2]
        G = nx.Graph()
        rows = []
        for idx in range(len(comps)):
            G.add_node(int(idx))
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                info = self.best_endpoint_connection(comps[i], comps[j])
                feasible = bool(info["distance"] <= max_gap)
                row = {
                    "i": int(i),
                    "j": int(j),
                    "distance": float(info["distance"]),
                    "mode": info["mode"],
                    "i_endpoint": info["i_endpoint"],
                    "j_endpoint": info["j_endpoint"],
                    "p_i_x": float(info["p_i"][0]),
                    "p_i_y": float(info["p_i"][1]),
                    "p_j_x": float(info["p_j"][0]),
                    "p_j_y": float(info["p_j"][1]),
                    "feasible": feasible,
                }
                rows.append(row)
                if feasible:
                    G.add_edge(i, j, weight=float(info["distance"]), **row)
        return G, rows

    def audit_feasible_graph(self, G, max_gap=3.0, focus_nodes=(0, 23)):
        nodes = list(G.nodes())
        degrees = dict(G.degree())
        isolated = [int(n) for n, d in degrees.items() if d == 0]
        leaf_nodes = [int(n) for n, d in degrees.items() if d == 1]
        low_degree_nodes = [int(n) for n, d in degrees.items() if d <= 2]
        degree_distribution = dict(sorted(Counter(degrees.values()).items()))
        connected = bool(nx.is_connected(G)) if len(nodes) > 0 else True
        focus_neighbors = {
            int(n): sorted(int(x) for x in G.neighbors(n)) if n in G else []
            for n in focus_nodes
        }
        info = {
            "connected": connected,
            "nodes": len(nodes),
            "edges": int(G.number_of_edges()),
            "isolated_nodes": isolated,
            "leaf_nodes": leaf_nodes,
            "low_degree_nodes": low_degree_nodes,
            "degree_distribution": degree_distribution,
            "focus_neighbors": focus_neighbors,
            "max_gap": float(max_gap),
        }
        print(f"connected = {connected}")
        print(f"nodes = {info['nodes']}")
        print(f"edges = {info['edges']}")
        print(f"isolated nodes = {isolated}")
        print(f"leaf nodes = {leaf_nodes}")
        print(f"low degree nodes = {low_degree_nodes}")
        print(f"degree distribution = {degree_distribution}")
        print(f"focus node feasible neighbors = {focus_neighbors}")
        return info

    @staticmethod
    def endpoint_name_after_orientation(printed_role, reversed_flag):
        if printed_role not in {"start", "end"}:
            raise ValueError(f"printed_role must be start/end, got {printed_role}")
        if not reversed_flag:
            return printed_role
        return "end" if printed_role == "start" else "start"

    def _oriented_endpoints(self, seg, rev):
        seg = np.asarray(seg, dtype=float)
        return (seg[-1], seg[0]) if rev else (seg[0], seg[-1])

    def gap_key(self, gaps, max_connector_len=3.0):
        gaps = [float(g) for g in gaps]
        return (
            int(sum(g > max_connector_len for g in gaps)),
            float(max(gaps) if gaps else 0.0),
            float(sum(gaps)),
        )

    def prune_beam_diverse(self, states, k_per_end=20, beam_width=600, max_connector_len=3.0):
        buckets = defaultdict(list)
        for state in states:
            key = state.get("key")
            if key is None:
                key = self.gap_key(state.get("gaps", []), max_connector_len=max_connector_len)
                state["key"] = key
            buckets[int(state["last_node"])].append(state)
        kept = []
        for bucket in buckets.values():
            bucket.sort(key=lambda s: (s["key"], len(s["order"]), s["order"]))
            kept.extend(bucket[:k_per_end])
        kept.sort(key=lambda s: (s["key"], len(s["order"]), s["order"]))
        return kept[:beam_width]

    def oriented_beam_search_components(
        self,
        components,
        max_connector_len=3.0,
        beam_width=600,
        k_per_end=20,
        use_feasible_edges=True,
        feasible_graph=None,
    ):
        comps = [np.asarray(seg, dtype=float).copy() for seg in components if len(seg) >= 2]
        n = len(comps)
        if n == 0:
            return {
                "order": [],
                "revs": [],
                "used": frozenset(),
                "current_end": None,
                "gaps": [],
                "key": self.gap_key([], max_connector_len),
            }

        beam = []
        for start in range(n):
            for rev in (0, 1):
                _, s1 = self._oriented_endpoints(comps[start], bool(rev))
                beam.append(
                    {
                        "order": [int(start)],
                        "revs": [int(rev)],
                        "used": frozenset({int(start)}),
                        "last_node": int(start),
                        "current_end": np.asarray(s1, dtype=float).copy(),
                        "gaps": [],
                        "key": self.gap_key([], max_connector_len),
                    }
                )

        for _ in range(max(0, n - 1)):
            next_states = []
            for state in beam:
                remaining = [i for i in range(n) if i not in state["used"]]
                if not remaining:
                    next_states.append(state)
                    continue
                if use_feasible_edges and feasible_graph is not None:
                    nbrs = [
                        int(x)
                        for x in feasible_graph.neighbors(state["last_node"])
                        if int(x) not in state["used"]
                    ]
                    candidates = nbrs if nbrs else remaining
                else:
                    candidates = remaining
                for node in candidates:
                    for rev in (0, 1):
                        start_pt, end_pt = self._oriented_endpoints(comps[node], bool(rev))
                        gap = float(np.linalg.norm(start_pt - state["current_end"]))
                        gaps = state["gaps"] + [gap]
                        next_states.append(
                            {
                                "order": state["order"] + [int(node)],
                                "revs": state["revs"] + [int(rev)],
                                "used": state["used"] | {int(node)},
                                "last_node": int(node),
                                "current_end": np.asarray(end_pt, dtype=float).copy(),
                                "gaps": gaps,
                                "key": self.gap_key(gaps, max_connector_len),
                            }
                        )
            if not next_states:
                break
            beam = self.prune_beam_diverse(
                next_states,
                k_per_end=k_per_end,
                beam_width=beam_width,
                max_connector_len=max_connector_len,
            )

        best = min(beam, key=lambda s: (s["key"], len(s["order"]), s["order"]))
        best["key"] = self.gap_key(best["gaps"], max_connector_len)
        return best

    def build_oriented_components_from_state(self, components, state):
        comps = [np.asarray(seg, dtype=float).copy() for seg in components]
        out = []
        for idx, rev in zip(state.get("order", []), state.get("revs", [])):
            seg = comps[int(idx)]
            out.append(seg[::-1].copy() if int(rev) else seg.copy())
        return out

    def compute_component_gaps(self, oriented_components):
        gaps = []
        for a, b in zip(oriented_components[:-1], oriented_components[1:]):
            gaps.append(float(np.linalg.norm(np.asarray(b[0], dtype=float) - np.asarray(a[-1], dtype=float))))
        return gaps

    def evaluate_order_with_dp_orientation(self, components, order, max_connector_len=3.0):
        comps = [np.asarray(components[int(i)], dtype=float).copy() for i in order]
        n = len(comps)
        if n == 0:
            return {"order": [], "revs": [], "oriented": [], "gaps": [], "key": self.gap_key([], max_connector_len)}

        def start_pt(seg, rev):
            return seg[-1] if rev else seg[0]

        def end_pt(seg, rev):
            return seg[0] if rev else seg[-1]

        dp = [[None, None] for _ in range(n)]
        prev = [[None, None] for _ in range(n)]
        for rev in (0, 1):
            dp[0][rev] = (0, 0.0, 0.0)

        for i in range(1, n):
            for cur_rev in (0, 1):
                best = None
                best_prev = 0
                cur_start = start_pt(comps[i], cur_rev)
                for prev_rev in (0, 1):
                    prev_end = end_pt(comps[i - 1], prev_rev)
                    gap = float(np.linalg.norm(cur_start - prev_end))
                    cand = dp[i - 1][prev_rev]
                    cand = (
                        int(cand[0] + (gap > max_connector_len)),
                        float(max(cand[1], gap)),
                        float(cand[2] + gap),
                    )
                    if best is None or cand < best:
                        best = cand
                        best_prev = prev_rev
                dp[i][cur_rev] = best
                prev[i][cur_rev] = best_prev

        last_rev = 0 if dp[-1][0] <= dp[-1][1] else 1
        revs = [0] * n
        revs[-1] = last_rev
        for i in range(n - 1, 0, -1):
            revs[i - 1] = int(prev[i][revs[i]])

        oriented = [seg[::-1].copy() if rev else seg.copy() for seg, rev in zip(comps, revs)]
        gaps = self.compute_component_gaps(oriented)
        return {
            "order": [int(i) for i in order],
            "revs": [int(r) for r in revs],
            "oriented": oriented,
            "gaps": gaps,
            "key": self.gap_key(gaps, max_connector_len),
        }

    def relocate_refine_order(self, components, initial_order, max_connector_len=3.0, max_iter=50):
        best = self.evaluate_order_with_dp_orientation(
            components, initial_order, max_connector_len=max_connector_len
        )
        n = len(best["order"])
        for _ in range(max_iter):
            improved = False
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    cand_order = best["order"][:]
                    node = cand_order.pop(i)
                    cand_order.insert(j, node)
                    cand = self.evaluate_order_with_dp_orientation(
                        components, cand_order, max_connector_len=max_connector_len
                    )
                    if cand["key"] < best["key"]:
                        best = cand
                        improved = True
            if not improved:
                break
        return best

    def audit_order_endpoint_compatibility(self, components, order, revs, max_gap=3.0, T=None):
        comps = [np.asarray(seg, dtype=float) for seg in components]
        order = [int(x) for x in order]
        revs = [int(x) for x in revs]
        rows = []
        for idx, (a, b) in enumerate(zip(order[:-1], order[1:])):
            ra = bool(revs[idx])
            rb = bool(revs[idx + 1])
            a_end = self._oriented_endpoints(comps[a], ra)[1]
            b_start = self._oriented_endpoints(comps[b], rb)[0]
            actual_gap = float(np.linalg.norm(b_start - a_end))
            best = self.best_endpoint_connection(comps[a], comps[b])
            actual_mode = f"i_{self.endpoint_name_after_orientation('end', ra)}_to_j_{self.endpoint_name_after_orientation('start', rb)}"
            has_mst_edge = False
            if T is not None:
                try:
                    has_mst_edge = bool(T.has_edge(a, b))
                except Exception:
                    has_mst_edge = False
            rows.append(
                {
                    "index": int(idx),
                    "i": int(a),
                    "j": int(b),
                    "rev_i": int(ra),
                    "rev_j": int(rb),
                    "actual_gap": actual_gap,
                    "best_gap": float(best["distance"]),
                    "best_mode": best["mode"],
                    "actual_mode": actual_mode,
                    "has_mst_edge": has_mst_edge,
                    "endpoint_mismatch": bool(actual_mode != best["mode"]),
                    "is_long_gap": bool(actual_gap > max_gap),
                    "p0_x": float(a_end[0]),
                    "p0_y": float(a_end[1]),
                    "p1_x": float(b_start[0]),
                    "p1_y": float(b_start[1]),
                }
            )
        path = self.output_dir / "copy5_4_beam_connected_endpoint_audit.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return rows

    def build_typed_path_with_short_connectors(self, oriented_components, node_order, max_connector_len=3.0):
        typed_path = []
        connector_info = {
            "connector_count": 0,
            "connector_total_length": 0.0,
            "connector_max_length": 0.0,
            "connector_rejected_count": 0,
            "rejected": [],
            "path_valid": True,
        }
        for idx, seg in enumerate(oriented_components):
            seg = np.asarray(seg, dtype=float).copy()
            typed_path.append(
                {
                    "kind": "component",
                    "segment": seg,
                    "node": int(node_order[idx]),
                    "order_pos": int(idx),
                }
            )
            if idx >= len(oriented_components) - 1:
                continue
            nxt = np.asarray(oriented_components[idx + 1], dtype=float)
            gap = float(np.linalg.norm(nxt[0] - seg[-1]))
            if gap <= max_connector_len:
                conn = np.array([seg[-1], nxt[0]], dtype=float)
                typed_path.append(
                    {
                        "kind": "beam_connector",
                        "segment": conn,
                        "from_node": int(node_order[idx]),
                        "to_node": int(node_order[idx + 1]),
                        "gap": gap,
                        "index": int(connector_info["connector_count"]),
                    }
                )
                connector_info["connector_count"] += 1
                connector_info["connector_total_length"] += gap
                connector_info["connector_max_length"] = max(connector_info["connector_max_length"], gap)
            else:
                connector_info["connector_rejected_count"] += 1
                connector_info["rejected"].append(
                    {
                        "index": int(idx),
                        "from_node": int(node_order[idx]),
                        "to_node": int(node_order[idx + 1]),
                        "gap": gap,
                    }
                )
                connector_info["path_valid"] = False
        return typed_path, connector_info

    def audit_typed_path_hidden_jumps(self, typed_path, max_connector_len=3.0):
        rows = []
        last_geom_end = None
        last_geom_kind = None
        for idx, item in enumerate(typed_path):
            kind = item.get("kind")
            seg = np.asarray(item.get("segment", []), dtype=float)
            if kind == "rejected":
                rows.append(
                    {
                        "item_index": int(idx),
                        "prev_kind": last_geom_kind,
                        "kind": kind,
                        "hidden_gap": False,
                        "internal_max_step": 0.0,
                        "connector_oversize": False,
                    }
                )
                continue
            if len(seg) < 2:
                internal_max_step = 0.0
                start = seg[0] if len(seg) else None
                end = seg[-1] if len(seg) else None
            else:
                steps = np.linalg.norm(seg[1:] - seg[:-1], axis=1)
                internal_max_step = float(np.max(steps)) if len(steps) else 0.0
                start = seg[0]
                end = seg[-1]
            gap = 0.0 if last_geom_end is None or start is None else float(np.linalg.norm(start - last_geom_end))
            hidden_gap = bool(gap > 1e-6)
            connector_oversize = bool(kind == "beam_connector" and float(item.get("gap", 0.0)) > max_connector_len)
            rows.append(
                {
                    "item_index": int(idx),
                    "prev_kind": last_geom_kind,
                    "kind": kind,
                    "hidden_gap": hidden_gap,
                    "hidden_gap_value": gap,
                    "internal_max_step": internal_max_step,
                    "connector_oversize": connector_oversize,
                }
            )
            if end is not None:
                last_geom_end = end
                last_geom_kind = kind
        path = self.output_dir / "copy5_4_beam_connected_hidden_jump_audit.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return rows

    def _save_debug_png(self, typed_path, filename="copy5_4_debug.png"):
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib import rcParams

        rcParams["font.family"] = "serif"
        rcParams["font.size"] = 12

        fig, ax = plt.subplots(figsize=(12, 12))

        for item in typed_path:
            kind = item.get("kind")
            seg = np.asarray(item["segment"], dtype=float)

            if kind == "component":
                ax.plot(
                    seg[:, 0], seg[:, 1],
                    color="#555555",
                    linewidth=1.2,
                    alpha=0.8,
                    label="Scanline"
                )
            elif kind == "beam_connector":

                ax.plot(
                    seg[:, 0], seg[:, 1],
                    color="#D73027",
                    linewidth=2.0,
                    linestyle="-",
                    marker="o",
                    markersize=5,
                    markerfacecolor="none",
                    markeredgecolor="#D73027",
                    markeredgewidth=1.2,
                    alpha=0.9,
                    label="Connector"
                )

        # 去重图例
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right",
                fontsize=12, frameon=False, borderpad=0.3)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (mm)", fontsize=12)
        ax.set_ylabel("Y (mm)", fontsize=12)

        # 统计 connector 信息
        conn_lengths = [
            np.linalg.norm(np.array(seg[1]) - np.array(seg[0]))
            for item in typed_path if item.get("kind") == "beam_connector"
            for seg in [item["segment"]]
        ]
        max_conn_len = max(conn_lengths) if conn_lengths else 0
        total_conn_len = sum(conn_lengths)

        # 标题简短，统计信息放在右上角注释
        ax.set_title("Beam Connected Path", fontsize=14)
        ax.text(0.99, 0.01,
                f"Connectors={len(conn_lengths)}, maxL={max_conn_len:.2f} mm, totalL={total_conn_len:.2f} mm",
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=4))

        # 标记起点/终点
        first_seg = typed_path[0]["segment"]
        last_seg = typed_path[-1]["segment"]
        ax.plot(first_seg[0, 0], first_seg[0, 1], marker="^", color="green", markersize=8, label="Start")
        ax.plot(last_seg[1, 0], last_seg[1, 1], marker="v", color="red", markersize=8, label="End")

        fig.tight_layout()
        path = self.image_dir / filename
        fig.savefig(path, dpi=300, bbox_inches="tight")  # dpi 提升到 300
        plt.close(fig)
        return path

    def _save_beam_connected_png(self, typed_path, filename="copy5_4_beam_connected_path.png"):
        return self._save_debug_png(typed_path, filename=filename)

    
    def write_gcode_from_typed_path(
        self,
        typed_path,
        filename="copy5_4_beam_connected.gcode",
        z_height=None,
    ):
        if z_height is None:
            z_height = self.layer_height

        e_total = 0.0
        extrusion_area = self.line_width * self.layer_height * self.flow_factor
        filament_area = np.pi * (self.filament_diameter * 0.5) ** 2
        e_per_mm = extrusion_area / max(filament_area, 1e-12)

        travel_feed = 4800
        print_feed = 1800
        gcode_file = self.output_dir / filename

        lines = [
            "; COPY5-4 beam-connected G-code",
            "; algorithm = feasible graph + oriented beam search + relocate",
            "G21",
            "G90",
            "M82",
            "G92 E0",
            f"G0 Z{z_height:.3f} F{travel_feed}",
        ]

        last_point = None

        for item_idx, item in enumerate(typed_path):
            kind = item.get("kind")

            if kind == "rejected":
                raise RuntimeError(
                    f"Rejected connector exists before G-code export: "
                    f"index={item_idx}, from_node={item.get('from_node')}, "
                    f"to_node={item.get('to_node')}, gap={item.get('gap')}"
                )

            seg = np.asarray(item.get("segment", []), dtype=float)
            if len(seg) < 2:
                continue

            if kind == "component":
                lines.append(f"; type=component node={item.get('node')}")
            elif kind == "beam_connector":
                lines.append(
                    f"; type=beam_connector "
                    f"from_node={item.get('from_node')} "
                    f"to_node={item.get('to_node')} "
                    f"length={float(item.get('gap', 0.0)):.3f}"
                )
            else:
                lines.append(f"; type={kind}")

            start = seg[0]

            if last_point is None:
                lines.append(f"G0 X{start[0]:.3f} Y{start[1]:.3f} F{travel_feed}")
            else:
                hidden_gap = float(np.linalg.norm(start - last_point))
                if hidden_gap > 1e-6:
                    raise RuntimeError(
                        f"Hidden gap before item {item_idx}: "
                        f"type={kind}, gap={hidden_gap:.6f}"
                    )

            for p0, p1 in zip(seg[:-1], seg[1:]):
                dist = float(np.linalg.norm(p1 - p0))
                if dist <= 1e-9:
                    continue
                e_total += dist * e_per_mm
                lines.append(
                    f"G1 X{p1[0]:.3f} Y{p1[1]:.3f} "
                    f"E{e_total:.5f} F{print_feed}"
                )

            last_point = seg[-1].copy()

        lines.extend(
            [
                "G92 E0",
                f"G0 Z{z_height + 2.0:.3f} F{travel_feed}",
                "M400",
                "M84",
            ]
        )

        gcode_file.write_text("\n".join(lines), encoding="utf-8")
        print(f"G-code saved: {gcode_file}")
        return gcode_file

    def build_connected_components_for_debug_demo(
        self, hole_center=None, hole_radius=0.0, offset_factor=None, wash_dis=0.2
    ):
        return self.build_connected_components_for_beam(
            hole_center=hole_center,
            hole_radius=hole_radius,
            offset_factor=offset_factor,
            wash_dis=wash_dis,
        )


def run_beam_connected():
    csv_path = Path(r"D:\竞赛\FDM碳纤维3D打印\test example\data\principal_stress_directions_2D.csv")
    output_dir = Path(r"D:\竞赛\FDM碳纤维3D打印\test example\output\output_gcode\copy5_4_beam_connected")
    image_dir = Path(r"D:\竞赛\FDM碳纤维3D打印\test example\assets\images\copy5_4_beam_connected")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    planner = HybridToolpathPlanner(df, output_dir=str(output_dir), image_dir=str(image_dir))

    hole = planner.estimate_true_center_and_radius()
    hole_center = None if hole is None else hole["center"]
    hole_radius = 0.0 if hole is None else float(hole["radius"])

    connected_segments, ordered_segments, greedy_breaks, dbg = planner.build_connected_components_for_beam(
        hole_center=hole_center, hole_radius=hole_radius
    )
    components = connected_segments
    greedy_max_break = float(greedy_breaks[0]["distance"]) if greedy_breaks else 0.0

    G_feasible, feasible_rows = planner.build_feasible_graph(components, max_gap=3.0)
    feasible_info = planner.audit_feasible_graph(G_feasible, max_gap=3.0)
    feasible_csv = output_dir / "copy5_4_beam_connected_feasible_edges.csv"
    pd.DataFrame(feasible_rows).to_csv(feasible_csv, index=False)

    best_state = planner.oriented_beam_search_components(
        components,
        max_connector_len=3.0,
        beam_width=600,
        k_per_end=20,
        use_feasible_edges=True,
        feasible_graph=G_feasible,
    )
    oriented = planner.build_oriented_components_from_state(components, best_state)
    beam_gaps = planner.compute_component_gaps(oriented)
    beam_key = planner.gap_key(beam_gaps, max_connector_len=3.0)

    if beam_key[0] > 0:
        refined = planner.relocate_refine_order(
            components,
            best_state["order"],
            max_connector_len=3.0,
        )
        final_order = refined["order"]
        final_revs = refined["revs"]
        final_oriented = refined["oriented"]
        final_gaps = refined["gaps"]
        final_key = refined["key"]
        method = "beam_plus_relocate"
    else:
        final_order = best_state["order"]
        final_revs = best_state["revs"]
        final_oriented = oriented
        final_gaps = beam_gaps
        final_key = beam_key
        method = "beam"

    endpoint_rows = planner.audit_order_endpoint_compatibility(
        components,
        final_order,
        final_revs,
        max_gap=3.0,
        T=None,
    )

    typed_path, connector_info = planner.build_typed_path_with_short_connectors(
        final_oriented,
        final_order,
        max_connector_len=3.0,
    )
    hidden_rows = planner.audit_typed_path_hidden_jumps(typed_path, max_connector_len=3.0)
    debug_png = planner._save_debug_png(
        typed_path,
        filename="copy5_4.png",
    )

    hidden_bad = [
        row
        for row in hidden_rows
        if bool(row.get("hidden_gap")) or bool(row.get("connector_oversize"))
    ]
    path_valid = bool(
        final_key[0] == 0
        and connector_info["connector_rejected_count"] == 0
        and len(hidden_bad) == 0
    )

    gcode_file = None
    if path_valid:
        gcode_file = planner.write_gcode_from_typed_path(
            typed_path,
            filename="copy5_4_beam_connected.gcode",
        )
    else:
        print("Path invalid. G-code export skipped.")

    summary = {
        "version": "copy5_4_beam_connected",
        "method": method,
        "connected_components": int(len(components)),
        "greedy_max_break": float(greedy_max_break),
        "feasible_graph_connected": bool(feasible_info["connected"]),
        "feasible_graph_edges": int(feasible_info["edges"]),
        "beam_key": list(beam_key),
        "final_key": list(final_key),
        "final_max_gap": float(final_key[1]),
        "final_total_gap": float(final_key[2]),
        "final_long_gap_count": int(final_key[0]),
        "connector_count": int(connector_info["connector_count"]),
        "connector_total_length": float(connector_info["connector_total_length"]),
        "connector_max_length": float(connector_info["connector_max_length"]),
        "connector_rejected_count": int(connector_info["connector_rejected_count"]),
        "hidden_bad_count": int(len(hidden_bad)),
        "path_valid": bool(path_valid),
        "gcode_file": None if gcode_file is None else str(gcode_file),
        "debug_png": str(debug_png),
    }
    summary_path = output_dir / "copy5_4_beam_connected_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nCOPY5-4 BEAM CONNECTED SUMMARY\n")
    print(f"connected components = {len(components)}")
    print(f"greedy max break = {greedy_max_break:.3f}")
    print(f"feasible graph connected = {feasible_info['connected']}")
    print(f"method = {method}")
    print(f"final key = {final_key}")
    print(f"final max gap = {final_key[1]:.3f}")
    print(f"final total gap = {final_key[2]:.3f}")
    print(f"final long_gap_count = {final_key[0]}")
    print(f"connector count = {connector_info['connector_count']}")
    print(f"connector total length = {connector_info['connector_total_length']:.3f}")
    print(f"connector max length = {connector_info['connector_max_length']:.3f}")
    print(f"connector rejected count = {connector_info['connector_rejected_count']}")
    print(f"hidden bad count = {len(hidden_bad)}")
    print(f"path_valid = {path_valid}")
    print(f"gcode = {gcode_file}")

    return {
        "planner": planner,
        "components": components,
        "best_state": best_state,
        "typed_path": typed_path,
        "summary": summary,
        "endpoint_rows": endpoint_rows,
        "hidden_rows": hidden_rows,
    }

if __name__ == "__main__":
    run_beam_connected()
