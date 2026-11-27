import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_DIRS = [
    # ROOT / "baselines" / "logs" / "evaluation" / "original_0117train1_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan1_0518train2_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "original_0117train1_20",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan1_0518train2_20",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan2_0520plan2v2_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan3_0521plan3_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0605plan4_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0605plan4_20",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0605plan4_10_episode-3k",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0605plan4_20_episode-3k",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0605plan4_10_episode-5k",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0605plan4_20_episode-5k",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0610plan4-a_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0611plan4-b_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0611plan4-c_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0611plan4_b+c_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan4_0612plan4-f_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan5_0618plan5_10",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan5_0618plan5_10_episode-3k",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan5_0618plan5_10_episode-5k",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan5_0618plan5_20_episode-3k",
    # ROOT / "baselines" / "logs" / "evaluation" / "plan5_0618plan5_20_episode-5k",
    ROOT / "baselines" / "logs" / "evaluation" / "plan6_0625plan6_10_episode-3k",
    ROOT / "baselines" / "logs" / "evaluation" / "plan6_0625plan6_20_episode-3k",

]
DEFAULT_OUT_DIR = ROOT / "baselines" / "logs" / "evaluation" / "all-metrics" / "plan6_10-20_episode-3k" 

VTU_NAME_RE = re.compile(
    r"^(?P<model>.+)_(?P<env>Env\d+)_run(?P<run>\d+)_(?P<deterministic>[TF])\.vtu$"
)
EPS = 1e-12


RUN_COLUMNS = [
    "eval_dir",
    "plan",
    "model",
    "env",

    "run",
    "domain_name",
    "completed",
    "vtu_exists",
    "recorded_n_elements",
    "quad_count",
    "has_non_quad_cells",
    "non_quad_cell_count",
    "singularity_count",
    "element_quality_eta_mean",
    "element_quality_eta_min",
    "min_angle_deviation_mean",
    "min_angle_deviation_max",
    "max_angle_deviation_mean",
    "max_angle_deviation_max",
    "scaled_jacobian_mean",
    "scaled_jacobian_min",
    "stretch_mean",
    "stretch_min",
    "taper_mean",
    "taper_max",
    "aspect_ratio_mean",
    "aspect_ratio_max",
]

METRIC_COLUMNS = [
    "recorded_n_elements",
    "quad_count",
    "has_non_quad_cells",
    "non_quad_cell_count",
    "singularity_count",
    "element_quality_eta_mean",
    "element_quality_eta_min",
    "min_angle_deviation_mean",
    "min_angle_deviation_max",
    "max_angle_deviation_mean",
    "max_angle_deviation_max",
    "scaled_jacobian_mean",
    "scaled_jacobian_min",
    "stretch_mean",
    "stretch_min",
    "taper_mean",
    "taper_max",
    "aspect_ratio_mean",
    "aspect_ratio_max",
]


def _load_meshio():
    try:
        import meshio
    except ImportError as exc:
        raise SystemExit("Missing meshio. Install it with: pip install meshio") from exc
    return meshio


def _safe_div(a, b, default=np.nan):
    return default if abs(b) < EPS else a / b


def _nan_stats(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return np.nan, np.nan, np.nan, np.nan
    return (
        float(np.nanmean(arr)),
        float(np.nanstd(arr)),
        float(np.nanmin(arr)),
        float(np.nanmax(arr)),
    )


def _angle_deg(a, b, c):
    v1 = a[:2] - b[:2]
    v2 = c[:2] - b[:2]
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < EPS or n2 < EPS:
        return np.nan
    cos_value = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_value))


def _quad_angles(points):
    return np.asarray(
        [
            _angle_deg(points[(i - 1) % 4], points[i], points[(i + 1) % 4])
            for i in range(4)
        ],
        dtype=float,
    )


def _edge_lengths(points):
    return np.asarray(
        [
            np.linalg.norm(points[(i + 1) % 4, :2] - points[i, :2])
            for i in range(4)
        ],
        dtype=float,
    )


def _cross2d(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _scaled_jacobian(points):
    corner_values = []
    for i in range(4):
        prev_vec = points[(i - 1) % 4, :2] - points[i, :2]
        next_vec = points[(i + 1) % 4, :2] - points[i, :2]
        denom = np.linalg.norm(prev_vec) * np.linalg.norm(next_vec)
        corner_values.append(_safe_div(abs(_cross2d(prev_vec, next_vec)), denom))
    return float(np.nanmin(corner_values))


def _stretch(points, edges):
    diag1 = np.linalg.norm(points[2, :2] - points[0, :2])
    diag2 = np.linalg.norm(points[3, :2] - points[1, :2])
    max_diag = max(diag1, diag2)
    return float(np.clip(_safe_div(math.sqrt(2.0) * np.nanmin(edges), max_diag), 0.0, 1.0))


def _taper(points):
    edge_vecs = [
        points[(i + 1) % 4, :2] - points[i, :2]
        for i in range(4)
    ]
    opposite_02 = _safe_div(
        np.linalg.norm(edge_vecs[0] + edge_vecs[2]),
        np.linalg.norm(edge_vecs[0]) + np.linalg.norm(edge_vecs[2]),
    )
    opposite_13 = _safe_div(
        np.linalg.norm(edge_vecs[1] + edge_vecs[3]),
        np.linalg.norm(edge_vecs[1]) + np.linalg.norm(edge_vecs[3]),
    )
    return float(np.nanmax([opposite_02, opposite_13]))


def _element_quality_eta(edges, angles, scaled_jacobian):
    edge_score = _safe_div(float(np.nanmin(edges)), float(np.nanmax(edges)))
    angle_score = np.nanmin(np.minimum(angles, 180.0 - angles)) / 90.0
    return float(np.clip(edge_score * angle_score * scaled_jacobian, 0.0, 1.0))


def _iter_quad_cells(mesh):
    for cell_block in mesh.cells:
        if cell_block.type in ("quad", "quad4"):
            for cell in cell_block.data:
                if len(cell) == 4:
                    yield np.asarray(cell, dtype=int)


def _non_quad_cell_count(mesh):
    non_quad_surface_types = {
        "triangle",
        "triangle6",
        "quad8",
        "quad9",
        "polygon",
    }
    count = 0
    for cell_block in mesh.cells:
        if cell_block.type in non_quad_surface_types:
            count += len(cell_block.data)
    return count


def _singularity_count(quads):
    incident_cells = {}
    edge_use = {}
    for quad in quads:
        for vid in quad:
            vid = int(vid)
            incident_cells[vid] = incident_cells.get(vid, 0) + 1
        for i in range(4):
            edge = tuple(sorted((int(quad[i]), int(quad[(i + 1) % 4]))))
            edge_use[edge] = edge_use.get(edge, 0) + 1

    boundary_vertices = set()
    for (a, b), count in edge_use.items():
        if count == 1:
            boundary_vertices.add(a)
            boundary_vertices.add(b)

    count = 0
    for vid, valence in incident_cells.items():
        if vid not in boundary_vertices and valence != 4:
            count += 1
    return count


def compute_vtu_metrics(vtu_path):
    meshio = _load_meshio()
    mesh = meshio.read(vtu_path)
    points = np.asarray(mesh.points, dtype=float)
    quads = list(_iter_quad_cells(mesh))
    non_quad_count = _non_quad_cell_count(mesh)
    non_quad_metrics = {
        "has_non_quad_cells": bool(non_quad_count > 0),
        "non_quad_cell_count": int(non_quad_count),
    }
    if not quads:
        return {"vtu_exists": True, "quad_count": 0, **non_quad_metrics}

    eta_values = []
    min_angle_devs = []
    max_angle_devs = []
    scaled_jacobians = []
    stretches = []
    tapers = []
    aspect_ratios = []

    for quad in quads:
        q_points = points[quad]
        edges = _edge_lengths(q_points)
        angles = _quad_angles(q_points)
        scaled_j = _scaled_jacobian(q_points)

        eta_values.append(_element_quality_eta(edges, angles, scaled_j))
        min_angle_devs.append(abs(float(np.nanmin(angles)) - 90.0))
        max_angle_devs.append(abs(float(np.nanmax(angles)) - 90.0))
        scaled_jacobians.append(scaled_j)
        stretches.append(_stretch(q_points, edges))
        tapers.append(_taper(q_points))
        aspect_ratios.append(_safe_div(float(np.nanmax(edges)), float(np.nanmin(edges))))

    eta_mean, _, eta_min, _ = _nan_stats(eta_values)
    min_dev_mean, _, _, min_dev_max = _nan_stats(min_angle_devs)
    max_dev_mean, _, _, max_dev_max = _nan_stats(max_angle_devs)
    sj_mean, _, sj_min, _ = _nan_stats(scaled_jacobians)
    stretch_mean, _, stretch_min, _ = _nan_stats(stretches)
    taper_mean, _, _, taper_max = _nan_stats(tapers)
    aspect_mean, _, _, aspect_max = _nan_stats(aspect_ratios)

    return {
        "vtu_exists": True,
        "quad_count": int(len(quads)),
        **non_quad_metrics,
        "singularity_count": int(_singularity_count(quads)),
        "element_quality_eta_mean": eta_mean,
        "element_quality_eta_min": eta_min,
        "min_angle_deviation_mean": min_dev_mean,
        "min_angle_deviation_max": min_dev_max,
        "max_angle_deviation_mean": max_dev_mean,
        "max_angle_deviation_max": max_dev_max,
        "scaled_jacobian_mean": sj_mean,
        "scaled_jacobian_min": sj_min,
        "stretch_mean": stretch_mean,
        "stretch_min": stretch_min,
        "taper_mean": taper_mean,
        "taper_max": taper_max,
        "aspect_ratio_mean": aspect_mean,
        "aspect_ratio_max": aspect_max,
    }


def load_recorded_runs(eval_dir):
    stat_file = eval_dir / "evaluation_repli_all_domains.txt"
    records = {}
    if not stat_file.exists():
        return records

    with stat_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    plan = data.get("plan", eval_dir.name)
    algo_block = data.get("sac", {})
    for model_name, env_block in algo_block.items():
        if not isinstance(env_block, dict):
            continue
        for env_name, item in env_block.items():
            if not isinstance(item, dict) or "completed" not in item:
                continue
            completed = item.get("completed", [])
            n_elements = item.get("n_elements", [])
            for run_id, is_completed in enumerate(completed):
                key = (model_name, env_name, run_id)
                records[key] = {
                    "eval_dir": eval_dir.name,
                    "plan": plan,
                    "model": model_name,
                    "env": env_name,
                    "run": run_id,
                    "domain_name": item.get("domain_name", ""),
                    "domain_path": item.get("domain_path", ""),
                    "completed": bool(is_completed),
                    "recorded_n_elements": (
                        n_elements[run_id] if run_id < len(n_elements) else np.nan
                    ),
                    "deterministic": "",
                    "vtu_file": "",
                    "vtu_exists": False,
                }
    return records


def collect_run_rows(eval_dirs):
    rows = []
    for eval_dir in eval_dirs:
        records = load_recorded_runs(eval_dir)

        for row in records.values():
            rows.append(row)

        row_index = {
            (row["eval_dir"], row["model"], row["env"], int(row["run"])): idx
            for idx, row in enumerate(rows)
            if row["eval_dir"] == eval_dir.name
        }

        for vtu_path in sorted(eval_dir.glob("*.vtu")):
            match = VTU_NAME_RE.match(vtu_path.name)
            if not match:
                continue
            model = match.group("model")
            env = match.group("env")
            run = int(match.group("run"))
            key = (eval_dir.name, model, env, run)
            metrics = compute_vtu_metrics(vtu_path)
            update = {
                "deterministic": match.group("deterministic"),
                "vtu_file": str(vtu_path),
                **metrics,
            }
            if key in row_index:
                rows[row_index[key]].update(update)
            else:
                rows.append(
                    {
                        "eval_dir": eval_dir.name,
                        "plan": eval_dir.name,
                        "model": model,
                        "env": env,
                        "run": run,
                        "domain_name": "",
                        "domain_path": "",
                        "completed": True,
                        "recorded_n_elements": np.nan,
                        **update,
                    }
                )

    return pd.DataFrame(rows)


def build_summary(run_df, group_cols):
    rows = []
    for keys, grp in run_df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        total_runs = int(len(grp))
        success_runs = int(grp["completed"].fillna(False).astype(bool).sum())
        row.update(
            {
                "success_runs": success_runs,
                "total_runs": total_runs,
                "success_rate": success_runs / total_runs if total_runs else np.nan,
                "vtu_saved_runs": int(grp["vtu_exists"].fillna(False).astype(bool).sum()),
            }
        )
        for col in METRIC_COLUMNS:
            if col not in grp.columns:
                continue
            values = pd.to_numeric(grp[col], errors="coerce")
            row[f"{col}_mean"] = values.mean()
            row[f"{col}_std"] = values.std()
            row[f"{col}_min"] = values.min()
            row[f"{col}_max"] = values.max()
        rows.append(row)
    return pd.DataFrame(rows)


def _existing_columns(df, columns):
    return [col for col in columns if col in df.columns]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize success rate and quad mesh quality metrics for evaluation logs."
    )
    parser.add_argument(
        "--eval-dirs",
        nargs="*",
        type=Path,
        default=DEFAULT_EVAL_DIRS,
        help="Evaluation directories. Defaults to original_0117train1_10 and plan1_0518train2_10.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory to save CSV tables.",
    )
    parser.add_argument(
        "--prefix",
        default="metrics",
        help="Output file prefix.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    eval_dirs = [p if p.is_absolute() else ROOT / p for p in args.eval_dirs]
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir

    run_df = collect_run_rows(eval_dirs)
    domain_summary_df = build_summary(
        run_df, ["eval_dir", "plan", "model", "env", "domain_name"]
    ).sort_values(["eval_dir", "model", "env"])
    model_summary_df = build_summary(
        run_df, ["eval_dir", "plan", "model"]
    ).sort_values(["eval_dir", "model"])

    out_dir.mkdir(parents=True, exist_ok=True)
    run_table = out_dir / f"{args.prefix}_runs.csv"
    domain_table = out_dir / f"{args.prefix}_domain_summary.csv"
    model_table = out_dir / f"{args.prefix}_model_summary.csv"
    run_df.to_csv(run_table, index=False, encoding="utf-8-sig")
    model_summary_df.to_csv(model_table, index=False, encoding="utf-8-sig")

    model_show_cols = _existing_columns(
        model_summary_df,
        [
            "eval_dir",
            "model",
            "success_runs",
            "total_runs",
            "success_rate",
            "vtu_saved_runs",
            "has_non_quad_cells_mean",
            "non_quad_cell_count_mean",
            "singularity_count_mean",
            "element_quality_eta_mean_mean",
            "element_quality_eta_min_mean",
            "min_angle_deviation_mean_mean",
            "max_angle_deviation_mean_mean",
            "scaled_jacobian_mean_mean",
            "scaled_jacobian_min_mean",
            "stretch_mean_mean",
            "taper_mean_mean",
            "aspect_ratio_mean_mean",
        ],
    )
    domain_show_cols = _existing_columns(
        domain_summary_df,
        [
            "eval_dir",
            "plan",
            "model",
            "env",
            "domain_name",
            "success_rate",
            "quad_count_mean",
            "has_non_quad_cells_mean",
            "non_quad_cell_count_mean",
            "singularity_count_mean",
            "singularity_count_std",
            "element_quality_eta_mean_mean",
            "min_angle_deviation_mean_mean",
            "max_angle_deviation_mean_mean",
            "scaled_jacobian_mean_mean",
            "stretch_mean_mean",
            "taper_mean_mean",
            "taper_max_mean",
            "aspect_ratio_mean_mean",
            "aspect_ratio_max_mean",
        ],
    )
    domain_summary_df[domain_show_cols].to_csv(
        domain_table, index=False, encoding="utf-8-sig"
    )

    print("\n=== Model summary ===")
    print(model_summary_df[model_show_cols].to_string(index=False))
    print("\n=== Domain summary ===")
    print(domain_summary_df[domain_show_cols].to_string(index=False))
    print(f"\nSaved per-run table: {run_table}")
    print(f"Saved per-domain summary: {domain_table}")
    print(f"Saved model summary: {model_table}")


if __name__ == "__main__":
    main()
