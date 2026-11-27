"""Risk-aware evaluation testbed for plan4.

Run from the repo root, for example:
    python backup_before_state_upgrade_20260518_202855/plan4/testbed.py

This file loads this plan folder's boundary_env.py, so the model observation
space matches the selected plan even when rl/boundary_env.py is currently set
to another plan.
"""
from pathlib import Path
import importlib.util
import json
import sys
import time

import meshio
import numpy as np
from stable_baselines3 import SAC

PLAN_NAME = "plan4-3k"
PLAN_DIR = Path(__file__).resolve().parent
REPO_ROOT = PLAN_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PLAN_DIR) not in sys.path:
    sys.path.insert(0, str(PLAN_DIR))

from meshability_risk import MeshabilityRiskHead, RiskAwareActionSelector


def load_plan_boundary_env():
    spec = importlib.util.spec_from_file_location(
        f"{PLAN_NAME}_boundary_env",
        PLAN_DIR / "boundary_env.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BoudaryEnv, module.read_polygon


def load_plan_policy_module(module_name):
    """Expose archived custom feature extractor module under its training import path."""
    module_path = PLAN_DIR / f"{module_name}.py"
    if not module_path.exists():
        return
    qualified_name = f"rl.baselines.{module_name}"
    spec = importlib.util.spec_from_file_location(qualified_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified_name] = module
    spec.loader.exec_module(module)


BoudaryEnv, read_polygon = load_plan_boundary_env()

OUTPUT_TAG = "mrrl-mesh"
TIMES = 10
MODEL_PATHS = [
    r"F:/Project/MRRL-Mesh/baselines/logs/sac_mesh/MRRL/T1/best_model",
]
RISK_MODEL_PATH = (
    REPO_ROOT
    / "baselines/logs/sac_mesh/MRRL/T1/meshability_risk.pt"
)
DOMAIN_PATHS = [
    r"F:/Project/MRRL-Mesh/ui/domains/random2_2.json",#env0    
    r"F:/Project/MRRL-Mesh/ui/domains/boundary15.json",#env1
    r"F:/Project/MRRL-Mesh/ui/domains/random1_1.json",#env2
    r"F:/Project/MRRL-Mesh/ui/domains/boundary7.json",#env3
    r"F:/Project/MRRL-Mesh/ui/domains/dolphine3.json",#env4
    r"F:/Project/MRRL-Mesh/ui/domains/dolphine2.json",#env5
    r"F:/Project/MRRL-Mesh/ui/domains/dolphine0.json",#env6
    r"F:/Project/MRRL-Mesh/ui/domains/easy1_1.json",#env7
    r"F:/Project/MRRL-Mesh/ui/domains/problem.json",#env8
    r"F:/Project/MRRL-Mesh/ui/domains/boundary13.json",#env9
    r"F:/Project/MRRL-Mesh/ui/domains/test3.json",#env10
    r"F:/Project/MRRL-Mesh/ui/domains/boundary_fly_r2.json",#env11
]
OUTPUT_DIR = REPO_ROOT / "baselines" / "logs" / "evaluation" / OUTPUT_TAG


def save_meshes_to_vtu(meshes, boundary_vertices, filename):
    all_vertices = []
    vertex_map = {}
    for vertex in boundary_vertices:
        vertex_map[id(vertex)] = len(all_vertices)
        all_vertices.append([vertex.x, vertex.y, 0.0])

    cells = []
    for mesh in meshes:
        for vertex in mesh.vertices:
            if id(vertex) not in vertex_map:
                vertex_map[id(vertex)] = len(all_vertices)
                all_vertices.append([vertex.x, vertex.y, 0.0])
        cells.append([vertex_map[id(vertex)] for vertex in mesh.vertices])

    meshio.Mesh(np.asarray(all_vertices), {"quad": np.asarray(cells)}).write(filename)


def model_name_from_path(model_path, fallback):
    parts = model_path.replace("\\", "/").rstrip("/").split("/")
    return "_".join(parts[-3:]) if len(parts) >= 3 else fallback


def replication_evaluation(is_render=False, deterministic=False, save_mesh=True):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    random_flag = "T" if deterministic else "F"
    results = {"plan": PLAN_NAME, "sac": {}}
    risk_head, risk_horizon = MeshabilityRiskHead.load(
        RISK_MODEL_PATH,
        device="cpu",
    )
    results["risk_horizon"] = risk_horizon

    for model_index, model_path in enumerate(MODEL_PATHS):
        model_name = model_name_from_path(model_path, f"model_{model_index}")
        results["sac"][model_name] = {}

        for domain_index, domain_path in enumerate(DOMAIN_PATHS):
            env_label = f"Env{domain_index}"
            domain_name = Path(domain_path).stem
            env = BoudaryEnv(read_polygon(domain_path), experiment_version=OUTPUT_TAG, env_name=domain_index)
            model = SAC.load(model_path, env=env)
            selector = RiskAwareActionSelector(
                model=model,
                risk_head=risk_head,
                env=env,
                candidate_count=16,
                risk_threshold=0.5,
                risk_weight=0.5,
                geometry_weight=0.1,
            )
            domain_result = {
                "domain_name": domain_name,
                "domain_path": domain_path,
                "completed": [],
                "n_elements": [],
                "mean_selected_risk": [],
                "n_complete": 0,
            }
            results["sac"][model_name][env_label] = domain_result
            print(f"\\nTesting {PLAN_NAME} / {model_name} / {env_label} ({domain_name})")

            for run_index in range(TIMES):
                print(f"Run {run_index + 1}/{TIMES}")
                obs = env.reset()
                selected_risks = []
                while True:
                    action, diagnostics = selector.select(obs)
                    selected_risks.append(diagnostics["risk"])
                    obs, reward, done, info = env.step(action)
                    if is_render:
                        env.render()
                        time.sleep(10)
                    if done:
                        break

                is_complete = bool(info["is_complete"])
                domain_result["completed"].append(is_complete)
                domain_result["n_elements"].append(len(env.generated_meshes))
                domain_result["mean_selected_risk"].append(
                    float(np.mean(selected_risks)) if selected_risks else 0.0
                )
                domain_result["n_complete"] += int(is_complete)

                if save_mesh and is_complete:
                    output_prefix = OUTPUT_DIR / f"{model_name}_{env_label}_run{run_index}_{random_flag}"
                    env.save_meshes(
                        f"{output_prefix}.png",
                        meshes=env.generated_meshes,
                        quality=False,
                        type=4,
                        indexing=False,
                        style="k-",
                    )
                    env.smooth(env.boundary.vertices)
                    env.save_meshes(
                        f"{output_prefix}_smoothed.png",
                        meshes=env.generated_meshes,
                        indexing=False,
                        style="k-",
                    )
                    env.write_generated_elements_2_file(f"{output_prefix}.inp")
                    save_meshes_to_vtu(env.generated_meshes, env.boundary.vertices, f"{output_prefix}.vtu")
                env.close()

    with open(OUTPUT_DIR / "evaluation_repli_all_domains.txt", "w", encoding="utf-8") as outfile:
        json.dump(results, outfile, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    replication_evaluation(is_render=False, deterministic=False, save_mesh=True)
