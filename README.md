# MRRL-Mesh: Reinforcement Learning-Based Quadrilateral Mesh Generation

## 1. Project Structure

```text
MRRL-Mesh/
├── config                         # Configuration for project, log, and domain paths
├── requirements.txt               # Python dependencies
├── general/                       # Core geometry, boundary, mesh, and data-processing code
├── ui/domains/                    # Domain JSON files used for training and evaluation
├── rl/baselines/
│   ├── RL_Mesh.py                 # Main training entry point for SAC and the risk model
│   ├── boundary_env.py            # RL environment, including reward, state, and action definitions
│   ├── meshability_risk.py        # Risk model, training callback, and risk-informed action selection
│   └── testbed.py                 # Main evaluation entry point for repeated tests across models and domains
└── baselines/logs/                # Models, evaluation results, and TensorBoard logs
```

Run all commands from the project root directory. The examples below use `F:/Project/MRRL-Mesh` as the project root. Replace this path with the actual location of the repository on your machine.

## 2. Environmental Setup

Because this project relies on several older dependency versions, using a dedicated Conda environment with Python 3.10 is recommended to avoid conflicts with other projects.

```powershell
conda create -n mrrlmesh python=3.10 -y
conda activate mrrlmesh
cd F:/Project/MRRL-Mesh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

After installation, verify the core dependencies:

```powershell
python -c "import torch, stable_baselines3, meshio; print('PyTorch:', torch.__version__); print('SB3:', stable_baselines3.__version__)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

The training script selects the compute device automatically. It uses `cuda:0` when CUDA is available and falls back to the CPU otherwise. GPU support depends on the compatibility of your graphics driver, CUDA installation, and PyTorch version.

## 3. Project Path Configuration

Before training, open the `config` file in the project root and update at least the following two absolute paths:

```ini
[default]
base_path: F:/Project/MRRL-Mesh

[domains]
domain_path: F:/Project/MRRL-Mesh/ui/domains
```

Other log paths are constructed automatically from `base_path` and usually do not need to be changed individually. The entries under `[domains]` allow the training script to select a domain, for example:

```ini
random1_1: %(domain_path)s/random1_1.json
random2_2: %(domain_path)s/random2_2.json
boundary15: %(domain_path)s/boundary15.json
```

Make sure that the JSON file associated with the selected configuration key exists in `ui/domains/`. The current repository uses `random1_1.json` for training.

## 4. Model Training

### 4.1 Configure the Training Parameters

The main training file is `rl/baselines/RL_Mesh.py`.

Use a different `VERSION` for each experiment to prevent new results from being written to an existing experiment directory. To switch the training domain, reference another key from the `config` file, for example:

```python
DOMAIN_PATH = config["domains"]["boundary15"]
```

The risk model is configured through `MeshabilityRiskCallback(...)` during training and is saved as `meshability_risk.pt`.

The value of `horizon` is stored in `meshability_risk.pt`. Changing this value alters the definition of the training labels. Therefore, the risk model must be retrained after modifying `horizon`; changing it only during evaluation is invalid.

### 4.2 Start Training

```powershell
conda activate mrrlmesh
cd F:/Project/MRRL-Mesh
python rl/baselines/RL_Mesh.py
```

Each training run produces both an SAC policy and a meshability risk model. For example, when `VERSION = "MRRL"`, the primary outputs are:

```text
baselines/logs/
├── sac_mesh/MRRL/T1/
│   ├── best_model.zip             # SAC model with the highest mean evaluation return
│   ├── mesh.zip                   # SAC model saved at the end of training
│   ├── meshability_risk.pt        # Risk model trained alongside the SAC policy
│   └── evaluations.npz            # Periodic evaluation data
└── sac_tensorboard/MRRL/SAC_1/
    └── events.out.tfevents.*      # TensorBoard logs
```

The training script evaluates the policy every `5,000` steps using `5` episodes per evaluation. The model with the highest mean evaluation return is saved as `best_model.zip`.

## 5. Training Logs

Launch TensorBoard from the project root:

```powershell
conda activate meshmrrl
cd F:/Project/MRRL-Mesh
tensorboard --logdir baselines/logs/sac_tensorboard --port 6006
```

Open <http://localhost:6006/> in a browser to inspect metrics such as return, loss, and episode length.

## 6. Testing and Evaluation

### 6.1 Configure the Models and Domains

The evaluation entry point is `rl/baselines/testbed.py`. This file currently contains absolute paths from the original development machine. Update the following variables before running it for the first time:

| Variable | Description |
| --- | --- |
| `OUTPUT_TAG` | Name of the evaluation run and its output directory |
| `TIMES` | Number of repeated evaluations for each model-domain pair |
| `MODEL_PATHS` | Paths to one or more SAC models |
| `RISK_MODEL_PATH` | Path to the `meshability_risk.pt` model |
| `DOMAIN_PATHS` | Paths to one or more domain JSON files |

Constructing paths relative to the repository root is recommended because it prevents machine-specific absolute paths from being committed to the codebase. For example, use the following configuration to evaluate the `MRRL` experiment trained in the previous step:

```python
OUTPUT_TAG = "MRRL"
TIMES = 10

RUN_DIR = REPO_ROOT / "baselines" / "logs" / "sac_mesh" / "MRRL" / "T1"
MODEL_PATHS = [
    str(RUN_DIR / "best_model"),
]
RISK_MODEL_PATH = RUN_DIR / "meshability_risk.pt"
DOMAIN_PATHS = [
    str(REPO_ROOT / "ui" / "domains" / "random1_1.json"),
    str(REPO_ROOT / "ui" / "domains" / "boundary15.json"),
]

OUTPUT_DIR = REPO_ROOT / "baselines" / "logs" / "evaluation" / OUTPUT_TAG
```

### 6.2 Run the Evaluation

```powershell
conda activate mrrlmesh
cd F:/Project/MRRL-Mesh
python rl/baselines/testbed.py
```

The default entry point uses:

```python
replication_evaluation(
    is_render=False,
    deterministic=False,
    save_mesh=True,
)
```

- `is_render=False`: Disables step-by-step rendering and is recommended for batch evaluation. When enabled, the script also waits 10 seconds after each step.
- `save_mesh=True`: Saves mesh images and mesh files for successfully completed episodes.
- The current risk-informed selector samples stochastic actions from the SAC policy. At present, `deterministic` only controls the `T/F` label used in output filenames.

### 6.3 Evaluation Outputs

For `OUTPUT_TAG = "MRRL"`, the results are saved to:

```text
baselines/logs/evaluation/MRRL/
├── evaluation_repli_all_domains.txt    # Aggregated results in JSON format
├── *_smoothed.png                      # Smoothed mesh visualizations
├── *.png                               # Original mesh visualizations
├── *.inp                               # Meshes in Abaqus input format
└── *.vtu                               # Meshes in VTU format
```

The summary file records the completion status, number of generated elements, mean selected risk, and number of successful runs for every model-domain pair. PNG, INP, and VTU files are generated only when an episode is completed successfully and `save_mesh=True`.

## 7. Example Results

The following results were generated using `MRRL/T1/best_model`.

<table>
  <tr>
    <td align="center">
      <a href="asset/Env0_run5_F_smoothed.png">
        <img src="asset/Env0_run5_F_smoothed.png" width="280" alt="random1_1">
      </a><br>
      <sub><code>Env0</code></sub>
    </td>
    <td align="center">
      <a href="asset/Env5_run8_F_smoothed.png">
        <img src="asset/Env5_run8_F_smoothed.png" width="280" alt="dolphine2">
      </a><br>
      <sub><code>Env4</code></sub>
    </td>
    <td align="center">
      <a href="asset/Env6_run6_F_smoothed.png">
        <img src="asset/Env6_run6_F_smoothed.png" width="280" alt="dolphine0">
      </a><br>
      <sub><code>Env5</code></sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="asset/Env9_run9_F_smoothed.png">
        <img src="asset/Env9_run9_F_smoothed.png" width="280" alt="boundary13">
      </a><br>
      <sub><code>Env8</code></sub>
    </td>
    <td align="center">
      <a href="asset/Env10_run0_F_smoothed.png">
        <img src="asset/Env10_run0_F_smoothed.png" width="280" alt="test3">
      </a><br>
      <sub><code>Env9</code></sub>
    </td>
    <td align="center">
      <a href="asset/Env11_run3_F_smoothed.png">
        <img src="asset/Env11_run3_F_smoothed.png" width="280" alt="boundary_fly_r2">
      </a><br>
      <sub><code>Env10</code></sub>
    </td>
  </tr>
</table>

## 8. Recommended Workflow

```text
Create a Conda environment
    ↓
Install the dependencies from requirements.txt
    ↓
Update the project and domain paths in config
    ↓
Run RL_Mesh.py to train the SAC policy and risk model
    ↓
Inspect the training curves in TensorBoard
    ↓
Run testbed.py and inspect the aggregated metrics and exported mesh files
```
