# DeepCORO_CLIP

DeepCORO_CLIP is a multi-view foundation model for coronary angiography video-text analysis. It uses video-text contrastive learning to learn study-level representations from coronary angiography videos and associated reports, with downstream support for diagnostic, prognostic, and disease progression tasks.

## 📘 Paper

- **Title:** DeepCORO-CLIP: A Multi-View Foundation Model for Comprehensive Coronary Angiography Video-Text Analysis and External Validation
- **arXiv:** https://arxiv.org/abs/2603.17675
- **DOI:** https://doi.org/10.48550/arXiv.2603.17675
- **Submitted:** March 18, 2026

### Highlights From the Paper

- Trained with video-text contrastive learning on **203,808 angiography videos** from **28,117 patients** across **32,473 studies** at the Montreal Heart Institute.
- Externally validated on **4,249 studies** from the University of California, San Francisco.
- Uses **multi-view aggregation with attention-based pooling** for study-level assessment across multiple angiographic projections.
- Reported **AUROC 0.888** for significant stenosis detection internally and **0.89** on external validation.
- Reported **13.6% mean absolute error** against core-lab quantitative coronary angiography for stenosis estimation, compared with **19.0%** for clinical reports.
- Also reports strong performance for **chronic total occlusion**, **intracoronary thrombus**, and **coronary calcification** detection.
- Transfer learning results in the paper include **one-year MACE prediction** with **AUROC 0.79** and **left ventricular ejection fraction estimation** with **7.3% mean absolute error**.
- The paper reports a mean deployment inference time of **4.2 seconds**.

## 🚀 Features

- **Contrastive Learning**: Train on video-report pairs using CLIP-style contrastive learning
  - Single video mode: Process one video per study
  - Multi-video mode: Process multiple videos per study with aggregation
- **Linear Probing**: Fine-tune the model for specific tasks using linear probing
- **Multi-GPU Training**: Support for distributed training across multiple GPUs
- **Hyperparameter Optimization**: Built-in support for Weights & Biases sweeps
- **Automatic Mixed Precision**: Optimized training with AMP
- **Distributed Data Parallel**: Efficient multi-GPU training
- **Patch- vs. Video-level Reasoning**: Expose *all* patch tokens, a single
  token per video, or a single token per study with two simple flags
  (`aggregate` and `per_video_pool`) in the `VideoEncoder`.

## Hugging Face inference weights

The download helper uses the Hub SDK cache metadata to resume interrupted
transfers, including when the destination directory already exists. Online
downloads verify all selected files against Hub metadata and record a completion
manifest; offline reuse checks the recorded files and sizes. Official
stenosis and MACE model downloads default to verified commit revisions in
`utils/huggingface_wrapper.py`; pass `revision=` to `get_model` or `--revision`
to the CLI to select another release. Authentication uses the existing API key
file when present, or `HF_TOKEN` / the SDK login when it is absent.

```bash
python -m utils.download_pretrained_weights --models stenosis
# Direct snapshot workflow: populate this location before offline reuse.
python -m utils.huggingface_wrapper heartwise/deepcoro_clip_stenosis \
  --local-dir ./pretrained_models
python -m utils.huggingface_wrapper heartwise/deepcoro_clip_stenosis \
  --local-dir ./pretrained_models --offline
```

For offline use, pre-download with the same helper, local directory and revision
before adding `--offline`. `HuggingFaceWrapper.get_model` also supports
`cache_dir`, `allow_patterns`, and `local_files_only`. Published repositories:
[stenosis](https://huggingface.co/heartwise/deepcoro_clip_stenosis) and
[MACE](https://huggingface.co/heartwise/deepcoro_clip_mace).

`HuggingFaceWrapper.upload_model(repo_id, local_dir)` uploads an explicitly
selected model folder in one commit and returns the SDK commit result. New
repositories default to private; upload failures propagate to the caller.

Retrieval inference requires one metadata row per text embedding and one input
identifier per video embedding. Invalid alignment or non-finite embeddings now
raise errors before predictions are written; input identities are preserved
when training metadata contains a column with the same name.

## Output labels and decision thresholds

The stenosis checkpoint returns, for each of 18 coronary segments, a percent stenosis estimate and probabilities of
significant stenosis, calcification, chronic total occlusion and thrombus. Significant stenosis means a report
stenosis of 70% or more (50% or more for the left main). The probabilities are not calibrated: use the per-output
thresholds, not 0.5. Definitions, thresholds and the sensitivity and specificity at each threshold are in
[docs/output_labels_and_thresholds.md](docs/output_labels_and_thresholds.md); the thresholds are also in
[`config/inference/zcb8cu0l_thresholds.json`](config/inference/zcb8cu0l_thresholds.json).

## 🛠️ Environment Setup

### Prerequisites

- **CUDA-capable GPU**
- **Python 3.11+**

### Steps

1. 📥 **Clone the Repository**:

   ```bash
   https://github.com/HeartWise-AI/DeepCORO_CLIP.git
   cd DeepCORO_CLIP
   ```

2. **Set up Virtual Environment**:

   ```bash
   pip install --require-hashes -r requirements-uv.txt
   uv sync --locked
   ```

   `requirements-uv.txt` pins uv by version and wheel hashes (shared with the `dockerfile`); bump both together.

3. **Activate Virtual Environment**:

   ```bash
   source .venv/bin/activate
   ```
   
4. **Install yq required to run scripts/run_sweep.sh**:

   ```bash
   wget https://github.com/mikefarah/yq/releases/download/v4.54.3/yq_linux_amd64 -O yq_linux_amd64 && \
   echo "129534601871538efe0ba4c5e62a34fb1d5f469bcb975c4fddeb467d82974973  yq_linux_amd64" | sha256sum -c - && \
   install -m 0755 yq_linux_amd64 /usr/bin/yq && \
   rm yq_linux_amd64
   ```

   The version and SHA-256 are pinned to match the `dockerfile`; do not install from the `releases/latest` URL.

5. **Log into Weights & Biases required for sweep**:

   ```bash
   wandb login
   ```

6. **Make sure you have FFMPEG 4.4.x is installed - required for sweep**:
   ```bash
   which ffmpeg
   conda remove ffmpeg # remove if /opt/conda/bin/ffmpeg exists
   sudo apt update
   sudo apt install ffmpeg
   sudo apt install libavcodec-extra
   ffmpeg -version
   ```

## 📄 Configuration Files

The project uses configuration files located in the `config/` directory:

### Base Configurations

1. **CLIP Training** (`config/clip/base_config.yaml`):
   - Training parameters (epochs, batch size, learning rate)
   - Model architecture settings
   - Data loading parameters
   - Optimization settings
   - Video mode settings (single/multi)
   - Video aggregation parameters

2. **Linear Probing** (`config/linear_probing/base_config.yaml`):
   - Task-specific parameters
   - Head structure configuration
   - Loss function settings
   - Backbone freezing options

3. **MACE transfer learning** (`config/linear_probing/MACE/`, `config/linear_probing/MACE/docker_base_config_mace.yaml`, `config/inference/mace_external_validation_inference.yaml`):
   - Training sweeps/base configs for one-year MACE heads
   - Docker and standalone inference configs for the released `heartwise/deepcoro_clip_mace` checkpoint

### Frame sampling

By default each video is sampled uniformly (`frames` frames spread over the clip, with the random `stride`). Set

```yaml
frame_sampling: peak   # default: uniform
peak_stride: 2         # default: 2
```

(or `--frame_sampling peak`) to take `frames` frames at `peak_stride` centred on the contrast peak: the frame with the highest smoothed per-frame dye score (`utils/contrast_peak.py`). With `frames: 16` and `peak_stride: 2` this is the `peak_s2` sampler DeepCORO-JEPA v9-v14 were trained with (identical frame indices); videos shorter than `peak_stride * frames` fall back to uniform sampling. Useful for cines with long lead-ins, where a fixed early window misses the opacified frames. The per-video peak can be precomputed into a parquet with `scripts/contrast_peak_frames.py` in DeepCORO_Pre_Processing.

### Study-level inputs (blood pressure, heart rate)

Linear probing can take study-level numbers next to the videos, for example baseline aortic pressure and heart rate for FFR / iFR:

```yaml
tabular_input_columns: [SYSTAO, DIASTAO, MEANAO, HEARTRATE]   # default: none (image only)
tabular_missing_indicator: true                               # default: true
```

- The columns are read from `data_filename`. With `multi_video`, a study uses the first non-missing value across its rows.
- Values are z-scored with train-split mean and std, which are saved in the model checkpoint and reused for val, test and inference.
- A missing value becomes 0, plus a 0/1 missing flag per column, so studies without vitals are kept. Values are clipped to ±10 SD.
- The result is concatenated to the pooled video features before the heads. Without `tabular_input_columns` the model is unchanged.
- Use measurements taken before the pressure-wire reading (baseline). Pa or Pd recorded during the FFR / iFR measurement give the label away (FFR = Pd / Pa).

Example: [`config/linear_probing/DeepIFR/lad_ifr/lad_ifr_cls_token_bp_hr.yaml`](config/linear_probing/DeepIFR/lad_ifr/lad_ifr_cls_token_bp_hr.yaml), the LAD iFR setup of W&B run `yi7ynczr` ([`lad_ifr_cls_token_yi7ynczr.yaml`](config/linear_probing/DeepIFR/lad_ifr/lad_ifr_cls_token_yi7ynczr.yaml)) plus these four inputs.

### Sweep Configurations

1. **CLIP Training** (`config/clip/sweep_config_*.yaml`, `config/clip/sweep_siglip_output_dataset_*.yaml`):
   - Hyperparameter search space for CLIP training
   - Supports both single and multi-video training
   - `sweep_siglip_output_dataset_config.yaml` surfaces conservative learning rate,
     grad-clipping, and SigLIP weighting knobs for unstable SigLIP runs

2. **Linear Probing** (`config/linear_probing/sweep_config.yaml`):
   - Hyperparameter optimization for linear probing tasks
   - Task-specific parameter ranges

## 💻 Run Modes

### 1. Contrastive Learning (CLIP)

#### Train the model on video-report pairs using contrastive learning

Process multiple videos per study with aggregation:
```bash
# Single GPU training without logging results to wandb (see scripts/runner.sh)
bash scripts/runner.sh --base_config config/clip/base_config.yaml --selected_gpus 0 --use_wandb false --run_mode train

# Multi-GPU training with results logging on wandb (see scripts/runner.sh)
bash scripts/runner.sh --base_config config/clip/base_config.yaml --selected_gpus 0,1 --use_wandb true --run_mode train

# Multi-GPU hyperparameters fine-tuning - RunMode and UseWandb are forced to train and true respectively (see scripts/run_sweep.sh)
bash scripts/run_sweep.sh --base_config config/clip/base_config.yaml --sweep_config config/clip/sweep_config_single_video.yaml --selected_gpus 3 --count 5

# SigLIP output dataset stability sweep (tunes grad clipping, AMP, and SigLIP weighting)
bash scripts/run_sweep.sh --base_config config/clip/siglip_output_dataset_config.yaml --sweep_config config/clip/sweep_siglip_output_dataset_config.yaml --selected_gpus 0,1 --count 10
```

### Run validation
**Not supported**

#### Run inference
Process validation data from input CSV (rows where **Split == 'inference'**) - **working on single GPU only**
```bash
bash scripts/runner.sh --selected_gpus 0 --base_config config/clip/base_config.yaml --run_mode inference --use_wandb false
```

### Run test
**Not supported**

### 2. Linear Probing

Fine-tune the model for specific tasks using linear probing - couple of combination examples:

```bash
# Single GPU training without logging results to wandb (see script/runner.sh)
bash scripts/runner.sh --base_config config/linear_probing/base_config.yaml --selected_gpus 0 --use_wandb false --run_mode train

# Multi-GPU training with results logging on wandb (see script/runner.sh)
bash scripts/runner.sh --base_config config/linear_probing/base_config.yaml --selected_gpus 0,1 --use_wandb true --run_mode train

# Multi-GPU hyperparameters fine-tuning - RunMode and UseWandb are forced to train and true respectively (see scripts/run_sweep.sh)
bash scripts/run_sweep.sh --base_config config/linear_probing/base_config.yaml --sweep_config config/linear_probing/sweep_config.yaml --selected_gpus 0,1 --count 5

```

#### Run validation
Process validation data from input CSV (rows where **Split == 'val'**) and compute CI for each head
``` bash
bash scripts/runner.sh --use_wandb false --base_config config/linear_probing/stenosis/base_config_stenosis_2vue.yaml --run_mode val --selected_gpus 1,2,3
```

#### Run test 
Process validation data from input CSV (rows where **Split == 'test'**) and compute CI for each head
``` bash
bash scripts/runner.sh --use_wandb false --base_config config/linear_probing/stenosis/base_config_stenosis_2vue.yaml --run_mode test --selected_gpus 1,2,3
```

### Run inference
Process validation data from input CSV (rows where **Split == 'inference'**)
``` bash
bash scripts/runner.sh --use_wandb false --base_config config/linear_probing/stenosis/base_config_stenosis_2vue.yaml --run_mode inference --selected_gpus 1,2,3
```

### 3. MACE transfer learning (one-year outcome prediction)

The fine-tuned MACE model from the paper's transfer-learning experiments is released on the
Hugging Face Hub as [`heartwise/deepcoro_clip_mace`](https://huggingface.co/heartwise/deepcoro_clip_mace)
(gated, request access). It restores the full DeepCORO-CLIP encoder + multi-instance pooling +
9 binary heads (urgent revascularization, non-fatal MI, CV death, complete coronary occlusion,
composite MACE and four secondary components) and takes up to **3 videos per study**.

| | |
|---|---|
| Checkpoint | `11zt0zl5_20250723-162407/models/best_model_epoch_18.pt` (downloaded to `weights/deepcoro_clip_mace/` by `utils/download_pretrained_weights.py`) |
| Standalone config | [`config/inference/mace_external_validation_inference.yaml`](config/inference/mace_external_validation_inference.yaml) |
| Docker config | [`config/linear_probing/MACE/docker_base_config_mace.yaml`](config/linear_probing/MACE/docker_base_config_mace.yaml) |
| Training configs | [`config/linear_probing/MACE/`](config/linear_probing/MACE/) |

Run inference on an `α`-separated CSV (one row per video: `FileName`, `StudyInstanceUID`, `Split == 'inference'`;
label columns optional):

``` bash
bash scripts/runner.sh --use_wandb false --base_config config/inference/mace_external_validation_inference.yaml --run_mode inference --selected_gpus 0
```

Or from DICOMs with the Docker pipeline below, by pointing the DeepCORO stage at the MACE config:

``` bash
docker run ... -e DEEPCORO_BASE_CONFIG=config/linear_probing/MACE/docker_base_config_mace.yaml deepcoro_clip-docker python scripts/external_validation.py
```

The model card lists head-by-head AUROC on the 350-study manuscript test cohort
(urgent revascularization 0.82, non-fatal MI 0.78, complete coronary occlusion 0.81,
composite 0.78, all with 95% CIs) together with the provenance caveat: this checkpoint is not the
exact run behind manuscript Table 4, whose weights could not be recovered; that run's training and
inference configs ship alongside on the Hub. `dataset_mean`/`dataset_std` in the configs are the
training-set statistics and must not be recomputed on the external cohort.

## 🐳 Docker Setup
Optionally, you can build a Docker container to validate and run the inference pipeline. The current Docker workflow is centered on `scripts/external_validation.py`, which expects a regular comma-separated CSV input and will internally:

- convert DICOM cine files to AVI
- generate intermediate `α`-separated CSVs under `/app/tmp`
- run VasoVision preprocessing
- run DeepCORO linear-probing validation via `scripts/runner.sh`

Input CSV guidance:

- `DICOMPath` is required by `scripts/external_validation.py`
- for the full downstream DeepCORO validation step, the CSV must also contain the target columns expected by `config/linear_probing/stenosis/docker_base_config.yaml`
- use [scripts/preprocess_dataset_template.csv](scripts/preprocess_dataset_template.csv) as the input template for a custom dataset
- use [scripts/prepare_input_for_preprocess.py](scripts/prepare_input_for_preprocess.py) to normalize a custom CSV into the expected format

The container must be able to see the files referenced in `DICOMPath`. If your CSV contains absolute host paths, mount that host path into the container at the exact same container path.

### Build Docker Image

VasoVision and the selected DeepCORO-CLIP model weights are downloaded at build time using a Docker BuildKit secret. VasoVision is fetched at the commit pinned in `utils/download_vasovision.py` and the build fails if `vaso_vision.pt` does not match its recorded sha256; update both values together to adopt a new checkpoint. Place your `api_key.json` (containing `HUGGING_FACE_API_KEY`) in the project root, then explicitly select stenosis, MACE, or both with the required `DEEPCORO_MODELS` build argument:

``` bash
# Stenosis only
DOCKER_BUILDKIT=1 docker build \
  --build-arg DEEPCORO_MODELS=stenosis \
  --secret id=api_key,src=api_key.json \
  -t deepcoro_clip-stenosis .

# MACE only
DOCKER_BUILDKIT=1 docker build \
  --build-arg DEEPCORO_MODELS=mace \
  --secret id=api_key,src=api_key.json \
  -t deepcoro_clip-mace .

# Stenosis and MACE
DOCKER_BUILDKIT=1 docker build \
  --build-arg DEEPCORO_MODELS=stenosis,mace \
  --secret id=api_key,src=api_key.json \
  -t deepcoro_clip-all-models .

# CathEF (LVEF) and DeepRV, e.g. for VENTRIC-AI external validation
DOCKER_BUILDKIT=1 docker build \
  --build-arg DEEPCORO_MODELS=stenosis,cathef,deeprv \
  --secret id=api_key,src=api_key.json \
  -t deepcoro_clip-ventricai .
```

Supported model selectors:

| Selector | Hugging Face repo (private) | Downloaded to | Docker config (`DEEPCORO_BASE_CONFIG`) | Videos read |
|---|---|---|---|---|
| `stenosis` | `heartwise/deepcoro_clip_stenosis` | `weights/deepcoro_clip_generic/` | `config/linear_probing/stenosis/docker_base_config.yaml` | Left + Right Coronary |
| `mace` | `heartwise/deepcoro_clip_mace` | `weights/deepcoro_clip_mace/` | `config/linear_probing/MACE/docker_base_config_mace.yaml` | Left + Right Coronary |
| `cathef` | `heartwise/CathEF_CLIP` | `weights/CathEF_CLIP/` | `config/linear_probing/CathEF/docker_base_config_cathef.yaml` | Left Coronary only |
| `deeprv` | `heartwise/DeepRV_CLIP` | `weights/DeepRV_CLIP/` | `config/linear_probing/DeepRV/docker_base_config_deeprv.yaml` | Left + Right Coronary |

Each config's `vasovision_main_structures` key sets which coronary systems reach the model, after the diagnostic-phase selection (default: Left + Right Coronary). Run one model per container call, e.g. `-e DEEPCORO_BASE_CONFIG=config/linear_probing/CathEF/docker_base_config_cathef.yaml`. The build fails if `DEEPCORO_MODELS` is missing or invalid, or with a model-specific access error when the Hugging Face token cannot access a requested gated repository.

The API key is only used during the build and is **not** persisted in the final image.

Orion and HeartWise_StatPlots are checked out at the full commit hashes in the `ORION_COMMIT` and `HEARTWISE_STATPLOTS_COMMIT` build arguments of the `dockerfile` and used from `PYTHONPATH`; the build fails if the checkout does not match. Update those pins (after reviewing the upstream changes) and rebuild to pick up new versions. Their Python dependencies are not resolved at build time: they are locked in `uv.lock` under the `inference` dependency group, so a new dependency of either project must be added there (`uv add --group inference ...`).

Every Python package in the image is installed from a pinned version with a recorded hash (`requirements-uv.txt` for uv, `uv.lock` for everything else), and the build fails if a download does not match.

The image runs as the non-root user `deepcoro` (UID `10001` by default). Add `--build-arg APP_UID=$(id -u)` to the build command to use your host UID, so the container can write to the folders you mount.

### Run Docker
**Requirements:**
* Provide a comma-separated CSV with a `DICOMPath` column.
* If you want the full DeepCORO validation stage to run, include the task/label columns expected by `config/linear_probing/stenosis/docker_base_config.yaml`.
* Mount the host folder containing the DICOM files at the same absolute path used in `DICOMPath`.
* Set `EXTERNAL_VALIDATION_DATA_PATH` to the container path of your CSV.
* Mount a host folder to `/workspace/results` if you want to keep outputs after the container exits.
* Optionally mount a host folder to `/app/tmp` if you also want the converted AVI files and other temporary/intermediate artifacts.

Example:

``` bash
docker run --rm --gpus all --ipc=host \
  -e EXTERNAL_VALIDATION_DATA_PATH=/app/data/input.csv \
  -v /path/to/your/dicoms:/path/to/your/dicoms \
  -v /path/to/your/input.csv:/app/data/input.csv \
  -v /path/to/your/results:/workspace/results \
  -v /path/to/your/tmp:/app/tmp \
  deepcoro_clip-docker \
  python scripts/external_validation.py
```

**Outputs and intermediate files:**
   - temporary converted AVIs and intermediate CSVs are written under `/app/tmp` and are persisted to the host if you mount `/path/to/your/tmp:/app/tmp`
   - final results are written under the configured `output_folder` (default: `results/`, which maps to `/workspace/results` in the example above)
   - all pipeline CSV files are also copied into `/workspace/results/csv_artifacts/` for easier host-side access
   - typical CSV artifacts include:
     `tmp__df_preprocessed.csv` for the post-DICOM-conversion manifest,
     `tmp__df_vaso_info.csv` for VasoVision/Orion predictions,
     `tmp__df_preprocessed_filtered.csv` for the merged and filtered dataframe passed to DeepCORO,
     and `results__...prediction...csv` files for final VasoVision and DeepCORO predictions

**Notes:**
   - `scripts/external_validation.py` reads `EXTERNAL_VALIDATION_DATA_PATH` from the environment.
   - the downstream DeepCORO stage defaults to `inference` mode in the Docker workflow; set `DEEPCORO_RUN_MODE=auto` or `DEEPCORO_RUN_MODE=val` to validate. Validation stops with an error naming every target column from the model config that is missing or has empty cells; missing labels are never filled in
   - set `EXTERNAL_VALIDATION_SKIP_VASOVISION=true` to bypass VasoVision entirely and run DeepCORO on all converted videos without the diagnostic/contrast/main-structure filtering step
   - The script expects the input manifest to be comma-separated, not `α`-separated.
   - A `DICOMPath`-only CSV is enough for the DICOM-to-AVI and VasoVision stages, but not for the full DeepCORO validation stage unless the downstream config is adjusted.
   - `scripts/runner.sh` now uses the active virtual environment inside the container, so no `.venv` symlink workaround is needed.
   - `--ipc=host` is recommended for this inference pipeline because PyTorch video loading can exhaust Docker's default shared memory allocation. If you do not want to share the host IPC namespace, use a sufficiently large `--shm-size` instead.
   - if you use `--rm` without mounting `/workspace/results`, the generated result files are removed with the container.
   - it is better to create the host output folders yourself first, for example `mkdir -p /path/to/your/results /path/to/your/tmp`, to avoid Docker creating them as `root`.
   - the container runs as the non-root `deepcoro` user, so the mounted results and tmp folders must be writable by the image's `APP_UID` (build with `--build-arg APP_UID=$(id -u)` to get host-owned outputs).


## Model Architecture

### Video Encoder
- Multiscale Vision Transformer (mVIT) backbone
- Configurable number of heads and layers
- Support for pretrained weights
- Optional backbone freezing
- New flags for fine-grained control over the output:
  * `aggregate=True` (default) – returns **one** study-level vector `[B, D]`.
  * `aggregate=False, per_video_pool=True` – returns one token **per video**
    `[B, N, D]`, ready for MIL / linear probing heads.
  * `aggregate=False, per_video_pool=False` – returns **all patch tokens - ONLY Setting that preeservs all the tokens**
    `[B, N·L, D]` for the most detailed downstream reasoning.
    


Example (video-level MIL):

```python
from models.video_encoder import VideoEncoder
from models.multi_instance_linear_probing import MultiInstanceLinearProbing

encoder = VideoEncoder(
    backbone="mvit",
    aggregate=False,        # skip internal aggregator
    aggregate_videos_tokens=True,    # one token per video
)

probe = MultiInstanceLinearProbing(
    embedding_dim=encoder.embedding_dim,
    head_structure={"severity": 4},
    pooling_mode="attention",
)

video_batch = ...                  # [B, N, T, H, W, C]
feats = encoder(video_batch)       # [B, N, D]
logits = probe(feats)              # dict with head output
```

### Text Encoder
- BioMedBERT for medical text encoding
- Configurable freezing ratio
- Contrastive learning with video features

### Linear Probing Heads
- Task-specific classification heads
- Configurable dropout and architecture
- Support for multiple output classes per head

## Development Setup

We use pre-commit hooks to ensure code quality and consistency:

```bash
# Install pre-commit
uv pip install pre-commit
pre-commit install

# Run hooks manually
pre-commit run --all-files
```

### Performance Guidelines

#### Recommended Batch Sizes by GPU Memory

| GPU Memory | Recommended Batch Size | Command           |
| ---------- | ---------------------- | ----------------- |
| 8GB        | 4-8                    | `--batch-size 8`  |
| 12GB       | 8-16                   | `--batch-size 16` |
| 16GB       | 16-24                  | `--batch-size 24` |
| 24GB+      | 24-32                  | `--batch-size 32` |

#### Training Tips

1. **Batch Size Selection**:
   - Start with smaller batch sizes and increase if memory allows
   - Larger batch sizes generally allow faster training
   - Reduce if you get OOM errors

2. **Number of Workers**:
   - Rule of thumb: `num_workers = 4 * num_gpus`
   - Reduce if you get memory or file handle errors
   - Example: `--num-workers 2` for slower storage systems

3. **Learning Rate**:
   - Default (1e-4) works well for most cases
   - For larger batch sizes: `lr = 1e-4 * (batch_size/32)`
   - Example: `--lr 2e-4` for batch size 64

4. **Number of Epochs**:
   - Default (50) is good for most cases
   - Increase for better performance: `--epochs 100`
   - Decrease for quick experiments: `--epochs 10`

### Common Issues

1. **Out of Memory (OOM)**:
   - Reduce batch size
   - Use gradient accumulation
   - Force single GPU mode

2. **GPU Selection**:
   - Use `CUDA_VISIBLE_DEVICES` to select specific GPUs
   - Monitor GPU usage with `nvidia-smi`

3. **Training Speed**:
   - Multi-GPU isn't always faster due to overhead
   - Start with single GPU and scale up if needed

## Monitoring Training

1. **GPU Memory Usage**:
```bash
nvidia-smi -l 1  # Monitor GPU usage every second
```

2. **Training Progress**:
- Progress bar shows current epoch and batch
- Loss values are printed every 10 batches
- Checkpoints are saved every 5 epochs

3. **WandB Logging**:
- Training metrics are logged to Weights & Biases
- Includes loss, learning rate, batch size
- Access via WandB dashboard

## Project Structure

```
heartwise-ai-deepcoro_clip/
├── config/                        # Configuration files
│   ├── clip/                     # CLIP training configs
│   └── linear_probing/           # Linear probing configs
├── dataloaders/                  # Data loading modules
├── dataset_creation/             # How MHI dataset was built
├── docs/                         # Documentation on CLS-Token implementation
├── models/                       # Neural network models
├── projects/                     # Project implementations
├── runners/                      # Training runners
├── scripts/                      # Training scripts
├── utils/                        # Utility functions
└── tests/                        # Unit test pipeline
```

## 🤝 Contributing

Contributions to DeepCoro_CLIP repository are welcome! Please follow these steps to contribute:

1. Fork the repository
2. Create a new branch for your feature or bug fix
3. Make your changes and commit them with clear, descriptive messages
4. Push your changes to your fork
5. Submit a pull request to the main repository

## 📄 License

- **Code:** the source code in this repository is licensed under the [Apache License 2.0](LICENSE).
- **Model weights:** the trained weights and checkpoints released by this project (Hugging Face
  `heartwise/deepcoro_clip_*` and related) are licensed under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode). See
  [LICENSE-WEIGHTS.md](LICENSE-WEIGHTS.md).
- The models are for research use only. They are not a medical device and must not be used for clinical decisions.

## 📚 Citation

If you find this repository useful, please cite our work:

```
@article{harrabi2026deepcoro_clip,
  title={DeepCORO-CLIP: A Multi-View Foundation Model for Comprehensive Coronary Angiography Video-Text Analysis and External Validation},
  author={Harrabi, Sarra and Wu, Yichen and Tison, Geoffrey H. and Ansari, Minhaj and Vukadinovic, Milos and Ouyang, David and Barrios, Joshua P. and Delfrate, Jacques and Avram, Robert},
  journal={arXiv preprint arXiv:2603.17675},
  year={2026},
  doi={10.48550/arXiv.2603.17675}
}
```
