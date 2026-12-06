"""Checkpoint loads in linear probing must not run code stored in the file."""

import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from projects.linear_probing_project import LinearProbingProject


class _CheckpointPayload:
    """Object whose pickle reduce record runs a file write when unpickled."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self):
        statement = f"open({self.marker!r}, 'w', encoding='utf-8').write('executed')"
        return (eval, (statement,))


class _FakeVideoEncoder(torch.nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.embedding_dim = 4

    def to(self, device):
        return self


class _FakeMIL(torch.nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.heads = torch.nn.ModuleDict({"test_head": torch.nn.Linear(4, 1)})

    def to(self, device):
        return self


class _FakeWrapper(torch.nn.Module):
    def __init__(self, video_encoder, mil_model, num_videos: int) -> None:
        super().__init__()
        self.video_encoder = video_encoder
        self.mil_model = mil_model
        self.num_videos = num_videos

    def load_state_dict(self, state_dict, strict: bool = True):
        self.loaded_state = state_dict


class _FakeDDP(torch.nn.Module):
    def __init__(self, module) -> None:
        super().__init__()
        self.module = module


class _FakeRunner:
    def __init__(self, **kwargs) -> None:
        self.linear_probing = kwargs["linear_probing"]
        self.optimizer = kwargs.get("optimizer")
        self.lr_scheduler = kwargs.get("lr_scheduler")
        self.scaler = kwargs.get("scaler")

    def train(self, start_epoch: int = 0, end_epoch: int = 0) -> None:
        raise AssertionError("training started after a resume checkpoint was loaded")


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        aggregate_videos_tokens=True,
        aggregator_depth=1,
        attention_hidden=4,
        batch_size=2,
        data_filename="unused.csv",
        datapoint_loc_label="video",
        device=torch.device("cpu"),
        dropout=0.0,
        dropout_attention=0.0,
        frames=16,
        groupby_column="StudyInstanceUID",
        head_structure={"test_head": 1},
        head_weights={"test_head": 1.0},
        inference_model_path="/tmp/unused_checkpoint.pt",
        is_ref_device=True,
        loss_structure={"test_head": "mse"},
        model_name="mvit",
        multi_video=True,
        num_heads=1,
        num_videos=3,
        num_workers=0,
        output_dir="/tmp",
        per_video_pool=False,
        pipeline_project="DeepCORO_video_linear_probing",
        pooling_mode="mean",
        pretrained=False,
        rand_augment=False,
        resize=32,
        run_mode="train",
        shuffle_videos=False,
        stride=1,
        target_label=["test_head"],
        video_freeze_ratio=1.0,
        world_size=1,
    )


def _training_config(encoder_path: str) -> SimpleNamespace:
    config = _config()
    config.attention_across_lr = 1e-3
    config.attention_across_weight_decay = 0.0
    config.attention_lr = 1e-3
    config.attention_weight_decay = 0.0
    config.epochs = 1
    config.factor = 0.1
    config.gradient_accumulation_steps = 1
    config.head_lr = {"test_head": 0.01}
    config.head_weight_decay = {"test_head": 0.0}
    config.lr_step_period = 1
    config.num_hard_restarts_cycles = 1
    config.num_warmup_percent = 0.0
    config.optimizer = "SGD"
    config.run_mode = "train"
    config.scheduler_name = "step_lr"
    config.train_pooling_params = False
    config.use_amp = False
    config.video_encoder_checkpoint_path = encoder_path
    config.video_encoder_lr = 0.001
    config.video_encoder_weight_decay = 0.0
    config.video_freeze_ratio = 0.5
    config.warm_restart_tmult = 1
    return config


def _save_payload(path: Path, marker: Path) -> None:
    payload = _CheckpointPayload(str(marker))
    torch.save(
        {"video_encoder": {"weight": payload}, "linear_probing": {"weight": payload}},
        path,
    )


def _save_tensors(path: Path) -> None:
    weight = torch.ones(1)
    torch.save(
        {
            "video_encoder": {"weight": weight},
            "linear_probing": {"module.video_encoder.weight": weight},
        },
        path,
    )


def _registry_get(name: str):
    if name == "video_encoder":
        return lambda **kwargs: _FakeVideoEncoder(**kwargs)
    if name == "multi_instance_linear_probing":
        return lambda **kwargs: _FakeMIL(**kwargs)
    raise AssertionError(f"Unexpected registry lookup: {name}")


def _project(config: SimpleNamespace) -> LinearProbingProject:
    wandb_wrapper = Mock()
    wandb_wrapper.is_initialized.return_value = False
    return LinearProbingProject(config, wandb_wrapper)


@contextmanager
def _patched_builders():
    patchers = (
        patch(
            "projects.linear_probing_project.calculate_dataset_statistics_ddp",
            return_value=(torch.zeros(3), torch.ones(3)),
        ),
        patch(
            "projects.linear_probing_project.get_distributed_video_dataloader",
            return_value=[],
        ),
        patch("projects.linear_probing_project.ModelRegistry.get", side_effect=_registry_get),
        patch("projects.linear_probing_project.VideoMILWrapper", _FakeWrapper),
        patch(
            "projects.linear_probing_project.DistributedUtils.DDP",
            side_effect=lambda module, *args, **kwargs: _FakeDDP(module),
        ),
        patch("projects.linear_probing_project.get_scheduler", return_value=object()),
        patch(
            "projects.linear_probing_project.LossRegistry.get",
            return_value=lambda **kwargs: object(),
        ),
        patch("projects.linear_probing_project.Loss", return_value=object()),
    )
    with ExitStack() as stack:
        for patcher in patchers:
            stack.enter_context(patcher)
        yield


def _assert_checkpoint_code_does_not_run(marker: Path, operation) -> None:
    try:
        operation()
    except Exception:
        traceback_text = traceback.format_exc()
    else:
        pytest.fail("checkpoint load accepted a pickled object")

    assert not marker.exists()
    assert "_load_checkpoint" in traceback_text


def test_training_setup_does_not_run_code_from_video_encoder_checkpoint(tmp_path: Path) -> None:
    marker = tmp_path / "training-marker"
    checkpoint = tmp_path / "encoder.pt"
    _save_payload(checkpoint, marker)
    config = _training_config(str(checkpoint))
    config.device = 0
    project = _project(config)

    with _patched_builders():
        _assert_checkpoint_code_does_not_run(marker, project._setup_training_objects)


def test_validation_setup_does_not_run_code_from_inference_checkpoint(tmp_path: Path) -> None:
    marker = tmp_path / "validation-marker"
    checkpoint = tmp_path / "inference.pt"
    _save_payload(checkpoint, marker)
    config = _config()
    config.run_mode = "val"
    config.device = 0
    config.inference_model_path = str(checkpoint)
    project = _project(config)

    with _patched_builders():
        _assert_checkpoint_code_does_not_run(marker, project._setup_validation_objects)


def test_inference_setup_does_not_run_code_from_inference_checkpoint(tmp_path: Path) -> None:
    marker = tmp_path / "inference-marker"
    checkpoint = tmp_path / "inference.pt"
    _save_payload(checkpoint, marker)
    config = _config()
    config.run_mode = "inference"
    config.device = 0
    config.inference_model_path = str(checkpoint)
    project = _project(config)

    with _patched_builders():
        _assert_checkpoint_code_does_not_run(marker, project._setup_inference_objects)


def test_test_setup_does_not_run_code_from_inference_checkpoint(tmp_path: Path) -> None:
    marker = tmp_path / "test-marker"
    checkpoint = tmp_path / "inference.pt"
    _save_payload(checkpoint, marker)
    config = _config()
    config.run_mode = "test"
    config.device = 0
    config.inference_model_path = str(checkpoint)
    project = _project(config)

    with _patched_builders():
        _assert_checkpoint_code_does_not_run(marker, project._setup_test_objects)


def test_resume_does_not_run_code_from_checkpoint(tmp_path: Path) -> None:
    marker = tmp_path / "resume-marker"
    encoder = tmp_path / "encoder.pt"
    resume = tmp_path / "resume.pt"
    _save_tensors(encoder)
    _save_payload(resume, marker)
    config = _training_config(str(encoder))
    config.resume_checkpoint_path = str(resume)
    project = _project(config)

    with (
        _patched_builders(),
        patch.object(project, "_setup_project"),
        patch(
            "projects.linear_probing_project.RunnerRegistry.get",
            return_value=_FakeRunner,
        ),
    ):
        _assert_checkpoint_code_does_not_run(marker, project.run)


def test_tensor_checkpoint_still_loads(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tensors.pt"
    _save_tensors(checkpoint)
    project = _project(_config())

    loaded = project._load_checkpoint(str(checkpoint))

    assert torch.equal(loaded["video_encoder"]["weight"], torch.ones(1))
    assert torch.equal(loaded["linear_probing"]["module.video_encoder.weight"], torch.ones(1))
