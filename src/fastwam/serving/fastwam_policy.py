import inspect
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.serving.base_policy import BasePolicy

logger = logging.getLogger(__name__)

REQUIRED_IMAGE_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _compose_cfg(config_name: str, task: str, configs_root: Path) -> DictConfig:
    overrides = [f"task={task}"]
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        return compose(config_name=config_name, overrides=overrides)


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got shape {img.shape}")
    if img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    if img.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got shape {img.shape}")
    return img.astype(np.uint8, copy=False)


class FastWAMPolicy(BasePolicy):
    """FastWAM policy with an openpi-compatible infer() interface.

    Expected observation format (aligned with openpi HKCLR client):
        {
            "state": np.ndarray,            # (state_dim,)
            "images": {
                "cam_high": np.ndarray,       # uint8, HWC or CHW
                "cam_left_wrist": np.ndarray,
                "cam_right_wrist": np.ndarray,
            },
            "prompt": str,
        }

    Returns:
        {
            "actions": np.ndarray,          # (action_horizon, action_dim), denormalized
            "state": np.ndarray,            # normalized proprio used for inference
            "policy_timing": {"infer_ms": float},
        }
    """

    def __init__(
        self,
        *,
        task: str,
        checkpoint_path: str,
        dataset_stats_path: str,
        sim_cfg_name: str = "sim_hkclr.yaml",
        configs_root: Optional[str | Path] = None,
        device: str = "cuda",
        mixed_precision: str = "bf16",
        action_horizon: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        text_cfg_scale: Optional[float] = None,
        negative_prompt: str = "",
        rand_device: str = "cpu",
        tiled: bool = False,
        default_prompt: Optional[str] = None,
    ) -> None:
        self.task_name = task
        self.default_prompt = default_prompt

        configs_root = Path(configs_root or Path(__file__).resolve().parents[3] / "configs")
        cfg = _compose_cfg(sim_cfg_name, task=task, configs_root=configs_root)

        stats_path = Path(dataset_stats_path).expanduser().resolve()
        if not stats_path.exists():
            raise FileNotFoundError(f"Dataset stats path not found: {stats_path}")
        ckpt_path = Path(checkpoint_path).expanduser().resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint path not found: {ckpt_path}")

        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA unavailable; falling back to cpu.")
            device = "cpu"

        model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = True

        self.device = device
        self.model = instantiate(model_cfg, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(str(ckpt_path))
        self.model = self.model.to(device).eval()

        self.processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
        dataset_stats = load_dataset_stats_from_json(str(stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        if action_horizon is None:
            eval_horizon = cfg.EVALUATION.get("action_horizon")
            action_horizon = (
                int(eval_horizon)
                if eval_horizon is not None
                else int(cfg.data.train.num_frames) - 1
            )
        if action_horizon <= 0:
            raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

        if num_inference_steps is None:
            num_inference_steps = int(
                cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps)
            )
        if sigma_shift is None and cfg.EVALUATION.get("sigma_shift") is not None:
            sigma_shift = float(cfg.EVALUATION.sigma_shift)
        if text_cfg_scale is None:
            text_cfg_scale = float(cfg.EVALUATION.get("text_cfg_scale", 1.0))

        self.action_horizon = int(action_horizon)
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self._num_video_frames = (
            int(cfg.data.train.num_frames) - 1
        ) // int(cfg.data.train.action_video_freq_ratio) + 1

        state_meta = self.processor.shape_meta["state"]
        action_meta = self.processor.shape_meta["action"]
        if len(state_meta) != 1 or len(action_meta) != 1:
            raise ValueError("FastWAMPolicy currently expects a single merged state/action key.")
        self.state_dim = int(state_meta[0]["shape"])
        self.action_dim = int(action_meta[0]["shape"])

        logger.info(
            "Loaded FastWAMPolicy | task=%s ckpt=%s stats=%s horizon=%d dim=%d",
            task,
            ckpt_path,
            stats_path,
            self.action_horizon,
            self.action_dim,
        )

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "policy_type": "fastwam",
            "task": self.task_name,
            "action_horizon": self.action_horizon,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "prompt_template": DEFAULT_PROMPT,
            "expected_images": list(REQUIRED_IMAGE_KEYS),
        }

    def _normalize_state(self, state: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
        state_meta = self.processor.shape_meta["state"]
        state_key = state_meta[0]["key"]
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape[0] != self.state_dim:
            raise ValueError(f"Expected state dim {self.state_dim}, got {state.shape[0]}")

        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        normalized = state_batch["state"][state_key].detach().cpu().numpy().reshape(-1)
        proprio = state_batch["state"][state_key].squeeze(0)
        return normalized, proprio

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()[0]

    def _build_image_tensor(self, images: Dict[str, np.ndarray]) -> torch.Tensor:
        missing = [key for key in REQUIRED_IMAGE_KEYS if key not in images]
        if missing:
            raise KeyError(f"Missing required image keys: {missing}")

        head = _resize_rgb(_to_hwc_uint8(images["cam_high"]), (320, 256))
        left = _resize_rgb(_to_hwc_uint8(images["cam_left_wrist"]), (160, 128))
        right = _resize_rgb(_to_hwc_uint8(images["cam_right_wrist"]), (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        return image_tensor * (2.0 / 255.0) - 1.0

    def _resolve_prompt(self, obs: Dict[str, Any]) -> str:
        prompt = obs.get("prompt")
        if prompt is None or str(prompt).strip() == "":
            if self.default_prompt is None:
                raise ValueError('Observation must include non-empty "prompt" or set default_prompt on server startup.')
            prompt = self.default_prompt
        return DEFAULT_PROMPT.format(task=str(prompt))

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        if "state" not in obs:
            raise KeyError('Observation must include "state".')
        if "images" not in obs:
            raise KeyError('Observation must include "images".')

        normalized_state, proprio = self._normalize_state(obs["state"])
        image_tensor = self._build_image_tensor(obs["images"])
        prompt = self._resolve_prompt(obs)

        infer_kwargs = {
            "prompt": prompt,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        if "num_video_frames" in inspect.signature(self.model.infer_action).parameters:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)

        start_time = time.monotonic()
        with torch.no_grad():
            pred = self.model.infer_action(**infer_kwargs)
        infer_ms = (time.monotonic() - start_time) * 1000.0

        actions = self._denormalize_action(pred["action"])
        return {
            "actions": actions.astype(np.float32, copy=False),
            "state": normalized_state.astype(np.float32, copy=False),
            "policy_timing": {"infer_ms": infer_ms},
        }
