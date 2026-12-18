"""Frozen FastWAM on RoboArchitect's native LIBERO action interface."""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
from .common import LIBERO_DELTA_ACTION_SPEC, Adapter, PolicyServer, checked, deterministic_seed, flipped, libero_state

MODEL_HORIZON = 32
EXECUTION_HORIZON = 10
CHECKPOINT_FILE = "libero_uncond_2cam224.pt"
STATS_FILE = "libero_uncond_2cam224_dataset_stats.json"
COMPONENT_FILES = (
    "Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth",
    "Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth",
    "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer_config.json",
    "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json",
    "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/spiece.model",
    "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/special_tokens_map.json",
)


def model_image(observation, camera):
    """Match released FastWAM's PIL resize, including downsample antialiasing.

    RLinf's tensor resize has different downsampling behavior. Giving it the
    final 224x224 uint8 image makes its subsequent resize an identity operation.
    """
    from PIL import Image
    image = Image.fromarray(flipped(observation, camera))
    scale = max(224/image.width, 224/image.height)
    image = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.BILINEAR)
    left, top = max((image.width-224)//2, 0), max((image.height-224)//2, 0)
    return np.array(image.crop((left, top, left+224, top+224)), dtype=np.uint8, copy=True)


class LiberoAdapter(Adapter):
    action_spec = LIBERO_DELTA_ACTION_SPEC


class FastWAM(PolicyServer):
    ADAPTERS = {"libero": LiberoAdapter}

    def __init__(self, checkpoint: str, repository: Path | None) -> None:
        super().__init__()
        if repository is None:
            raise FileNotFoundError("FastWAM needs repositories.rlinf in paths.json and an environment with FastWAM installed")
        folder = Path(checkpoint)
        if not folder.is_dir():
            raise FileNotFoundError("FastWAM requires a pinned local checkpoint directory")
        for name in (CHECKPOINT_FILE, STATS_FILE):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"FastWAM requires cached {folder / name}")
        components = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "checkpoints"))
        for relative in COMPONENT_FILES:
            if not (components / relative).is_file():
                raise FileNotFoundError(f"FastWAM requires cached component {components / relative}")
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        sys.path.insert(0, str(Path(repository).resolve()))
        import torch
        from omegaconf import OmegaConf
        from rlinf.models.embodiment.fastwam import get_model

        config = OmegaConf.create({
            "model_path": str(folder / CHECKPOINT_FILE),
            "dataset_stats_path": str(folder / STATS_FILE),
            "action_horizon": MODEL_HORIZON,
            "num_action_chunks": EXECUTION_HORIZON,
            "num_inference_steps": 10,
            "sigma_shift": 5.0,
            "binarize_gripper": True,
            "freeze_non_dit": False,
            "fastwam": {"config_name": "sim_libero", "overrides": ["model.redirect_common_files=false"]},
        })
        self.torch = torch
        self.model = get_model(config, torch_dtype=torch.bfloat16).to("cuda:0").eval()
        self.model.requires_grad_(False)

    def infer(self, session, request):
        seed = deterministic_seed(session.policy_seed, session.call_index)
        observation = request.observation
        inputs = {
            "main_images": model_image(observation, "main")[None],
            "wrist_images": model_image(observation, "wrist")[None],
            "states": libero_state(observation)[None],
            "task_descriptions": [request.instruction],
        }
        previous_seed = self.model.policy_cfg.seed
        try:
            self.model.policy_cfg.seed = seed
            with self.torch.random.fork_rng(devices=[0]):
                self.torch.manual_seed(seed)
                with self.torch.inference_mode():
                    actions, _ = self.model.predict_action_batch(inputs, mode="eval")
        finally:
            self.model.policy_cfg.seed = previous_seed
        actions = checked(actions, (1, EXECUTION_HORIZON, 7))[0]
        # The upstream LIBERO wrapper already denormalizes actions and converts
        # the gripper to -1=open, +1=closed. Do not invert it a second time.
        actions = np.ascontiguousarray(np.clip(actions, -1.0, 1.0), dtype=np.float32)
        return actions, actions
