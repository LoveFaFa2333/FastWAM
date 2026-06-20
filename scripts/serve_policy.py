import dataclasses
import logging
import socket

import tyro

from fastwam.serving.fastwam_policy import FastWAMPolicy
from fastwam.serving.websocket_policy_server import WebsocketPolicyServer


@dataclasses.dataclass
class Args:
    """Arguments for the FastWAM openpi-compatible policy server."""

    # Hydra task name, e.g. hkclr_uncond_3cam_384_1e-4
    task: str = "hkclr_uncond_3cam_384_1e-4"

    # FastWAM checkpoint (.pt)
    ckpt: str

    # Normalization stats generated during training
    dataset_stats_path: str

    # Hydra sim config used to resolve model/data/eval defaults
    sim_cfg_name: str = "sim_hkclr.yaml"

    # Used when the client omits "prompt" in obs
    default_prompt: str | None = None

    host: str = "0.0.0.0"
    port: int = 8000
    device: str = "cuda"
    mixed_precision: str = "bf16"

    action_horizon: int | None = None
    num_inference_steps: int | None = None
    sigma_shift: float | None = None
    seed: int | None = None
    text_cfg_scale: float | None = None
    negative_prompt: str = ""
    rand_device: str = "cpu"
    tiled: bool = False


def main(args: Args) -> None:
    policy = FastWAMPolicy(
        task=args.task,
        checkpoint_path=args.ckpt,
        dataset_stats_path=args.dataset_stats_path,
        sim_cfg_name=args.sim_cfg_name,
        device=args.device,
        mixed_precision=args.mixed_precision,
        action_horizon=args.action_horizon,
        num_inference_steps=args.num_inference_steps,
        sigma_shift=args.sigma_shift,
        seed=args.seed,
        text_cfg_scale=args.text_cfg_scale,
        negative_prompt=args.negative_prompt,
        rand_device=args.rand_device,
        tiled=args.tiled,
        default_prompt=args.default_prompt,
    )

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating FastWAM server (host: %s, ip: %s, port: %d)", hostname, local_ip, args.port)

    server = WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
