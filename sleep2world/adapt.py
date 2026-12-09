import logging

import wandb

from sleep2world.config import load_adapt_config
from sleep2world.pretrain import build_parser, sleep2world_pretrain


def sleep2world_adapt(args):
    config = load_adapt_config(args.config)
    if args.strategy not in ("ddp", "none"):
        raise ValueError(f"Adaptation requires ddp or none for single-file checkpoints, got {args.strategy}.")
    if args.precision not in ("32", "32-true", "bf16", "bf16-mixed", "16-mixed"):
        raise ValueError(f"Adaptation requires FP32 parameter storage, got --precision {args.precision}.")
    if (config.averaging.params.get("state_prefix") or "ema_model") != "ema_model":
        raise ValueError("Adaptation requires the ema_model checkpoint prefix.")
    if args.ckpt_path is None and args.pretrained_backbone_path is None:
        raise ValueError("Fresh adaptation requires --pretrained-backbone-path.")
    grouped = {name for group in config.data.views.channel_groups.values() for name in group}
    if ungrouped := set(config.adapt.new_channels) - grouped:
        logging.warning("Listed channels absent from every data.views.channel_groups group: %s", sorted(ungrouped))
    sleep2world_pretrain(args, adapt_config=config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser(adapt=True).parse_args()
    wandb.login()
    sleep2world_adapt(args)
