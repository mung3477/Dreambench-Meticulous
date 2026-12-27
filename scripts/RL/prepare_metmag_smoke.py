#!/usr/bin/env python3
"""Materialize a bounded train-only SimpleTuner Flow-DPO smoke configuration."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1, choices=(*range(1, 6), 50, 100, 200))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    rows = [row for row in rows if row["split"] == "train"][:args.count]
    if args.count < 1 or len(rows) != args.count:
        raise ValueError("requested train examples are unavailable")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for part in ("winner", "loser", "reference", "config"):
        (root / part).mkdir()
    for row in rows:
        name = hashlib.sha256(row["id"].encode()).hexdigest()[:24]
        for part, source in (("winner", row["winner"]["image"]), ("loser", row["loser"]["image"]),
                             ("reference", row["original_reference"])):
            (root / part / f"{name}.jpg").symlink_to(Path(source).resolve(strict=True))
        (root / "winner" / f"{name}.txt").write_text(row["prompt"] + "\n")
    datasets = [
        {"id": "winners", "type": "local", "dataset_type": "image", "instance_data_dir": str(root / "winner"),
         "caption_strategy": "textfile", "resolution": 512, "minimum_image_size": 512, "resolution_type": "pixel_area",
         "crop": True, "crop_aspect": "square", "crop_style": "center", "repeats": 2,
         "conditioning_data": ["losers", "references"], "cache_dir_vae": str(root / "cache/vae/winner")},
        *[{"id": name, "type": "local", "dataset_type": "conditioning", "instance_data_dir": str(root / part),
           "conditioning_type": kind, "resolution": 512, "resolution_type": "pixel_area",
           "cache_dir_vae": str(root / "cache/vae" / part)}
          for name, part, kind in (("losers", "loser", "reference_strict"), ("references", "reference", "reference_loose"))],
        {"id": "text", "type": "local", "dataset_type": "text_embeds", "default": True,
         "cache_dir": str(root / "cache/text"), "write_batch_size": 1},
    ]
    config = {"model_type": "lora", "model_family": "flux2", "model_flavour": "klein-9b",
              "pretrained_model_name_or_path": str(args.model.resolve(strict=True)), "output_dir": str(root / "output"),
              "data_backend_config": str(root / "config/multidatabackend.json"), "distillation_method": "flow_dpo",
              "distillation_config": {"flow_dpo": {"reference_conditioned": True, "norm_type": "mean",
                                                       "auto_beta": False, "beta": 1.0}},
              "conditioning_multidataset_sampling": "combined", "train_batch_size": 1,
              "gradient_accumulation_steps": 1, "gradient_checkpointing": True, "mixed_precision": "bf16",
              "learning_rate": 0.0001, "optimizer": "adamw_bf16", "lr_scheduler": "constant",
              "max_train_steps": args.steps, "num_train_epochs": 0, "validation_disable": True,
              "checkpoint_step_interval": 1, "lora_rank": 4, "lora_alpha": 4, "seed": 42,
              "report_to": "none", "push_to_hub": False, "disable_bucket_pruning": True, "vae_batch_size": 1}
    (root / "config/config.json").write_text(json.dumps(config, indent=2) + "\n")
    (root / "config/multidatabackend.json").write_text(json.dumps(datasets, indent=2) + "\n")
    (root / "selected.json").write_text(json.dumps(rows, indent=2) + "\n")
    (root / "README.md").write_text(f"Bounded train-only Flow-DPO smoke: {args.steps} step(s), {len(rows)} pairs.\n"
        f"Manifest: {args.manifest.resolve()}\nModel: {args.model.resolve()}\n"
        "SimpleTuner revision 3f8891bac0b7d1a886e8a86ba2b70f7524473169 plus local reference-conditioning changes.\n"
        "Winner, loser, and reference images are symlinks; see config and selected.json.\n")
    print(root)


if __name__ == "__main__":
    main()
