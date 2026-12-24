"""CLI entrypoint for collecting photos, training LoRA, and generating videos."""
import argparse
from pathlib import Path

from src.config import CollectorConfig, TrainConfig, VideoGenConfig
from src.collector import collect_and_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-Source Video AI Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Collect open-licensed photos from Wikimedia & Openverse")
    p_col.add_argument("--query", required=True, help="Search query")
    p_col.add_argument("--max-images", type=int, default=60)
    p_col.add_argument("--output-dir", default="data/raw")
    p_col.add_argument("--sources", nargs="+", default=["wikimedia", "openverse"])

    p_trn = sub.add_parser("train", help="Train LoRA on collected photos (requires GPU)")
    p_trn.add_argument("--dataset-dir", default="data/raw")
    p_trn.add_argument("--output-dir", default="checkpoints/lora")
    p_trn.add_argument("--steps", type=int, default=600)

    p_gen = sub.add_parser("generate", help="Generate video from text or image (requires GPU)")
    p_gen.add_argument("--mode", choices=["t2v", "i2v"], default="t2v")
    p_gen.add_argument("--prompt", default="cinematic nature landscape")
    p_gen.add_argument("--image", default=None)
    p_gen.add_argument("--lora-dir", default="checkpoints/lora")
    p_gen.add_argument("--output-dir", default="outputs/videos")

    args = parser.parse_args()

    if args.command == "collect":
        cfg = CollectorConfig(
            query=args.query,
            max_images=args.max_images,
            output_dir=Path(args.output_dir),
            sources=tuple(args.sources),
        )
        stats = collect_and_download(cfg)
        print(stats)
    elif args.command == "train":
        from src.training import train_lora
        cfg = TrainConfig(
            dataset_dir=Path(args.dataset_dir),
            output_dir=Path(args.output_dir),
            max_train_steps=args.steps,
        )
        out = train_lora(cfg)
        print(f"LoRA saved to {out}")
    elif args.command == "generate":
        from src.inference import VideoGenerator
        cfg = VideoGenConfig(
            lora_path=Path(args.lora_dir) if args.lora_dir else None,
            output_dir=Path(args.output_dir),
        )
        gen = VideoGenerator(cfg)
        if args.mode == "t2v":
            out = gen.generate_t2v(prompt=args.prompt)
        else:
            if not args.image:
                raise ValueError("--image is required for i2v mode")
            out = gen.generate_i2v(image_path=args.image)
        print(f"Video saved to {out}")


if __name__ == "__main__":
    main()
