from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class CollectorConfig:
    """Configuration for collecting open-licensed photos."""
    query: str = "nature landscape"
    max_images: int = 80
    min_width: int = 512
    min_height: int = 512
    output_dir: Path = Path("data/raw")
    sources: tuple[str, ...] = ("wikimedia", "openverse")
    allowed_licenses: tuple[str, ...] = ("cc0", "pdm", "by", "by-sa", "cc-by", "cc-by-sa", "public domain")
    request_timeout: int = 20
    user_agent: str = "VideoAIPipeline/1.0 (Open-Source Research; contact@example.com)"


@dataclass
class TrainConfig:
    """Configuration for LoRA fine-tuning on Google Colab T4 (15GB VRAM)."""
    pretrained_model_name: str = "runwayml/stable-diffusion-v1-5"
    dataset_dir: Path = Path("data/raw")
    output_dir: Path = Path("checkpoints/lora")
    resolution: int = 512
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    max_train_steps: int = 600
    save_steps: int = 200
    lora_rank: int = 16
    lora_alpha: int = 16
    mixed_precision: str = "fp16"
    use_8bit_adam: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42


@dataclass
class VideoGenConfig:
    """Configuration for Text-to-Video (AnimateDiff) and Image-to-Video (SVD)."""
    base_model: str = "runwayml/stable-diffusion-v1-5"
    motion_adapter: str = "guoyww/animatediff-motion-adapter-v1-5-3"
    svd_model: str = "stabilityai/stable-video-diffusion-img2vid-xt"
    lora_path: Path | None = Path("checkpoints/lora")
    lora_scale: float = 0.8
    num_frames: int = 16
    fps: int = 8
    width: int = 512
    height: int = 512
    num_inference_steps: int = 25
    guidance_scale: float = 7.5
    output_dir: Path = Path("outputs/videos")
    seed: int = 42
