"""Video generation pipelines (Text-to-Video via AnimateDiff+LoRA & Image-to-Video via SVD) for Colab T4."""
from pathlib import Path
import time

import torch
from PIL import Image
from diffusers import (
    AnimateDiffPipeline,
    DDIMScheduler,
    MotionAdapter,
    StableVideoDiffusionPipeline,
)
from diffusers.utils import export_to_video

from src.config import VideoGenConfig


class VideoGenerator:
    """Lazy-loading video generator tuned for 15GB T4 VRAM."""

    def __init__(self, config: VideoGenConfig):
        self.config = config
        self._t2v_pipe = None
        self._i2v_pipe = None

    def _unload(self, attr: str) -> None:
        pipe = getattr(self, attr, None)
        if pipe is not None:
            del pipe
            setattr(self, attr, None)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate_t2v(
        self,
        prompt: str,
        negative_prompt: str = "low quality, blurry, watermark, distorted, static, flicker",
        lora_path: Path | None = None,
        lora_scale: float | None = None,
    ) -> Path:
        """Generate a short MP4 video from a text prompt using AnimateDiff + optional LoRA."""
        self._unload("_i2v_pipe")

        if self._t2v_pipe is None:
            adapter = MotionAdapter.from_pretrained(self.config.motion_adapter, torch_dtype=torch.float16)
            pipe = AnimateDiffPipeline.from_pretrained(
                self.config.base_model,
                motion_adapter=adapter,
                torch_dtype=torch.float16,
            )
            pipe.scheduler = DDIMScheduler.from_config(
                pipe.scheduler.config,
                beta_schedule="linear",
                steps_offset=1,
                clip_sample=False,
            )
            pipe.enable_vae_slicing()
            pipe.enable_model_cpu_offload()
            self._t2v_pipe = pipe

        active_lora = lora_path if lora_path is not None else self.config.lora_path
        if active_lora and Path(active_lora).exists():
            self._t2v_pipe.load_lora_weights(str(active_lora))
            scale = lora_scale if lora_scale is not None else self.config.lora_scale
            self._t2v_pipe.fuse_lora(lora_scale=scale)

        generator = torch.Generator("cpu").manual_seed(self.config.seed)
        result = self._t2v_pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=self.config.num_frames,
            guidance_scale=self.config.guidance_scale,
            num_inference_steps=self.config.num_inference_steps,
            width=self.config.width,
            height=self.config.height,
            generator=generator,
        )

        if active_lora and Path(active_lora).exists():
            self._t2v_pipe.unfuse_lora()
            self._t2v_pipe.unload_lora_weights()

        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"t2v_{int(time.time())}.mp4"
        export_to_video(result.frames[0], str(out_path), fps=self.config.fps)
        return out_path

    def generate_i2v(
        self,
        image_path: Path | str,
        motion_bucket_id: int = 127,
        noise_aug_strength: float = 0.02,
    ) -> Path:
        """Animate a single image into an MP4 video using Stable Video Diffusion."""
        self._unload("_t2v_pipe")

        if self._i2v_pipe is None:
            pipe = StableVideoDiffusionPipeline.from_pretrained(
                self.config.svd_model,
                torch_dtype=torch.float16,
                variant="fp16",
            )
            pipe.enable_model_cpu_offload()
            self._i2v_pipe = pipe

        with Image.open(image_path) as img:
            init_image = img.convert("RGB").resize((1024, 576))

        generator = torch.Generator("cpu").manual_seed(self.config.seed)
        frames = self._i2v_pipe(
            init_image,
            decode_chunk_size=4,  # keeps peak VRAM well under 15GB T4
            motion_bucket_id=motion_bucket_id,
            noise_aug_strength=noise_aug_strength,
            generator=generator,
        ).frames[0]

        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"i2v_{int(time.time())}.mp4"
        export_to_video(frames, str(out_path), fps=self.config.fps)
        return out_path
