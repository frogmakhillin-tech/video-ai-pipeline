"""Memory-efficient LoRA training script tuned for Google Colab Free T4 (15GB VRAM)."""
from pathlib import Path
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionPipeline
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm import tqdm

from src.config import TrainConfig
from .dataset import LocalImageTextDataset


def train_lora(config: TrainConfig) -> Path:
    """Fine-tune UNet with LoRA on collected photos so AnimateDiff can generate domain videos."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
    )
    torch.manual_seed(config.seed)

    tokenizer = CLIPTokenizer.from_pretrained(config.pretrained_model_name, subfolder="tokenizer")
    noise_scheduler = DDPMScheduler.from_pretrained(config.pretrained_model_name, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(config.pretrained_model_name, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(config.pretrained_model_name, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(config.pretrained_model_name, subfolder="unet")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)

    weight_dtype = torch.float16 if config.mixed_precision == "fp16" else torch.float32
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    if config.use_8bit_adam:
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
        except ImportError:
            optimizer_cls = torch.optim.AdamW
    else:
        optimizer_cls = torch.optim.AdamW

    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = optimizer_cls(trainable_params, lr=config.learning_rate, weight_decay=1e-2)

    dataset = LocalImageTextDataset(config.dataset_dir, tokenizer, resolution=config.resolution)
    dataloader = DataLoader(dataset, batch_size=config.train_batch_size, shuffle=True, num_workers=2)

    unet, optimizer, dataloader = accelerator.prepare(unet, optimizer, dataloader)

    global_step = 0
    num_epochs = math.ceil(config.max_train_steps / max(1, len(dataloader)))
    progress_bar = tqdm(total=config.max_train_steps, desc="Training LoRA")

    unet.train()
    for _ in range(num_epochs):
        for batch in dataloader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(dtype=weight_dtype)
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                encoder_hidden_states = text_encoder(batch["input_ids"])[0]
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix(loss=f"{loss.item():.4f}")

                if global_step % config.save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint-{global_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(unet)
                    StableDiffusionPipeline.save_lora_weights(
                        save_directory=str(ckpt_dir),
                        unet_lora_layers=unwrapped,
                    )

            if global_step >= config.max_train_steps:
                break
        if global_step >= config.max_train_steps:
            break

    progress_bar.close()
    unwrapped = accelerator.unwrap_model(unet)
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(output_dir),
        unet_lora_layers=unwrapped,
    )
    return output_dir
