"""Optional BLIP auto-captioning to enrich metadata.jsonl for better LoRA training."""
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm


def auto_caption_dataset(dataset_dir: Path, prefix: str = "", model_id: str = "Salesforce/blip-image-captioning-base") -> int:
    """Generate clean visual captions for all images in metadata.jsonl using BLIP."""
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    dataset_dir = Path(dataset_dir)
    meta_path = dataset_dir / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.jsonl not found in {dataset_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()

    records = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    updated = 0
    for rec in tqdm(records, desc="Auto-captioning"):
        img_path = dataset_dir / rec["file_name"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            inputs = processor(rgb, return_tensors="pt").to(device, dtype)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=40)
            caption = processor.decode(out[0], skip_special_tokens=True).strip()
            if prefix:
                caption = f"{prefix}, {caption}"
            rec["text"] = caption
            updated += 1

    with meta_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return updated
