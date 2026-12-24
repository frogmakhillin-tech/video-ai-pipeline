import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class LocalImageTextDataset(Dataset):
    """Dataset reading images and captions from metadata.jsonl."""

    def __init__(self, dataset_dir: Path, tokenizer, resolution: int = 512):
        self.dataset_dir = Path(dataset_dir)
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.records: list[dict] = []

        meta_path = self.dataset_dir / "metadata.jsonl"
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata.jsonl not found in {self.dataset_dir}")

        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if (self.dataset_dir / rec["file_name"]).exists():
                    self.records.append(rec)

        if not self.records:
            raise ValueError(f"No valid images found in {self.dataset_dir}")

        self.image_transforms = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(resolution),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img_path = self.dataset_dir / rec["file_name"]
        with Image.open(img_path) as img:
            pixel_values = self.image_transforms(img.convert("RGB"))

        caption = rec.get("text", "")
        tokens = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "pixel_values": pixel_values,
            "input_ids": tokens.input_ids.squeeze(0),
        }
