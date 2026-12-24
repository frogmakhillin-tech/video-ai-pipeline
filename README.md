# Open-Source Video AI Pipeline (Google Colab T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/frogmakhillin-tech/video-ai-pipeline/blob/main/notebooks/colab_video_ai_single.ipynb)

Проєкт для автоматичного збору відкритих фотографій, навчання власної **LoRA**-моделі на безкоштовних GPU-серверах (Google Colab T4 15 ГБ) та генерації відео у двох режимах:
- **Text-to-Video (T2V)**: AnimateDiff + ваша навчена LoRA
- **Image-to-Video (I2V)**: Stable Video Diffusion (з `cpu_offload` під 15 ГБ VRAM)

## Структура проєкту
- `src/config.py` — налаштування збору даних, навчання та генерації відео
- `src/collector/` — клієнти **Wikimedia Commons** та **Openverse** (без API-ключів), завантаження з дедуплікацією SHA-256 та опціональний авто-опис через BLIP
- `src/training/` — скрипт навчання LoRA (`fp16`, `gradient_checkpointing`, 8-bit AdamW)
- `src/inference/` — генератор відео (`AnimateDiff` + `StableVideoDiffusion`)
- `app.py` — веб-інтерфейс на **Gradio**
- `notebooks/colab_video_ai.ipynb` — готовий ноутбук для Google Colab

## Швидкий старт у Google Colab
1. Завантажте папку `video-ai-pipeline` на ваш Google Drive.
2. Відкрийте `notebooks/colab_video_ai.ipynb` у Google Colab та оберіть **Runtime → Change runtime type → T4 GPU**.
3. Виконайте комірки по черзі (або запустіть `python app.py` для веб-інтерфейсу).

## Локальний запуск збору фото (працює і без GPU)
```bash
pip install requests Pillow tqdm pydantic
python scripts/run_pipeline.py collect --query "mountain waterfall" --max-images 30
```
