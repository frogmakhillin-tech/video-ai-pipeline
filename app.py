"""Gradio Web UI for collecting open-source photos, training LoRA, and generating videos."""
from pathlib import Path
import gradio as gr

from src.config import CollectorConfig, TrainConfig, VideoGenConfig
from src.collector import collect_and_download
from src.collector.captioner import auto_caption_dataset
from src.training import train_lora
from src.inference import VideoGenerator


def ui_collect(query: str, max_images: int, use_wikimedia: bool, use_openverse: bool, auto_caption: bool) -> str:
    sources = []
    if use_wikimedia:
        sources.append("wikimedia")
    if use_openverse:
        sources.append("openverse")
    if not sources:
        return "Оберіть хоча б одне джерело (Wikimedia або Openverse)."

    cfg = CollectorConfig(query=query, max_images=int(max_images), sources=tuple(sources))
    stats = collect_and_download(cfg)
    msg = (
        f"Збір завершено для запиту '{stats['query']}':\n"
        f"- Знайдено кандидатів: {stats['candidates_found']}\n"
        f"- Збережено фото: {stats['saved']}\n"
        f"- Пропущено: {stats['skipped']}\n"
        f"- Папка: {stats['output_dir']}"
    )
    if auto_caption and stats["saved"] > 0:
        updated = auto_caption_dataset(Path(stats["output_dir"]), prefix=query)
        msg += f"\n- Авто-описи (BLIP) оновлено для {updated} фото."
    return msg


def ui_train(dataset_dir: str, output_dir: str, max_steps: int, lora_rank: int) -> str:
    cfg = TrainConfig(
        dataset_dir=Path(dataset_dir),
        output_dir=Path(output_dir),
        max_train_steps=int(max_steps),
        lora_rank=int(lora_rank),
        lora_alpha=int(lora_rank),
    )
    saved_path = train_lora(cfg)
    return f"Навчання LoRA завершено! Ваги збережено в: {saved_path}"


def ui_generate_t2v(prompt: str, lora_dir: str, lora_scale: float, num_frames: int, fps: int, seed: int) -> str:
    cfg = VideoGenConfig(
        lora_path=Path(lora_dir) if lora_dir.strip() else None,
        lora_scale=float(lora_scale),
        num_frames=int(num_frames),
        fps=int(fps),
        seed=int(seed),
    )
    gen = VideoGenerator(cfg)
    video_path = gen.generate_t2v(prompt=prompt)
    return str(video_path)


def ui_generate_i2v(image_file: str, motion_bucket: int, fps: int, seed: int) -> str:
    if not image_file:
        raise gr.Error("Завантажте початкове фото.")
    cfg = VideoGenConfig(fps=int(fps), seed=int(seed))
    gen = VideoGenerator(cfg)
    video_path = gen.generate_i2v(image_path=image_file, motion_bucket_id=int(motion_bucket))
    return str(video_path)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Open-Source Video AI (Colab T4)") as demo:
        gr.Markdown("# Open-Source Video AI\nЗбір фото з відкритих джерел + навчання LoRA + генерація відео (AnimateDiff / SVD)")

        with gr.Tab("1. Збір фото"):
            query_in = gr.Textbox(label="Пошуковий запит (англійською краще)", value="mountain waterfall nature")
            max_imgs = gr.Slider(10, 200, value=60, step=10, label="Максимум фото")
            with gr.Row():
                chk_wiki = gr.Checkbox(value=True, label="Wikimedia Commons")
                chk_open = gr.Checkbox(value=True, label="Openverse")
                chk_cap = gr.Checkbox(value=False, label="Авто-опис BLIP (GPU/CPU)")
            btn_collect = gr.Button("Зібрати датасет", variant="primary")
            collect_out = gr.Textbox(label="Результат", lines=6)
            btn_collect.click(ui_collect, [query_in, max_imgs, chk_wiki, chk_open, chk_cap], collect_out)

        with gr.Tab("2. Навчання на безкоштовному GPU"):
            ds_dir = gr.Textbox(label="Папка датасету", value="data/raw")
            out_dir = gr.Textbox(label="Куди зберегти LoRA", value="checkpoints/lora")
            steps_in = gr.Slider(100, 2000, value=600, step=100, label="Кроки навчання (600 ≈ 15-20 хв на T4)")
            rank_in = gr.Slider(4, 32, value=16, step=4, label="LoRA Rank")
            btn_train = gr.Button("Запустити навчання LoRA", variant="primary")
            train_out = gr.Textbox(label="Статус навчання")
            btn_train.click(ui_train, [ds_dir, out_dir, steps_in, rank_in], train_out)

        with gr.Tab("3. Генерація відео (Text-to-Video)"):
            prompt_in = gr.Textbox(label="Промпт", value="mountain waterfall flowing in sunlight, cinematic, 4k")
            lora_in = gr.Textbox(label="Шлях до LoRA (або порожньо)", value="checkpoints/lora")
            with gr.Row():
                lora_scale_in = gr.Slider(0.0, 1.5, value=0.8, step=0.1, label="Сила LoRA")
                frames_in = gr.Slider(8, 24, value=16, step=4, label="Кадрів")
                fps_in = gr.Slider(4, 16, value=8, step=1, label="FPS")
                seed_in = gr.Number(value=42, label="Seed")
            btn_t2v = gr.Button("Згенерувати відео (AnimateDiff)", variant="primary")
            t2v_video = gr.Video(label="Згенероване відео")
            btn_t2v.click(ui_generate_t2v, [prompt_in, lora_in, lora_scale_in, frames_in, fps_in, seed_in], t2v_video)

        with gr.Tab("4. Анімація фото (Image-to-Video)"):
            img_in = gr.Image(type="filepath", label="Вхідне фото")
            with gr.Row():
                motion_in = gr.Slider(20, 220, value=127, step=5, label="Інтенсивність руху")
                i2v_fps = gr.Slider(4, 16, value=8, step=1, label="FPS")
                i2v_seed = gr.Number(value=42, label="Seed")
            btn_i2v = gr.Button("Анімувати фото (SVD)", variant="primary")
            i2v_video = gr.Video(label="Результат")
            btn_i2v.click(ui_generate_i2v, [img_in, motion_in, i2v_fps, i2v_seed], i2v_video)

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(share=True)
