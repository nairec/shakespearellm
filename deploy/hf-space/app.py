"""Gradio entry point for serving lil-Shakespeare on Hugging Face ZeroGPU."""

import math
import os

import spaces
import gradio as gr
from huggingface_hub import hf_hub_download

from slmx_inference import load_checkpoint


CHECKPOINT = "lil-Shakespeare.best.bin"
MAX_NEW_TOKENS = 96
TOP_K = 20
MAX_PROMPT_BYTES = 4096

checkpoint_path = hf_hub_download(
    repo_id=os.environ["MODEL_ID"],
    filename=CHECKPOINT,
    token=os.environ.get("HF_TOKEN"),
)
model = load_checkpoint(checkpoint_path).to("cuda")


@spaces.GPU(duration=30)
def generate(prompt, temperature=0.8):
    if not isinstance(prompt, str) or not prompt.strip():
        raise gr.Error("Escribe un comienzo en inglés.")
    if len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
        raise gr.Error("El texto es demasiado largo. Acorta el comienzo.")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0.1 <= temperature <= 1.5:
        raise gr.Error("La temperatura debe estar entre 0,1 y 1,5.")
    yield from model.stream_generate(
        prompt, max_new_tokens=MAX_NEW_TOKENS, temperature=temperature, top_k=TOP_K
    )


with gr.Blocks() as demo:
    prompt = gr.Textbox(label="Comienzo", value="My lord, the battle is lost.", lines=4)
    temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperatura")
    continuation = gr.Textbox(label="Continuación", lines=8, interactive=False)
    gr.Button("Probar").click(
        fn=generate, inputs=[prompt, temperature], outputs=continuation, api_name="generate"
    )


if __name__ == "__main__":
    demo.queue().launch()
