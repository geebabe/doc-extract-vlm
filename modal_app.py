"""Modal deployment for the vLLM backend (Qwen3-VL-4B-Instruct on L4).

Workflow
--------
1. One-time setup (create the HF secret from a token with read access):

       modal secret create huggingface-secret HF_TOKEN=hf_xxx

2. (Optional but recommended) Pre-warm the model weights into the Volume so
   the first `modal deploy` boot doesn't have to download ~8GB inside the
   web-server startup window:

       modal run modal_app.py::download_model

3. Deploy the vLLM server:

       modal deploy modal_app.py

   Modal prints a URL like:
       https://<workspace>--ocr-vllm-qwen3vl4b-serve.modal.run

4. Point the existing FastAPI service at it. In `.env`:

       VLLM_BASE_URL="https://<workspace>--ocr-vllm-qwen3vl4b-serve.modal.run/v1"
       VLLM_MODEL_NAME="Qwen/Qwen3-VL-4B-Instruct"
       VLLM_API_KEY="none"

   Then run FastAPI + UI locally as usual (`uvicorn src.main:app ...`).

L4 memory notes
---------------
L4 has 24GB VRAM and native bf16 (Ada, SM 8.9). Qwen3-VL-4B bf16 weights are
~8GB, leaving ~14–15GB for KV cache and activations:
  - dtype bfloat16              (native on Ada; matches the model's training)
  - max-model-len 8192          (room to grow; raise to 16384 if you confirm headroom)
  - max-num-seqs 4              (matches the FastAPI semaphore in src/core/config.py)
  - gpu-memory-utilization 0.90
  - CUDA graphs enabled (no --enforce-eager) for faster decode on Ada
If you OOM, drop max-model-len first, then max-num-seqs.
"""
import modal

MODEL_NAME = "Qwen/Qwen3-VL-4B-Instruct"
VLLM_PORT = 8000
MINUTES = 60

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git")
    .pip_install(
        "vllm",
        "huggingface_hub[hf_transfer]>=0.32.0",
        "transformers>=4.49.0",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    })
)

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("ocr-vllm-qwen3vl4b-l4")


@app.function(
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * MINUTES,
)
def download_model():
    """Pre-warm the HF cache volume so the first server cold start is fast."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_NAME, ignore_patterns=["*.pt", "*.bin"])
    hf_cache_vol.commit()
    print(f"Cached {MODEL_NAME} into the hf-cache volume.")


@app.function(
    image=vllm_image,
    gpu="L4",
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * MINUTES,
    scaledown_window=15 * MINUTES,
)
@modal.concurrent(max_inputs=4)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * MINUTES)
def serve():
    import subprocess

    cmd = (
        f"vllm serve {MODEL_NAME} "
        f"--host 0.0.0.0 --port {VLLM_PORT} "
        f"--max-model-len 8192 "
        f"--max-num-seqs 4 "
        f"--gpu-memory-utilization 0.90 "
        f"--dtype bfloat16 "
        f"--trust-remote-code"
    )
    subprocess.Popen(cmd, shell=True)
