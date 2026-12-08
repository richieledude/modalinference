# Qwen4-35B-A3B Inference Endpoints on Modal

Serve the **Qwen/Qwen4-35B-A3B** model (a ~35B-parameter MoE with 3B active parameters) as an **OpenAI-compatible HTTP endpoint on [Modal](https://modal.com)**, with two deployment options:

- **`vllm_inference.py`** — full-precision **BF16** serving with [vLLM](https://github.com/vllm-project/vllm) on one **NVIDIA H200** GPU. Adapted from [Modal's vLLM inference example](https://modal.com/docs/examples/vllm_inference), with the serving configuration taken from [vLLM's Qwen4 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=h200&variant=bf16).
- **`llama_cpp_inference.py`** — quantized serving with **llama.cpp** on one **NVIDIA L40S** GPU, using the ISTA-DASLab GGUF conversion (IQ3_S weights + Q8_0 n-gram table). This is the cheaper option.

Both endpoints expose OpenAI-compatible `/v1/chat/completions` and `/v1/models` APIs, serve the model under the alias `llm`, support Qwen4 reasoning-effort control (`xhigh`/`high`/`low`/`off`) and tool calling, and use MTP speculative decoding for faster generation. Model weights are pinned to a specific Hugging Face revision and cached in persistent Modal Volumes so restarts don't re-download them.

## Files

| File | Purpose |
|---|---|
| `vllm_inference.py` | Modal app: H200 vLLM server, model config, persistent caches, smoke test |
| `llama_cpp_inference.py` | Modal app: L40S llama.cpp server, quantized GGUF model, smoke test |
| `client.py` | Example OpenAI Python SDK client for either endpoint |
| `requirements.txt` | Local Python dependencies (`modal`, `aiohttp`, `openai`) |
| `instructions.md` | Detailed setup and deployment notes for the vLLM deployment |

## Configuration highlights

### vLLM (H200, BF16)

- Dedicated `vllm/vllm-openai:qwen4` container image (required for Qwen4 support).
- Persistent Modal Volumes for Hugging Face weights and vLLM compilation artifacts.
- Prefix caching, NVFP4 KV cache, FP8 indexer KV, Qwen4 reasoning and tool-call parsers, MTP speculative decoding.
- The BF16 checkpoint has ~72.7 GB of GPU-resident weights plus a ~41 GB host-resident N-gram table; the first cold start downloads ~114 GB, so expect a long first boot.
- `FAST_BOOT = False` favors runtime performance; set it to `True` while iterating to skip Torch compilation and CUDA graph capture.

### llama.cpp (L40S, quantized)

- `ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1` image (first release with Qwen4 support).
- Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, IQ3_S shard + Q8_0 n-gram table (PLE), downloaded to a cached volume.
- Q4_0 KV cache with FlashAttention, 1M-token context, MTP draft decoding.

## Setup

Requires Python 3.11+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
modal setup
```

`modal setup` opens the authentication flow for your Modal account. Your workspace needs access to H200 GPUs (vLLM app) or L40S GPUs (llama.cpp app). Both models are public and ungated, so no Hugging Face token is needed.

## Run a smoke test

Starts a temporary server, waits for `/health`, and streams a test completion:

```bash
modal run vllm_inference.py
# or, with your own prompt:
modal run vllm_inference.py --content "Write a Python function that merges two sorted lists."

modal run llama_cpp_inference.py
```

The first run builds the container image and downloads the model — watch the Modal logs if startup fails.

## Deploy the persistent app

```bash
modal deploy vllm_inference.py
# or
modal deploy llama_cpp_inference.py
```

Modal prints a URL resembling:

```text
https://<workspace>--qwen4-vllm-inference-server.us-east.modal.direct
```

Save it without a trailing slash:

```bash
export MODAL_QWEN_URL="https://<workspace>--qwen4-vllm-inference-server.us-east.modal.direct"
```

## Call the endpoint

### Python client

```bash
python client.py --prompt "Explain quantum computing in simple terms."

# Or pass the URL directly:
python client.py \
  --url "$MODAL_QWEN_URL" \
  --prompt "Write a Python function that merges two sorted lists." \
  --reasoning-effort high
```

### curl

```bash
curl "$MODAL_QWEN_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llm",
    "messages": [
      {"role": "user", "content": "Explain quantum computing in simple terms."}
    ],
    "max_tokens": 2048,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "chat_template_kwargs": {
      "reasoning_effort": "high",
      "preserve_thinking": true
    }
  }'
```

List available model aliases:

```bash
curl "$MODAL_QWEN_URL/v1/models"
```

### Other OpenAI-compatible applications

- **Base URL:** `$MODAL_QWEN_URL/v1`
- **API key:** any non-empty placeholder such as `EMPTY` (the endpoint is currently public)
- **Model:** `llm`

## Cold starts and 503 responses

Modal Servers scale from zero automatically, but requests are **not queued** while the first container starts. A request that arrives when no container is active may return `503 Service Unavailable`; that request triggers startup, so clients should retry with backoff. The configured `scaledown_window` keeps an idle server alive for 15 minutes — good for demos, but for latency-sensitive production use consider `min_containers=1` (which keeps a GPU running and increases cost).

## Security and production notes

- **The endpoints are public and unauthenticated.** Anyone with the URL can use them and spend your Modal credits. Before exposing them to untrusted users, put them behind your own authenticated gateway or set `unauthenticated=False` and use [Modal proxy authentication](https://modal.com/docs/guide/webhook-proxy-auth).
- `--trust-remote-code` (vLLM) executes the model repository's custom tokenizer/processor code; the pinned revisions reduce the risk of unexpected changes.
- `target_concurrency` is a soft autoscaling target, not a hard request limit. Set `max_concurrency`/`max_containers` for stricter cost or load control.
- `--max-model-len auto` lets vLLM pick the largest context that fits; set an explicit limit for predictable memory use.
- `--disable-flashinfer-autotune` speeds startup; remove that flag if maximum prefill performance matters more than startup time.
- The model supports vision inputs and multimodal support is enabled; for text-only workloads, consult the Qwen4 vLLM recipe's **Text only** option before changing server flags.
- Running GPU containers incurs charges; H200 time is significantly more expensive than L40S time.

## Updating or changing the model

Checkpoints are pinned by `MODEL_REVISION` in each script. To intentionally update, replace the value with the full commit SHA from the model's Hugging Face repository and redeploy. If switching to `Qwen/Qwen4-35B-A3B-FP8` (vLLM) to reduce GPU memory use, revisit the model-specific flags and resource settings rather than changing only the model name.

```bash
modal deploy vllm_inference.py
modal deploy llama_cpp_inference.py
```
