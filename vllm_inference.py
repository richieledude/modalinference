"""Serve Qwen/Qwen4-35B-A3B with vLLM on Modal.

Based on Modal's vllm_inference example and vLLM's Qwen4 serving recipe.
The endpoint exposes OpenAI-compatible /v1/chat/completions and /v1/models APIs.
"""

import json
import subprocess
from typing import Any

import aiohttp
import modal

# Qwen4 support currently requires this dedicated vLLM image rather than the
# standard vLLM release used by Modal's Gemma example.
vllm_image = (
    # This image keeps Python 3.14 in /opt/venv. Setting add_python explicitly
    # avoids Modal's external-image Python auto-detection failure.
    modal.Image.from_registry("vllm/vllm-openai:qwen4", add_python="3.14")
    .entrypoint([])
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_LOG_STATS_INTERVAL": "1",
            "VLLM_USE_RUST_FRONTEND": "1",
        }
    )
)

MODEL_NAME = "Qwen/Qwen4-35B-A3B"
# Pin the checkpoint so model updates do not silently change deployments.
MODEL_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

hf_cache_vol = modal.Volume.from_name("qwen4-huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("qwen4-vllm-cache", create_if_missing=True)

# False favors generation performance; True disables compilation/CUDA graphs to
# reduce startup time while iterating. JIT artifacts are cached either way.
FAST_BOOT = False

app = modal.App("qwen4-vllm-inference")

N_GPU = 1
MINUTES = 60
VLLM_PORT = 8000
ROUTING_REGION = "us-east"


@app.server(
    image=vllm_image,
    gpu=f"H200:{N_GPU}",
    cpu=16,
    # The BF16 N-gram table alone needs about 41 GB of host RAM.
    memory=96 * 1024,  # MiB
    scaledown_window=15 * MINUTES,
    startup_timeout=20 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    port=VLLM_PORT,
    routing_region=ROUTING_REGION,
    target_concurrency=16,  # Soft autoscaling target; tune for your workload.
    unauthenticated=True,  # Public endpoint: add your own auth before production use.
)
class Server:
    @modal.enter()
    def start(self):
        cmd = [
            "vllm",
            "serve",
            MODEL_NAME,
            "--revision",
            MODEL_REVISION,
            "--served-model-name",
            MODEL_NAME,
            "llm",
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--trust-remote-code",
            "--enable-prefix-caching",
            "--tensor-parallel-size",
            str(N_GPU),
            "--max-model-len",
            "auto",
            "--disable-flashinfer-autotune",
            "--kv-cache-dtype",
            "nvfp4",
            "--attention-config.indexer_kv_dtype",
            "fp8",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen4",
            "--reasoning-parser",
            "qwen4",
            "--speculative-config",
            json.dumps(
                {
                    "method": "mtp",
                    "num_speculative_tokens": 3,
                    "index_share_for_mtp_iteration": True,
                }
            ),
            "--enforce-eager" if FAST_BOOT else "--no-enforce-eager",
        ]

        print("Starting vLLM:", *cmd, flush=True)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self):
        process = getattr(self, "process", None)
        if process is None:
            return
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@app.local_entrypoint()
async def test(test_timeout=25 * MINUTES, content=None, twice=False):
    """Start a test server, wait for health, and send a streaming request."""
    import asyncio
    import time

    url = await Server.get_url.aio()
    if content is None:
        content = "Explain the singular value decomposition."

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content},
    ]

    async with aiohttp.ClientSession(base_url=url) as session:
        print(f"Running health check for server at {url}")
        deadline = time.time() + test_timeout - MINUTES
        while time.time() < deadline:
            try:
                async with session.get(
                    "/health", timeout=aiohttp.ClientTimeout(total=60)
                ) as resp:
                    if resp.status == 200:
                        break
                    if resp.status != 503:
                        body = await resp.text()
                        raise RuntimeError(f"Health check failed: HTTP {resp.status}: {body}")
            except aiohttp.ClientError:
                # The proxy/container can also refuse connections during startup.
                pass
            await asyncio.sleep(2)
        else:
            raise TimeoutError(f"Server did not become healthy within {test_timeout} seconds")

        print(f"Server is healthy at {url}")
        await _send_request(session, "llm", messages)
        if twice:
            messages.append({"role": "user", "content": "Now explain it to a five-year-old."})
            await _send_request(session, "llm", messages)


async def _send_request(
    session: aiohttp.ClientSession, model: str, messages: list[dict[str, Any]]
) -> None:
    payload: dict[str, Any] = {
        "messages": messages,
        "model": model,
        "stream": True,
        "max_tokens": 2048,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {
            "reasoning_effort": "high",
            "preserve_thinking": True,
        },
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}

    async with session.post("/v1/chat/completions", json=payload, headers=headers) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line or line == "data: [DONE]":
                continue
            if line.startswith("data: "):
                line = line[len("data: ") :]

            chunk = json.loads(line)
            if chunk.get("object") != "chat.completion.chunk" or not chunk.get("choices"):
                continue
            delta = chunk["choices"][0]["delta"]
            content = (
                delta.get("content")
                or delta.get("reasoning")
                or delta.get("reasoning_content")
            )
            if content:
                print(content, end="", flush=True)
    print()
