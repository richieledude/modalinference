"""Serve Qwen4-35B-A3B with llama.cpp on one Modal L40S GPU.

The ISTA-DASLab repository does not provide a full-model Q8_0 quant. This uses
its highest-bit-width IQ3_S model shard together with its Q8_0 n-gram table.
The endpoint exposes OpenAI-compatible /v1/chat/completions and /v1/models APIs.

Test with:    modal run llama_cpp_inference.py
Deploy with:  modal deploy llama_cpp_inference.py
"""

import json
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

import aiohttp
import modal

# v1.1.1 is the first llama.cpp release with Qwen4 support. The CUDA image is
# required for GPU offload; the regular server image is CPU-only.
llama_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1", add_python="3.12"
    )
    .entrypoint([])
    .pip_install("huggingface_hub[hf_xet]>=1.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

MODEL_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
# Pin the checkpoint so model updates do not silently change deployments.
MODEL_REVISION = "5ad37d0645bfce69cab202c1077fad1243e25bed"
MODEL_FILE = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
NGRAM_FILE = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
SERVED_MODEL_NAME = "llm"

CACHE_PATH = "/cache"
MODEL_PATH = f"{CACHE_PATH}/{MODEL_FILE}"
NGRAM_PATH = f"{CACHE_PATH}/{NGRAM_FILE}"
cache_vol = modal.Volume.from_name("qwen4-llama-cpp-cache", create_if_missing=True)

app = modal.App("qwen4-llama-cpp-inference")

N_GPU = 1
N_SLOTS = 1
CONTEXT_PER_SLOT = 1024 * 1024  # Qwen4's full trained context length.
MINUTES = 60
LLAMA_PORT = 8000
ROUTING_REGION = "us-east"


@app.server(
    image=llama_image,
    gpu=f"L40S:{N_GPU}",
    cpu=8,
    memory=48 * 1024,  # MiB; embeddings and llama.cpp runtime use host RAM.
    scaledown_window=15 * MINUTES,
    startup_timeout=30 * MINUTES,  # First start downloads about 38 GB.
    exit_grace_period=30,
    volumes={CACHE_PATH: cache_vol},
    port=LLAMA_PORT,
    routing_region=ROUTING_REGION,
    target_concurrency=N_SLOTS,
    unauthenticated=True,  # Public endpoint: add your own auth before production use.
)
class Server:
    @modal.enter()
    def start(self):
        from huggingface_hub import hf_hub_download

        for filename in (MODEL_FILE, NGRAM_FILE):
            print(f"Downloading or reusing cached {filename}", flush=True)
            hf_hub_download(
                repo_id=MODEL_REPO,
                filename=filename,
                revision=MODEL_REVISION,
                local_dir=CACHE_PATH,
            )

        cmd = [
            "/app/llama-server",
            "--model",
            MODEL_PATH,
            # Load the shared Q8_0 table directly instead of renaming it to
            # the model's otherwise-auto-discovered second shard.
            "--ple",
            NGRAM_PATH,
            "--alias",
            SERVED_MODEL_NAME,
            "--host",
            "0.0.0.0",
            "--port",
            str(LLAMA_PORT),
            "--n-gpu-layers",
            "99",  # Offload all model layers that llama.cpp can place on GPU.
            "--parallel",
            str(N_SLOTS),
            "--ctx-size",
            str(N_SLOTS * CONTEXT_PER_SLOT),  # Total context across all slots.
            # Q4_0 K/V keeps the 1M-token cache small and uses llama.cpp's
            # compiled Q4_0/Q4_0 FlashAttention kernel on the L40S.
            "--cache-type-k",
            "q4_0",
            "--cache-type-v",
            "q4_0",
            "--batch-size",
            "2048",
            "--ubatch-size",
            "512",
            "--flash-attn",
            "on",
            "--jinja",
            "--reasoning-effort",
            "high",
            # Use Qwen4's built-in multi-token-prediction layer as the draft.
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "3",
            "--metrics",
            "--no-ui",
        ]

        print("Starting llama.cpp:", *cmd, flush=True)
        self.process = subprocess.Popen(cmd, start_new_session=True)
        wait_ready(self.process)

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


def wait_ready(process: subprocess.Popen, timeout=10 * MINUTES):
    """Wait for llama-server's health endpoint, failing fast if it exits."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (returncode := process.poll()) is not None:
            raise RuntimeError(f"llama-server exited with code {returncode}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=5
            ) as response:
                if response.status == 200:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code != 503:  # Model is still loading.
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2)
    raise TimeoutError(f"llama-server did not become healthy within {timeout} seconds")


@app.local_entrypoint()
async def test(test_timeout=30 * MINUTES, content=None, twice=False):
    """Start a test server, wait for health, and send a streaming request."""
    import asyncio

    url = await Server.get_url.aio()
    if content is None:
        content = "Explain the singular value decomposition."

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content},
    ]

    async with aiohttp.ClientSession(base_url=url) as session:
        print(f"Running health check for server at {url}")
        deadline = time.monotonic() + test_timeout
        while time.monotonic() < deadline:
            try:
                async with session.get(
                    "/health", timeout=aiohttp.ClientTimeout(total=60)
                ) as resp:
                    if resp.status == 200:
                        break
                    if resp.status != 503:
                        body = await resp.text()
                        raise RuntimeError(
                            f"Health check failed: HTTP {resp.status}: {body}"
                        )
            except aiohttp.ClientError:
                # The proxy/container can also refuse connections during startup.
                pass
            await asyncio.sleep(2)
        else:
            raise TimeoutError(f"Server did not become healthy within {test_timeout} seconds")

        print(f"Server is healthy at {url}")
        await _send_request(session, SERVED_MODEL_NAME, messages)
        if twice:
            messages.append(
                {"role": "user", "content": "Now explain it to a five-year-old."}
            )
            await _send_request(session, SERVED_MODEL_NAME, messages)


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
        "reasoning_effort": "high",
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}

    async with session.post(
        "/v1/chat/completions", json=payload, headers=headers
    ) as resp:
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
