"""Small OpenAI-SDK client for the deployed Qwen4 Modal endpoint."""

import argparse
import os

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=os.environ.get("MODAL_QWEN_URL"),
        help="Modal Server URL (or set MODAL_QWEN_URL)",
    )
    parser.add_argument("--prompt", default="Explain quantum computing in simple terms.")
    parser.add_argument("--model", default="llm", help="Served model name (default: llm)")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--reasoning-effort",
        choices=["xhigh", "high", "low", "off"],
        default="high",
    )
    args = parser.parse_args()

    if not args.url:
        parser.error("provide --url or set MODAL_QWEN_URL")

    base_url = args.url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"

    client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=600.0)
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=0.95,
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {
                "reasoning_effort": args.reasoning_effort,
                "preserve_thinking": True,
            },
        },
    )

    message = response.choices[0].message
    reasoning = getattr(message, "reasoning", None) or getattr(
        message, "reasoning_content", None
    )
    if reasoning:
        print(f"\nReasoning:\n{reasoning}")
    print(f"\nAnswer:\n{message.content or ''}")


if __name__ == "__main__":
    main()
