"""Expand a text-to-image prompt locally with SenseNova-U1.6-PE-T2I."""

import argparse


def main() -> None:
    from sensenova_u1.prompt_enhance import (
        DEFAULT_PE_MAX_NEW_TOKENS,
        DEFAULT_PE_MODEL,
        DEFAULT_PE_SEED,
        DEFAULT_PE_TEMPERATURE,
        DEFAULT_PE_TOP_K,
        DEFAULT_PE_TOP_P,
        enhance_prompts,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path", help="Hugging Face model ID or local PE directory (default: SenseNova-U1.6-PE-T2I)."
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_PE_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_PE_SEED)
    parser.add_argument("--temperature", type=float, default=DEFAULT_PE_TEMPERATURE)
    parser.add_argument("--top_k", type=int, default=DEFAULT_PE_TOP_K)
    parser.add_argument("--top_p", type=float, default=DEFAULT_PE_TOP_P)
    args = parser.parse_args()

    try:
        enhanced = enhance_prompts(
            [args.prompt],
            args.model_path or DEFAULT_PE_MODEL,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(enhanced[0])


if __name__ == "__main__":
    main()
