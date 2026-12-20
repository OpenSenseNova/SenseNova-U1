"""Expand a text-to-image prompt locally with SenseNova-U1.6-PE-T2I."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path", help="Hugging Face model ID or local PE directory (default: SenseNova-U1.6-PE-T2I)."
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    args = parser.parse_args()
    from sensenova_u1.prompt_enhance import DEFAULT_PE_MODEL, enhance_prompts

    try:
        enhanced = enhance_prompts(
            [args.prompt], args.model_path or DEFAULT_PE_MODEL, max_new_tokens=args.max_new_tokens
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(enhanced[0])


if __name__ == "__main__":
    main()
