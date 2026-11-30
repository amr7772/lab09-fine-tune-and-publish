"""Upload the model folder to a public model repo, and space/ to a Gradio Space.

Sign in first with `hf auth login` on your own computer. No token goes in code.

    python publish.py --model your-username/lakeshore-ticket-sorter
    python publish.py --model your-username/lakeshore-ticket-sorter \
        --space your-username/lakeshore-ticket-sorter-demo
"""

from __future__ import annotations

import argparse

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="username/model-name")
    parser.add_argument("--space", help="username/space-name (skip for fallback)")
    parser.add_argument("--model-dir", default="model")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(args.model, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(folder_path=args.model_dir, repo_id=args.model)
    print(f"Model: https://huggingface.co/{args.model}")

    if args.space:
        api.create_repo(
            args.space,
            repo_type="space",
            space_sdk="gradio",
            exist_ok=True,
            private=False,
        )
        api.upload_folder(folder_path="space", repo_id=args.space, repo_type="space")
        print(f"Space: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
