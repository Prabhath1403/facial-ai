#!/usr/bin/env python3
"""
Upload best_model.pth to Hugging Face Model Hub.

Usage:
    python3 upload_to_huggingface.py
"""

import sys
import os
from huggingface_hub import HfApi, create_repo, login

def upload():
    print("=" * 60)
    print("  Upload best_model.pth to Hugging Face Model Hub")
    print("=" * 60)

    model_file = "best_model.pth"
    if not os.path.exists(model_file):
        print(f"Error: {model_file} not found in current directory.")
        sys.exit(1)

    print("\nGet your Hugging Face Write Token from: https://huggingface.co/settings/tokens")
    hf_token = input("Enter your Hugging Face Token (write access): ").strip()
    if not hf_token:
        print("Token is required.")
        sys.exit(1)

    username = input("Enter your Hugging Face Username (e.g. Prabhath1403): ").strip()
    repo_name = input("Enter new model repo name [default: auraderm-efficientnetv2]: ").strip()
    if not repo_name:
        repo_name = "auraderm-efficientnetv2"

    repo_id = f"{username}/{repo_name}"

    print(f"\n1. Creating model repository '{repo_id}' on Hugging Face...")
    try:
        create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, token=hf_token)
        print(f"   ✓ Repository ready: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"   Failed to create repo: {e}")
        sys.exit(1)

    print(f"\n2. Uploading {model_file} (203 MB)... Please wait...")
    try:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=model_file,
            path_in_repo=model_file,
            repo_id=repo_id,
            token=hf_token,
        )
        print(f"\n✅ UPLOAD SUCCESSFUL!")
        print(f"   Model URL: https://huggingface.co/{repo_id}/blob/main/{model_file}")
        print("\nNext Steps:")
        print(f"Add the following to your .env file:")
        print(f"HF_MODEL_REPO={repo_id}")
        print("HF_MODEL_FILENAME=best_model.pth")
    except Exception as e:
        print(f"   ✗ Upload failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    upload()
