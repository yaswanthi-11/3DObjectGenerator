import argparse
import os
import sys
import time
from pathlib import Path

import torch
from diffusers import ShapEPipeline
from diffusers.utils import export_to_gif
from dotenv import load_dotenv

def main():
    if not load_dotenv():
        print("Note: No .env file found. Ensure HF_TOKEN is set in your environment variables.")

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_id = "openai/shap-e"
    hf_token = os.getenv("HF_TOKEN")

    if not hf_token:
        print("Warning: HF_TOKEN is missing. Proceeding with unauthenticated requests.")

    try:
        pipe = ShapEPipeline.from_pretrained(
            ckpt_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            token=hf_token
        )
        pipe = pipe.to(device)
    except Exception as e:
        print(f"\n[Error] Failed to load the model: {e}")
        if "401" in str(e):
            print("Check if your HF_TOKEN is valid and has 'Read' permissions.")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Generate a 3D model GIF from a text prompt.")
    parser.add_argument("--prompt", type=str, help="The description of the object to generate.")
    args = parser.parse_args()

    prompt = args.prompt or input("Enter object description: ")
    print(f"Generating 3D model for: '{prompt}'...")

    output = pipe(
        prompt,
        guidance_scale=15.0,
        num_inference_steps=64,
    )
    
    # ShapEPipeline returns a list of lists of images (frames for each generated object)
    frames = output.images[0]

    timestamp = int(time.time())
    gif_path = export_to_gif(frames, str(output_dir / f"generated_{timestamp}.gif"))

    print(f"Success! Generated file at: {gif_path}")

if __name__ == "__main__":
    main()