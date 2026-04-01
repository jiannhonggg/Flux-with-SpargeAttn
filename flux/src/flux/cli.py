import os
import re
import time
from dataclasses import dataclass
from glob import iglob

import torch
from fire import Fire
from transformers import pipeline

from flux.sampling import denoise, get_noise, get_schedule, prepare, unpack
from flux.util import (
    check_onnx_access_for_trt,
    configs,
    load_ae,
    load_clip,
    load_flow_model,
    load_t5,
    save_image,
)

import pandas as pd
import csv
from einops import rearrange
from PIL import Image


NSFW_THRESHOLD = 0.85


@dataclass
class SamplingOptions:
    prompt: str
    width: int
    height: int
    num_steps: int
    guidance: float
    seed: int | None


def parse_prompt(options: SamplingOptions) -> SamplingOptions | None:
    user_question = "Next prompt (write /h for help, /q to quit and leave empty to repeat):\n"
    usage = (
        "Usage: Either write your prompt directly, leave this field empty "
        "to repeat the prompt or write a command starting with a slash:\n"
        "- '/w <width>' will set the width of the generated image\n"
        "- '/h <height>' will set the height of the generated image\n"
        "- '/s <seed>' sets the next seed\n"
        "- '/g <guidance>' sets the guidance (flux-dev only)\n"
        "- '/n <steps>' sets the number of steps\n"
        "- '/q' to quit"
    )

    while (prompt := input(user_question)).startswith("/"):
        if prompt.startswith("/w"):
            if prompt.count(" ") != 1:
                print(f"Got invalid command '{prompt}'\n{usage}")
                continue
            _, width = prompt.split()
            options.width = 16 * (int(width) // 16)
            print(
                f"Setting resolution to {options.width} x {options.height} "
                f"({options.height * options.width / 1e6:.2f}MP)"
            )
        elif prompt.startswith("/h"):
            if prompt.count(" ") != 1:
                print(f"Got invalid command '{prompt}'\n{usage}")
                continue
            _, height = prompt.split()
            options.height = 16 * (int(height) // 16)
            print(
                f"Setting resolution to {options.width} x {options.height} "
                f"({options.height * options.width / 1e6:.2f}MP)"
            )
        elif prompt.startswith("/g"):
            if prompt.count(" ") != 1:
                print(f"Got invalid command '{prompt}'\n{usage}")
                continue
            _, guidance = prompt.split()
            options.guidance = float(guidance)
            print(f"Setting guidance to {options.guidance}")
        elif prompt.startswith("/s"):
            if prompt.count(" ") != 1:
                print(f"Got invalid command '{prompt}'\n{usage}")
                continue
            _, seed = prompt.split()
            options.seed = int(seed)
            print(f"Setting seed to {options.seed}")
        elif prompt.startswith("/n"):
            if prompt.count(" ") != 1:
                print(f"Got invalid command '{prompt}'\n{usage}")
                continue
            _, steps = prompt.split()
            options.num_steps = int(steps)
            print(f"Setting number of steps to {options.num_steps}")
        elif prompt.startswith("/q"):
            print("Quitting")
            return None
        else:
            if not prompt.startswith("/h"):
                print(f"Got invalid command '{prompt}'\n{usage}")
            print(usage)
    if prompt != "":
        options.prompt = prompt
    return options


@torch.inference_mode()
def main(
    name: str = "flux-dev-krea",
    width: int = 1360,
    height: int = 768,
    seed: int | None = None,
    prompt: str = (
        "a photo of a forest with mist swirling around the tree trunks. The word "
        '"FLUX" is painted over it in big, red brush strokes with visible texture'
    ),
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_steps: int | None = None,
    loop: bool = False,
    guidance: float = 2.5,
    offload: bool = False,
    output_dir: str = "output",
    add_sampling_metadata: bool = True,
    trt: bool = False,
    trt_transformer_precision: str = "bf16",
    track_usage: bool = False,
):
    """
    Sample the flux model. Either interactively (set `--loop`) or run for a
    single image.

    Args:
        name: Name of the model to load
        height: height of the sample in pixels (should be a multiple of 16)
        width: width of the sample in pixels (should be a multiple of 16)
        seed: Set a seed for sampling
        output_name: where to save the output image, `{idx}` will be replaced
            by the index of the sample
        prompt: Prompt used for sampling
        device: Pytorch device
        num_steps: number of sampling steps (default 4 for schnell, 50 for guidance distilled)
        loop: start an interactive session and sample multiple times
        guidance: guidance value used for guidance distillation
        add_sampling_metadata: Add the prompt to the image Exif metadata
        trt: use TensorRT backend for optimized inference
        trt_transformer_precision: specify transformer precision for inference
        track_usage: track usage of the model for licensing purposes
    """

    prompt = prompt.split("|")
    if len(prompt) == 1:
        prompt = prompt[0]
        additional_prompts = None
    else:
        additional_prompts = prompt[1:]
        prompt = prompt[0]

    assert not (
        (additional_prompts is not None) and loop
    ), "Do not provide additional prompts and set loop to True"

    nsfw_classifier = pipeline("image-classification", model="Falconsai/nsfw_image_detection", device=device)

    if name not in configs:
        available = ", ".join(configs.keys())
        raise ValueError(f"Got unknown model name: {name}, chose from {available}")

    torch_device = torch.device(device)
    if num_steps is None:
        num_steps = 4 if name == "flux-schnell" else 50

    # allow for packing and conversion to latent space
    height = 16 * (height // 16)
    width = 16 * (width // 16)

    output_name = os.path.join(output_dir, "img_{idx}.jpg")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        idx = 0
    else:
        fns = [fn for fn in iglob(output_name.format(idx="*")) if re.search(r"img_[0-9]+\.jpg$", fn)]
        if len(fns) > 0:
            idx = max(int(fn.split("_")[-1].split(".")[0]) for fn in fns) + 1
        else:
            idx = 0

    if not trt:
        t5 = load_t5(torch_device, max_length=256 if name == "flux-schnell" else 512)
        clip = load_clip(torch_device)
        model = load_flow_model(name, device="cpu" if offload else torch_device)
        ae = load_ae(name, device="cpu" if offload else torch_device)
    else:
        # lazy import to make install optional
        from flux.trt.trt_manager import ModuleName, TRTManager

        # Check if we need ONNX model access (which requires authentication for FLUX models)
        onnx_dir = check_onnx_access_for_trt(name, trt_transformer_precision)

        trt_ctx_manager = TRTManager(
            trt_transformer_precision=trt_transformer_precision,
            trt_t5_precision=os.getenv("TRT_T5_PRECISION", "bf16"),
        )
        engines = trt_ctx_manager.load_engines(
            model_name=name,
            module_names={
                ModuleName.CLIP,
                ModuleName.TRANSFORMER,
                ModuleName.T5,
                ModuleName.VAE,
            },
            engine_dir=os.environ.get("TRT_ENGINE_DIR", "./engines"),
            custom_onnx_paths=onnx_dir or os.environ.get("CUSTOM_ONNX_PATHS", ""),
            trt_image_height=height,
            trt_image_width=width,
            trt_batch_size=1,
            trt_timing_cache=os.getenv("TRT_TIMING_CACHE_FILE", None),
            trt_static_batch=False,
            trt_static_shape=False,
        )

        ae = engines[ModuleName.VAE].to(device="cpu" if offload else torch_device)
        model = engines[ModuleName.TRANSFORMER].to(device="cpu" if offload else torch_device)
        clip = engines[ModuleName.CLIP].to(torch_device)
        t5 = engines[ModuleName.T5].to(device="cpu" if offload else torch_device)

    rng = torch.Generator(device="cpu")
    opts = SamplingOptions(
        prompt=prompt,
        width=width,
        height=height,
        num_steps=num_steps,
        guidance=guidance,
        seed=seed,
    )

    if loop:
        opts = parse_prompt(opts)

    while opts is not None:
        if opts.seed is None:
            opts.seed = rng.seed()
        print(f"Generating with seed {opts.seed}:\n{opts.prompt}")
        t0 = time.perf_counter()

        # prepare input
        x = get_noise(
            1,
            opts.height,
            opts.width,
            device=torch_device,
            dtype=torch.bfloat16,
            seed=opts.seed,
        )
        opts.seed = None
        if offload:
            ae = ae.cpu()
            torch.cuda.empty_cache()
            t5, clip = t5.to(torch_device), clip.to(torch_device)
        inp = prepare(t5, clip, x, prompt=opts.prompt)
        timesteps = get_schedule(opts.num_steps, inp["img"].shape[1], shift=(name != "flux-schnell"))

        # offload TEs to CPU, load model to gpu
        if offload:
            t5, clip = t5.cpu(), clip.cpu()
            torch.cuda.empty_cache()
            model = model.to(torch_device)

        # denoise initial noise
        x = denoise(model, **inp, timesteps=timesteps, guidance=opts.guidance)

        # offload model, load autoencoder to gpu
        if offload:
            model.cpu()
            torch.cuda.empty_cache()
            ae.decoder.to(x.device)

        # decode latents to pixel space
        x = unpack(x.float(), opts.height, opts.width)
        with torch.autocast(device_type=torch_device.type, dtype=torch.bfloat16):
            x = ae.decode(x)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        fn = output_name.format(idx=idx)
        print(f"Done in {t1 - t0:.1f}s. Saving {fn}")

        idx = save_image(
            nsfw_classifier, name, output_name, idx, x, add_sampling_metadata, prompt, track_usage=track_usage
        )

        if loop:
            print("-" * 80)
            opts = parse_prompt(opts)
        elif additional_prompts:
            next_prompt = additional_prompts.pop(0)
            opts.prompt = next_prompt
        else:
            opts = None

    if trt:
        trt_ctx_manager.stop_runtime()


## Batch inference --------------------------------------------------------------------------
def t2i_batch(
    name: str = "flux-schnell",
    width: int = 1024,
    height: int = 1024,
    num_steps: int = 4,
    guidance: float = 0.0,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    offload: bool = False,
):
    """FYP 512-Image Batch Generation with Hardware Monitoring"""
    
    MANIFEST_PATH = "../manifest_512.csv" 
    OUTPUT_DIR = "./results/Baseline_Flux_Standard_2Steps/"
    CSV_LOG_PATH = os.path.join(OUTPUT_DIR, "hardware_benchmarks.csv")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(CSV_LOG_PATH):
        with open(CSV_LOG_PATH, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "filename", "latency_per_step_sec", "total_time_sec", "peak_vram_gb"])

    # --- 1. LOAD MODELS ONCE ---
    print("Loading FLUX models into memory...")
    t5 = load_t5(device, max_length=256)
    clip = load_clip(device)
    model = load_flow_model(name, device="cpu" if offload else device)
    ae = load_ae(name, device="cpu" if offload else device)
    
    manifest = pd.read_csv(MANIFEST_PATH)
    print(f"--- Starting 512-image generation loop ---")

    # --- 2. THE GENERATION LOOP ---
    for index, row in manifest.iterrows():
        raw_id = row['image_id']
        prompt = row['caption']
        
        img_filename = str(raw_id).zfill(12) + ".png"
        save_path = os.path.join(OUTPUT_DIR, img_filename)

        if os.path.exists(save_path):
            print(f"[{index + 1}/512] SKIPPING: {img_filename} already exists.")
            continue

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start_time = time.time()

        # --- NATIVE FLUX INFERENCE ---
        with torch.no_grad():
            # 0. Generate Initial Noise on the GPU
            x = get_noise(
                1,
                height,
                width,
                device=torch.device(device),
                dtype=torch.bfloat16,
                seed=seed + index
            )

            # 1. Encode Text (Move TEs to GPU, then move them back to CPU)
            if offload:
                t5, clip = t5.to(device), clip.to(device)
            
            inp = prepare(t5=t5, clip=clip, img=x, prompt=prompt)
            timesteps = get_schedule(num_steps, inp["img"].shape[1], shift=(name != "flux-schnell"))
            
            # 2. Denoise (Move DiT Model to GPU, then move it back to CPU)
            if offload:
                t5, clip = t5.cpu(), clip.cpu()
                torch.cuda.empty_cache()
                model = model.to(device)
            
            x = denoise(model, **inp, timesteps=timesteps, guidance=guidance)
            
            # 3. Decode (Move Autoencoder to GPU, then move it back to CPU)
            x = unpack(x.float(), height, width)
            if offload:
                model = model.cpu()
                torch.cuda.empty_cache()
                ae = ae.to(device)
                
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                x = ae.decode(x)
                
            # Reset AE back to CPU for the next loop iteration
            if offload:
                ae = ae.cpu()
                torch.cuda.empty_cache()

        torch.cuda.synchronize()
        end_time = time.time()

        total_time = end_time - start_time
        step_latency = total_time / num_steps
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

        # --- SAVE IMAGE & METRICS ---
        # Convert tensor to PIL Image (Native Flux format)
        x = x.clamp(-1, 1)
        x = rearrange(x[0], "c h w -> h w c")
        img = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())
        img.save(save_path)

        with open(CSV_LOG_PATH, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([raw_id, img_filename, step_latency, total_time, peak_vram])

        print(f"[{index + 1}/512] SUCCESS: {img_filename} | Time: {total_time:.2f}s | VRAM: {peak_vram:.2f} GB")

    print("--- 512 Generation Loop Complete! ---")

## Resolution Latency Test ------------------------------------------------------------------
def resolution_test(
    name: str = "flux-schnell",
    num_steps: int = 4,
    guidance: float = 0.0,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    offload: bool = False,
    prompt: str = "a serene landscape with mountains and a lake at sunset",
):
    """Test latency per step across different resolutions with warm-up"""
    
    OUTPUT_DIR = "./results/Resolution_Latency_Test/"
    CSV_LOG_PATH = os.path.join(OUTPUT_DIR, "resolution_benchmarks.csv")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
 
    # Initialize CSV log
    if not os.path.exists(CSV_LOG_PATH):
        with open(CSV_LOG_PATH, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "resolution", "width", "height", "total_pixels", 
                "latency_per_step_sec", "total_time_sec", "peak_vram_gb", "status"
            ])
 
    # Test resolutions
    resolutions = [
        (512, 512),
        (1024, 1024),
        (2048, 2048),
        (3072, 3072),
        (4096, 4096)
    ]
 
    print("Loading FLUX models into memory...")
    t5 = load_t5(device, max_length=256 if name == "flux-schnell" else 512)
    clip = load_clip(device)
    model = load_flow_model(name, device="cpu" if offload else device)
    ae = load_ae(name, device="cpu" if offload else device)
    
    print(f"--- Starting Resolution Latency Test ---")
    print(f"Prompt: {prompt}")
    print(f"Steps: {num_steps}")
    print(f"Model: {name}\n")
 
    for width, height in resolutions:
        print(f"\n{'='*60}")
        print(f"Testing Resolution: {width}x{height} ({width*height/1e6:.2f}MP)")
        print(f"{'='*60}")
        
        # Generate 2 images: first is warm-up, second is measured
        for run_idx in range(2):
            is_warmup = (run_idx == 0)
            print(f"\n{'[WARM-UP]' if is_warmup else '[MEASURED]'} Run {run_idx + 1}/2")
            
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start_time = time.time()
 
            oom_during_decode = False
            denoise_time = None
            x_latent = None
 
            try:
                with torch.no_grad():
                    # Generate initial noise
                    x = get_noise(
                        1,
                        height,
                        width,
                        device=torch.device(device),
                        dtype=torch.bfloat16,
                        seed=seed + run_idx
                    )
 
                    # Encode text
                    if offload:
                        t5, clip = t5.to(device), clip.to(device)
                    
                    inp = prepare(t5=t5, clip=clip, img=x, prompt=prompt)
                    timesteps = get_schedule(num_steps, inp["img"].shape[1], shift=(name != "flux-schnell"))
                    
                    # Denoise - THIS IS WHERE SPARSE ATTENTION HAPPENS
                    if offload:
                        t5, clip = t5.cpu(), clip.cpu()
                        torch.cuda.empty_cache()
                        model = model.to(device)
                    
                    torch.cuda.synchronize()
                    denoise_start = time.time()
                    x = denoise(model, **inp, timesteps=timesteps, guidance=guidance)
                    torch.cuda.synchronize()
                    denoise_end = time.time()
                    denoise_time = denoise_end - denoise_start
                    
                    # Store denoising peak VRAM before decode
                    denoise_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    
                    # Decode - THIS IS WHERE OOM MIGHT HAPPEN
                    x = unpack(x.float(), height, width)
                    if offload:
                        model = model.cpu()
                        torch.cuda.empty_cache()
                        ae = ae.to(device)
                        
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
                        x = ae.decode(x)
                        
                    if offload:
                        ae = ae.cpu()
                        torch.cuda.empty_cache()
 
                torch.cuda.synchronize()
                end_time = time.time()
 
                total_time = end_time - start_time
                step_latency = denoise_time / num_steps
                peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
 
                # Only save and log the second (measured) run
                if not is_warmup:
                    # Save image
                    img_filename = f"{width}x{height}_measured.png"
                    save_path = os.path.join(OUTPUT_DIR, img_filename)
                    
                    x = x.clamp(-1, 1)
                    x = rearrange(x[0], "c h w -> h w c")
                    img = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())
                    img.save(save_path)
 
                    # Log metrics
                    with open(CSV_LOG_PATH, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            f"{width}x{height}", width, height, width*height,
                            step_latency, total_time, peak_vram, "success"
                        ])
 
                    print(f"✓ Saved: {img_filename}")
                    print(f"  Denoise Time: {denoise_time:.3f}s")
                    print(f"  Total Time: {total_time:.3f}s")
                    print(f"  Latency/Step: {step_latency:.3f}s")
                    print(f"  Peak VRAM: {peak_vram:.2f} GB")
                else:
                    print(f"  Warm-up complete: {total_time:.3f}s")
                    
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.synchronize()
                oom_during_decode = True
                
                # Still log the denoising metrics even if decode failed
                if not is_warmup and denoise_time is not None:
                    step_latency = denoise_time / num_steps
                    peak_vram = denoise_peak_vram
                    
                    # Log metrics with OOM flag
                    with open(CSV_LOG_PATH, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            f"{width}x{height}", width, height, width*height,
                            step_latency, denoise_time, peak_vram, "oom_during_decode"
                        ])
                    
                    print(f"⚠ OOM during decode, but denoising succeeded!")
                    print(f"  Denoise Time: {denoise_time:.3f}s")
                    print(f"  Latency/Step: {step_latency:.3f}s")
                    print(f"  Peak VRAM (denoise): {peak_vram:.2f} GB")
                    print(f"  Status: No image saved (OOM during VAE decode)")
                else:
                    print(f"⚠ OOM during warm-up: {str(e)}")
                
                # Clean up and continue to next resolution
                torch.cuda.empty_cache()
                if offload:
                    ae = ae.cpu()
                    model = model.cpu()
                    torch.cuda.empty_cache()
 
    print(f"\n{'='*60}")
    print("✓ Resolution Latency Test Complete!")
    print(f"Results saved to: {CSV_LOG_PATH}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    Fire({
        "t2i": main,
        "t2i_batch": t2i_batch,
        "resolution_test": resolution_test
    })