import torch
from diffusers import FluxPipeline
import time

print("Loading FLUX.1-schnell pipeline...")
# Load the model directly to the GPU in bfloat16 precision
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell", 
    torch_dtype=torch.bfloat16,
    token=""
).to("cuda")

prompt = "A high-tech cyberpunk cat wearing glowing neon goggles, typing on a mechanical keyboard in a dark room."

print(f"\nPrompt: '{prompt}'")
print("Starting generation (4 steps)...")

# Start the stopwatch
start_time = time.time()

# Generate the image!
image = pipe(
    prompt,
    guidance_scale=0.0,
    num_inference_steps=4,
    max_sequence_length=256,
    generator=torch.Generator("cuda").manual_seed(42)
).images[0]

# Stop the stopwatch
end_time = time.time()

# Save the result
save_path = "flux_test_cat.png"
image.save(save_path)

print(f"\nSUCCESS! 🚀")
print(f"Time taken: {end_time - start_time:.2f} seconds")
print(f"Image saved to: {save_path}")
