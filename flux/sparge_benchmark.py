import torch
import time
import math
from torch.nn.attention import SDPBackend, sdpa_kernel
from spas_sage_attn import spas_sage2_attn_meansim_cuda
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

def benchmark_attention(n_tokens, d_model=1024, n_heads=16, iterations=50):
    batch_size = 1
    head_dim = d_model // n_heads
    
    assert head_dim >= 16, f"head_dim must be >= 16, got {head_dim}."
    print(f"\n{'-'*60}\nBenchmarking: {n_tokens:,} tokens, {n_heads} heads, head_dim={head_dim}")
    
    # 1. Create Synthetic Tensors (PyTorch SDPA / Sparge format: B, H, S, D)
    q_bf16 = torch.randn(batch_size, n_heads, n_tokens, head_dim, device="cuda", dtype=torch.bfloat16)
    k_bf16 = torch.randn(batch_size, n_heads, n_tokens, head_dim, device="cuda", dtype=torch.bfloat16)
    v_bf16 = torch.randn(batch_size, n_heads, n_tokens, head_dim, device="cuda", dtype=torch.bfloat16)

    # Cast to FP8 for SpargeAttn
    q_fp8 = q_bf16.to(torch.float8_e4m3fn).contiguous()
    k_fp8 = k_bf16.to(torch.float8_e4m3fn).contiguous()
    v_fp8 = v_bf16.to(torch.float8_e4m3fn).contiguous()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # ==========================================
    # TEST 1: Math Attention (Legacy Boolean)
    # ==========================================
    math_legacy_time = float('inf')
    try:
        with torch.backends.cuda.sdp_kernel(enable_math=True, enable_flash=False, enable_mem_efficient=False):
            print("  [1/7] Running Math (Legacy Boolean)...")
            for _ in range(10):  
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            torch.cuda.synchronize()

            start_event.record()
            for _ in range(iterations):
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            end_event.record()
            torch.cuda.synchronize()
            math_legacy_time = start_event.elapsed_time(end_event) / iterations
    except Exception as e:
        print(f"    -> Math (Legacy) error: {e}")

    # ==========================================
    # TEST 2: Math Attention (Modern Enum)
    # ==========================================
    math_enum_time = float('inf')
    try:
        with sdpa_kernel(SDPBackend.MATH):
            print("  [2/7] Running Math (Modern Enum)...")
            for _ in range(10):  
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            torch.cuda.synchronize()

            start_event.record()
            for _ in range(iterations):
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            end_event.record()
            torch.cuda.synchronize()
            math_enum_time = start_event.elapsed_time(end_event) / iterations
    except Exception as e:
        print(f"    -> Math (Enum) error: {e}")

    # ==========================================
    # TEST 3: SpargeAttn TopK = 1.0 (Full attention baseline)
    # ==========================================
    print("  [3/7] Running SpargeAttn TopK=1.0 (Full Attention)...")
    for _ in range(10):  
        _ = spas_sage2_attn_meansim_topk_cuda(q_fp8, k_fp8, v_fp8, topk=1.0, is_causal=False)
    torch.cuda.synchronize()

    start_event.record()
    for _ in range(iterations):
        _ = spas_sage2_attn_meansim_topk_cuda(q_fp8, k_fp8, v_fp8, topk=1.0, is_causal=False)
    end_event.record()
    torch.cuda.synchronize()
    sparge_full_time = start_event.elapsed_time(end_event) / iterations

    # ==========================================
    # TEST 4: FlashAttention (Legacy Boolean)
    # ==========================================
    flash_legacy_time = float('inf')
    try:
        with torch.backends.cuda.sdp_kernel(enable_math=False, enable_flash=True, enable_mem_efficient=False):
            print("  [4/7] Running Flash (Legacy Boolean)...")
            for _ in range(10):  
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            torch.cuda.synchronize()

            start_event.record()
            for _ in range(iterations):
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            end_event.record()
            torch.cuda.synchronize()
            flash_legacy_time = start_event.elapsed_time(end_event) / iterations
    except Exception as e:
        print(f"    -> Flash (Legacy) error: {e}")

    # ==========================================
    # TEST 5: FlashAttention (Modern Enum)
    # ==========================================
    flash_enum_time = float('inf')
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            print("  [5/7] Running Flash (Modern Enum)...")
            for _ in range(10):  
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            torch.cuda.synchronize()

            start_event.record()
            for _ in range(iterations):
                _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
            end_event.record()
            torch.cuda.synchronize()
            flash_enum_time = start_event.elapsed_time(end_event) / iterations
    except Exception as e:
        print(f"    -> Flash (Enum) error: {e}")

    # ==========================================
    # TEST 6: PyTorch SDPA (Default - auto kernel selection)
    # ==========================================
    sdpa_auto_time = float('inf')
    try:
        print("  [6/7] Running SDPA Auto (Default)...")
        for _ in range(10):  
            _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
        torch.cuda.synchronize()

        start_event.record()
        for _ in range(iterations):
            _ = torch.nn.functional.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16)
        end_event.record()
        torch.cuda.synchronize()
        sdpa_auto_time = start_event.elapsed_time(end_event) / iterations
    except Exception as e:
        print(f"    -> SDPA Auto error: {e}")

    # ==========================================
    # TEST 7: SpargeAttn TopK = 0.3 (30% sparsity)
    # ==========================================
    print("  [7/7] Running SpargeAttn TopK=0.3 (30% Sparsity)...")
    for _ in range(10):  
        _ = spas_sage2_attn_meansim_topk_cuda(q_fp8, k_fp8, v_fp8, topk=0.3, is_causal=False)
    torch.cuda.synchronize()

    start_event.record()
    for _ in range(iterations):
        _ = spas_sage2_attn_meansim_topk_cuda(q_fp8, k_fp8, v_fp8, topk=0.3, is_causal=False)
    end_event.record()
    torch.cuda.synchronize()
    sparge_topk03_time = start_event.elapsed_time(end_event) / iterations

    return {
        'n_tokens': n_tokens,
        'math_legacy_time': math_legacy_time,
        'math_enum_time': math_enum_time,
        'sparge_full_time': sparge_full_time,
        'flash_legacy_time': flash_legacy_time,
        'flash_enum_time': flash_enum_time,
        'sdpa_auto_time': sdpa_auto_time,
        'sparge_topk03_time': sparge_topk03_time,
    }

# =====================================================================
# Execution
# =====================================================================
print("="*160)
print("7-Way Kernel Benchmark: Legacy vs Modern PyTorch Context Managers")
print("="*160)

resolutions = [4096, 16384, 65536, 147456, 262144]
results = []

for n in resolutions:
    try:
        result = benchmark_attention(n, d_model=1024, n_heads=16, iterations=50)
        results.append(result)
    except Exception as e:
        print(f"  ✗ Fatal fail for {n} tokens: {e}")

print("\n" + "="*160)
print("Summary Table (Time in ms)")
print("="*160)
print(f"{'Tokens':>10} | {'Math(Old)':>10} | {'Math(New)':>10} | {'TopK=1.0':>10} | {'Flash(Old)':>10} | {'Flash(New)':>10} | {'SDPA Auto':>10} | {'TopK=0.3':>10} | {'Auto/0.3':>10}")
print("-"*160)
for r in results:
    m_old = f"{r['math_legacy_time']:>10.4f}" if r['math_legacy_time'] != float('inf') else f"{'OOM':>10}"
    m_new = f"{r['math_enum_time']:>10.4f}" if r['math_enum_time'] != float('inf') else f"{'OOM':>10}"
    
    full = f"{r['sparge_full_time']:>10.4f}"
    
    f_old = f"{r['flash_legacy_time']:>10.4f}" if r['flash_legacy_time'] != float('inf') else f"{'ERROR':>10}"
    f_new = f"{r['flash_enum_time']:>10.4f}" if r['flash_enum_time'] != float('inf') else f"{'ERROR':>10}"
    
    auto = f"{r['sdpa_auto_time']:>10.4f}" if r['sdpa_auto_time'] != float('inf') else f"{'ERROR':>10}"
    
    sparse = f"{r['sparge_topk03_time']:>10.4f}"
    
    speedup = r['sdpa_auto_time'] / r['sparge_topk03_time'] if r['sdpa_auto_time'] != float('inf') else float('inf')
    speedup_str = f"{speedup:>9.2f}x" if speedup != float('inf') else f"{'N/A':>10}"
    
    print(f"{r['n_tokens']:>10,} | {m_old} | {m_new} | {full} | {f_old} | {f_new} | {auto} | {sparse} | {speedup_str}")
print("="*160)