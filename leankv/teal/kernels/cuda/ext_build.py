"""Build a kernel source as a torch extension for the GPU stack torch was built for.

NVIDIA: nvcc for the GPU in the box (sm_89 = L4, sm_86 = RTX 3090). AMD: torch
translates the .cu with hipify and builds it with hipcc for the GPU in the box
(gfx942 = MI300X, gfx950 = MI350X).
"""
import os, subprocess
import torch
from torch.utils import cpp_extension

HERE = os.path.dirname(os.path.abspath(__file__))


def load_ext(source, blockk=None, defines=None):
    """Compile `<source>.cu` (next to this file) and return the loaded module.
    `blockk` overrides the split-K tile (-DBLOCK_K); `defines` adds -DNAME=VALUE flags."""
    name = source
    if torch.version.hip:
        arch = subprocess.check_output(
            [os.path.join(cpp_extension.ROCM_HOME, "bin", "offload-arch")], text=True).split()[0]
        flags = ["-O3", f"--offload-arch={arch}"]
        name += f"_{arch}"
    else:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        flags = ["-O3", f"-arch=sm_{major}{minor}"]
        name += f"_sm{major}{minor}"
    if blockk:
        flags.append(f"-DBLOCK_K={blockk}")
        name += f"_bk{blockk}"
    for key, value in (defines or {}).items():
        flags.append(f"-D{key}={value}")
        name += f"_{key.lower()}{value}"
    return cpp_extension.load(name=name, sources=[os.path.join(HERE, source + ".cu")],
                              extra_cuda_cflags=flags, verbose=False)


def prepare_weights(ext, packed):
    """Apply the extension's optional offline int4 layout conversion."""
    return ext.pack_weights(packed) if hasattr(ext, "pack_weights") else packed


def quantize_head_int8(weight, group=128):
    """W8A16 lm_head for decode_head_gemv.cu: symmetric int8 per row and group of `group`
    inputs, scale = max|w| / 127. Returns (int8 [n, k], fp16 scales [n, k / group])."""
    n, k = weight.shape
    grouped = weight.float().reshape(n, k // group, group)
    scale = (grouped.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = (grouped / scale).round().clamp(-127, 127).reshape(n, k)
    return q.to(torch.int8).contiguous(), scale.squeeze(-1).half().contiguous()
