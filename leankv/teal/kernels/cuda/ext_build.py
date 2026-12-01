"""Build a kernel source as a torch extension for the GPU stack torch was built for.

NVIDIA: nvcc for sm_89 (L4). AMD: torch translates the .cu with hipify and builds
it with hipcc for the GPU in the box (gfx942 = MI300X, gfx950 = MI350X).
"""
import os, subprocess
import torch
from torch.utils import cpp_extension

HERE = os.path.dirname(os.path.abspath(__file__))


def load_ext(source, blockk=None):
    """Compile `<source>.cu` (next to this file) and return the loaded module.
    `blockk` overrides the split-K tile (-DBLOCK_K)."""
    name = source
    if torch.version.hip:
        arch = subprocess.check_output(
            [os.path.join(cpp_extension.ROCM_HOME, "bin", "offload-arch")], text=True).split()[0]
        flags = ["-O3", f"--offload-arch={arch}"]
        name += f"_{arch}"
    else:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
        flags = ["-O3", "-arch=sm_89"]
    if blockk:
        flags.append(f"-DBLOCK_K={blockk}")
        name += f"_bk{blockk}"
    return cpp_extension.load(name=name, sources=[os.path.join(HERE, source + ".cu")],
                              extra_cuda_cflags=flags, verbose=False)


def prepare_weights(ext, packed):
    """Apply the extension's optional offline int4 layout conversion."""
    return ext.pack_weights(packed) if hasattr(ext, "pack_weights") else packed
