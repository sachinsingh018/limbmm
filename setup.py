"""Compiles the GPU library with nvcc while installing. LIMBMM_ARCH picks the GPU, for example sm_89."""
import os
import shutil
import subprocess
import sys
from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution


class Build(build_py):
    def run(self):
        super().run()
        if not sys.platform.startswith("linux"):
            raise RuntimeError("limbmm builds on Linux only for now")
        nvcc = shutil.which("nvcc") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")
        if not os.path.exists(nvcc):
            raise RuntimeError("nvcc not found. Install the CUDA Toolkit or set CUDA_HOME.")
        # an editable install imports from the source folder, so the library goes there
        out = os.path.join("" if self.editable_mode else self.build_lib, "limbmm", "liblimbmm.so")
        arch = os.environ.get("LIMBMM_ARCH")
        if arch or (shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0):
            target = [f"-arch={arch or 'native'}"]
        else:  # no GPU here (a container or CI): build for the common ones, plus PTX for newer GPUs
            target = [x for code in ("sm_80", "sm_86", "sm_89", "compute_80") for x in ("-gencode", f"arch=compute_{code[-2:]},code={code}")]
        subprocess.check_call([nvcc, "-O3", "-std=c++17", *target, "--shared", "-Xcompiler", "-fPIC", "limbmm/limbmm.cu", "-o", out])


class Binary(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": Build}, distclass=Binary)
