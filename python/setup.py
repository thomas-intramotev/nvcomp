import os
import sys
from setuptools import setup, Extension
from pybind11.setup_helpers import Pybind11Extension, build_ext

# Configuration
cuda_path = os.environ.get('CUDA_PATH', '/usr/local/cuda')
nvcomp_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Check if nvcomp build directory exists
build_dir = os.path.join(nvcomp_root, 'build')
if not os.path.exists(build_dir):
    print(f"Warning: Build directory {build_dir} does not exist. Please build nvcomp first.")

# Include directories
include_dirs = [
    os.path.join(nvcomp_root, 'include'),
    os.path.join(cuda_path, 'include'),
]

# Library directories
library_dirs = [
    os.path.join(build_dir, 'lib'), # Standard CMake build output
    os.path.join(build_dir, 'src'), # Sometimes it's here
    os.path.join(cuda_path, 'lib64'),
]

# Libraries to link against
libraries = ['nvcomp', 'cudart']

ext_modules = [
    Pybind11Extension(
        "nvcomp_python",
        ["bindings.cpp"],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        extra_compile_args=['-std=c++14'],
        runtime_library_dirs=[os.path.join(build_dir, 'lib'), os.path.join(build_dir, 'src')], # For runtime linking
    ),
]

setup(
    name="nvcomp_python",
    version="0.0.1",
    description="Python bindings for nvcomp",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
