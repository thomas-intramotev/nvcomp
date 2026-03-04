import os
import shutil
import glob
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

# Paths (relative to python/ dir)
nvcomp_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
lib_dir = os.path.join(nvcomp_root, 'lib') 
include_dir = os.path.join(nvcomp_root, 'include')
cuda_path = os.environ.get('CUDA_PATH', '/usr/local/cuda')

# Search for gdeflate lib to ensure we link what we need
# Typically: libnvcomp.so, libnvcomp_gdeflate.so, libnvcomp_bitcomp.so
libs = ['nvcomp', 'nvcomp_gdeflate', 'nvcomp_bitcomp', 'cudart']

# Copy shared libraries to current directory for wheel bundling
# This allows us to zip them into the wheel later
# Also important for building if linker needs them in CWD (usually not, but helps)
libs_to_bundle = glob.glob(os.path.join(lib_dir, "*.so"))
print(f"Found libraries to bundle: {libs_to_bundle}")

for src in libs_to_bundle:
    dst = os.path.join(os.path.dirname(__file__), os.path.basename(src))
    if not os.path.exists(dst):
        shutil.copy2(src, dst)

ext_modules = [
    Pybind11Extension(
        "nvcomp_python",
        ["bindings.cpp"],
        include_dirs=[include_dir, os.path.join(cuda_path, 'include')],
        library_dirs=[lib_dir, os.path.join(cuda_path, 'lib64')],
        libraries=libs,
        extra_link_args=['-Wl,-rpath,$ORIGIN'], # Important: Look for libs in same dir at runtime
        cxx_std=14,
    ),
]

setup(
    name="nvcomp_python",
    version=f"0.{os.environ.get('NVCOMP_VERSION', '0.1')}",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
