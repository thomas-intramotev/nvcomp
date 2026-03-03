# nvcomp Python Bindings

This directory contains Python bindings for the nvcomp library, allowing access to both the **High-Level C++ API** (NVCompManager) and the **Low-Level Batched C API** from Python.

## Prerequisites

1.  **nvcomp** must be built (with shared libraries enabled).
    ```bash
    cd ..
    mkdir build
    cd build
    cmake .. -DBUILD_SHARED_LIBS=ON
    make -j
    ```

2.  **Generic GPU Array Library**: The bindings accept memory pointers as integers (`uintptr_t`). You can use any library that exposes GPU memory pointers, such as `cupy`, `numba`, `pytorch`, or `cuda-python`.

3.  **Python build dependencies**:
    ```bash
    pip install pybind11
    ```

## Building the Wheel (Recommended)

You can bundle `nvcomp` directly into the Python package so clients don't need to install C++ libraries.

1.  **Build nvcomp as a Static Library**:
    ```bash
    cd ..
    mkdir build
    cd build
    # Important: BUILD_STATIC forces creation of libnvcomp.a
    cmake .. -DBUILD_STATIC=ON -DBUILD_SHARED_LIBS=OFF
    make -j
    ```

2.  **Build the Wheel**:
    ```bash
    cd ../python
    pip install wheel setuptools
    python setup.py bdist_wheel
    ```

    This creates a `.whl` file in `dist/` (e.g., `nvcomp_python-0.0.1-cp38-cp38-linux_aarch64.whl`).

3.  **Install on Client**:
    ```bash
    pip install nvcomp_python-*.whl
    ```

## Development Install (Editable)

If developing bindings:

```bash
cd python
python setup.py install
```

## Usage Example (High-Level API)

The High-Level API handles chunking automatically for single buffers.

```python
import nvcomp_python
import cupy as cp 

# Initialize Manager for LZ4
manager = nvcomp_python.LZ4Manager(65536, nvcomp_python.nvcompType_t.CHAR, 0, 0)

# Prepare data
data = cp.random.randint(0, 255, size=1000000, dtype=cp.uint8)
decomp_ptr = data.data.ptr
decomp_size = data.nbytes

# Configure Compression
config = manager.configure_compression(decomp_size)

# Allocate output buffer
comp_buffer = cp.empty(config.max_compressed_buffer_size, dtype=cp.uint8)
comp_ptr = comp_buffer.data.ptr

# Compress
manager.compress(decomp_ptr, comp_ptr, config)

# Get Actual Size
compressed_size = manager.get_compressed_output_size(comp_ptr)
print(f"Compressed size: {compressed_size}")

# Configure Decompression
decomp_config = manager.configure_decompression(comp_ptr)

# Allocate decompression buffer
out_buffer = cp.empty(decomp_config.decomp_data_size, dtype=cp.uint8)
out_ptr = out_buffer.data.ptr

# Decompress
manager.decompress(out_ptr, comp_ptr, decomp_config)

assert cp.all(data == out_buffer)
```

## Usage Example (Low-Level Batched API)

The Batched API allows compressing multiple independent buffers in parallel. It requires constructing arrays of pointers on the GPU.

```python
import nvcomp_python
import cupy as cp

batch_size = 10
chunk_size = 65536

# 1. Create multiple buffers
data_list = [cp.random.randint(0, 255, size=chunk_size, dtype=cp.uint8) for _ in range(batch_size)]

# 2. Array of pointers to input data (on Host, then copy to Device)
uncomp_ptrs_host = cp.array([d.data.ptr for d in data_list], dtype=cp.uint64)
uncomp_ptrs_device = uncomp_ptrs_host # CuPy arrays are already on device if created this way? No, wait. 
# Better pattern: create host array then move to device.
# For simplicity with CuPy:
uncomp_ptrs_device = cp.array([d.data.ptr for d in data_list], dtype=cp.uint64)

# 3. Array of sizes (on Device)
uncomp_bytes_device = cp.array([d.nbytes for d in data_list], dtype=cp.uint64)

# 4. Configure & Get Temp Size
opts = nvcomp_python.BatchedLZ4Opts(nvcomp_python.nvcompType_t.CHAR)
temp_bytes = nvcomp_python.batched_lz4_compress_get_temp_size(batch_size, chunk_size, opts)
temp_ptr = cp.cuda.alloc(temp_bytes).ptr

# 5. Get Output Sizes
max_out = nvcomp_python.batched_lz4_compress_get_max_output_chunk_size(chunk_size, opts)

# 6. Allocate Output Buffers
out_buffers = [cp.empty(max_out, dtype=cp.uint8) for _ in range(batch_size)]
comp_ptrs_device = cp.array([d.data.ptr for d in out_buffers], dtype=cp.uint64)
comp_bytes_device = cp.empty(batch_size, dtype=cp.uint64)

# 7. Compress
nvcomp_python.batched_lz4_compress_async(
    uncomp_ptrs_device.data.ptr,
    uncomp_bytes_device.data.ptr,
    chunk_size,
    batch_size,
    temp_ptr,
    temp_bytes,
    comp_ptrs_device.data.ptr,
    comp_bytes_device.data.ptr,
    opts,
    0 # Stream
)
```
