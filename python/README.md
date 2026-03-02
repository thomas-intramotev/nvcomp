# nvcomp Python Bindings

This directory contains Python bindings for the nvcomp library, specifically targeting the high-level C++ API (Manager interface).

## Prerequisites

1.  **nvcomp** must be built.
    ```bash
    cd ..
    mkdir build
    cd build
    cmake .. -DBUILD_SHARED_LIBS=ON
    make -j
    ```
    Ensure `libnvcomp.so` is created in `build/lib` or `build/src`.

2.  **Python dependencies**:
    ```bash
    pip install pybind11
    ```

## Building the Bindings

```bash
cd python
python setup.py build_ext --inplace
```

## Usage

```python
import nvcomp_python
import cupy as cp # Assuming you use CuPy for GPU memory

# Initialize Manager
# chunk_size, data_type, stream (optional), device_id (optional)
manager = nvcomp_python.LZ4Manager(65536, nvcomp_python.nvcompType_t.CHAR, 0, 0)

# Prepare data
data = cp.random.randint(0, 255, size=1000000, dtype=cp.uint8)
decomp_ptr = data.data.ptr
decomp_size = data.nbytes

# Configure Compression
config = manager.configure_compression(decomp_size)
print(f"Max compressed size: {config.max_compressed_buffer_size}")

# Allocate output buffer
comp_buffer = cp.empty(config.max_compressed_buffer_size, dtype=cp.uint8)
comp_ptr = comp_buffer.data.ptr

# Compress
manager.compress(decomp_ptr, comp_ptr, config)

# Configure Decompression
decomp_config = manager.configure_decompression(comp_ptr)
print(f"Decompressed size: {decomp_config.decomp_data_size}")

# Allocate decompression buffer
out_buffer = cp.empty(decomp_config.decomp_data_size, dtype=cp.uint8)
out_ptr = out_buffer.data.ptr

# Decompress
manager.decompress(out_ptr, comp_ptr, decomp_config)

# Verify
assert cp.all(data == out_buffer)
print("Success!")
```
