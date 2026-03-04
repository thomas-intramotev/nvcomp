# nvcomp Reference Python Bindings (v2.4)

This directory contains Python bindings for the nvcomp (v2.4) library, specifically designed to wrap the **binary-only release** of nvcomp 2.4 (which includes GDeflate and other algorithms as closed-source extensions).

These bindings provide access to:
1.  **High-Level C++ API** (NVCompManager).
2.  **Low-Level Batched C API** (BatchedGdeflate, BatchedLZ4, etc.).

## Differences from v2.2 Bindings

The Python API is largely identical to the v2.2 bindings, with the following backend differences:

1.  **Binary Distribution**: Instead of compiling `nvcomp` from source, these bindings link against the pre-compiled shared libraries (`libnvcomp.so`, `libnvcomp_gdeflate.so`, etc.) provided in the nvcomp 2.4 tarball.
2.  **GDeflate Support**: Full support for the GDeflate algorithm (high-throughput GPU compression) is enabled via the `nvcomp_gdeflate` extension library.
3.  **Self-Contained Wheel**: The build process (see `build.sh` in parent package) bundles the necessary `.so` files directly into the Python wheel, setting `RPATH=$ORIGIN`. This means `pip install` is all that is needed on the target machine; no separate LD_LIBRARY_PATH configuration is required.

## API Usage

### High-Level Manager API

Same as v2.2. Useful for simple, single-buffer compression.

```python
import nvcomp_python
import cupy as cp

# Initialize Manager (chunk_size=64KB)
manager = nvcomp_python.LZ4Manager(65536, nvcomp_python.nvcompType_t.CHAR, 0, 0)

# Configure & Compress
input_data = cp.random.randint(0, 255, size=(1024*1024,), dtype=cp.uint8)
config = manager.configure_compression(input_data.nbytes)
comp_buffer = cp.empty(config.max_compressed_buffer_size, dtype=cp.uint8)

manager.compress(input_data.data.ptr, comp_buffer.data.ptr, config)
```

### Low-Level Batched API (New GDeflate Support)

Access the batched API for high-performance parallel compression of multiple small buffers (e.g., image planes).

```python
import nvcomp_python
import cupy as cp

# 1. Prepare Data
batch_size = 4
chunk_size = 65536
input_ptrs = ... # Array of pointers (uint64)
input_sizes = ... # Array of sizes (uint64)

# 2. Configure (GDeflate Algo 0 = High Throughput)
opts = nvcomp_python.BatchedGdeflateOpts(0)

# 3. Get Temp Size & Max Output
temp_bytes = nvcomp_python.batched_gdeflate_compress_get_temp_size(batch_size, chunk_size, opts)
max_out = nvcomp_python.batched_gdeflate_compress_get_max_output_chunk_size(chunk_size, opts)

# 4. Allocate IO
temp_buffer = cp.empty(temp_bytes, dtype=cp.uint8)
output_ptrs = ... # Array of pointers to output buffers

# 5. Execute Async
nvcomp_python.batched_gdeflate_compress_async(
    input_ptrs.data.ptr,
    input_sizes.data.ptr,
    chunk_size,
    batch_size,
    temp_buffer.data.ptr,
    temp_bytes,
    output_ptrs.data.ptr,
    output_sizes_out.data.ptr, # Returns actual compressed sizes
    opts,
    cp.cuda.get_current_stream().ptr
)
```

## Build Instructions (Internal)

These bindings are built automatically by the `bake/packages/nvcomp/build.sh` script, which handles fetching the 2.4 binaries and generating the wheel.

To build manually:
1.  Place `libnvcomp.so` and `libnvcomp_gdeflate.so` in the `lib/` folder (or adjacent to `setup.py`).
2.  Run `pip install .` or `python setup.py bdist_wheel`.
