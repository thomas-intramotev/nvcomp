#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "nvcomp/lz4.hpp"
#include "nvcomp/lz4.h" 
#include "nvcomp/gdeflate.h"
#include "nvcomp/snappy.h"
#include "nvcomp/cascaded.h"
#include "nvcomp/nvcompManager.hpp"
#include "nvcomp/nvcompManagerFactory.hpp"
#include "nvcomp.h"

namespace py = pybind11;
using namespace nvcomp;

// Template for binding generic batched operations (C++14 compatible)
template<typename OptsT, 
         typename FuncGetTempT, 
         typename FuncGetMaxT, 
         typename FuncCompAsyncT, 
         typename FuncDecompTempT, 
         typename FuncDecompAsyncT, 
         typename FuncGetDecompSizeT>
void bind_batched_algo(
    py::module& m, 
    const std::string& algo_name,
    FuncGetTempT FuncGetTempSize,
    FuncGetMaxT FuncGetMaxOutput,
    FuncCompAsyncT FuncCompressAsync,
    FuncDecompTempT FuncDecompGetTemp,
    FuncDecompAsyncT FuncDecompAsync,
    FuncGetDecompSizeT FuncGetDecompSize
) {
    using namespace pybind11::literals;

    std::string prefix = "batched_" + algo_name + "_";

    m.def((prefix + "compress_get_temp_size").c_str(), [FuncGetTempSize](size_t batch_size, size_t max_uncompressed_chunk_bytes, OptsT opts) {
        size_t temp_bytes = 0;
        nvcompStatus_t status = FuncGetTempSize(batch_size, max_uncompressed_chunk_bytes, opts, &temp_bytes);
        if (status != nvcompSuccess) throw std::runtime_error("CompressGetTempSize failed");
        return temp_bytes;
    }, "batch_size"_a, "max_uncompressed_chunk_bytes"_a, "opts"_a);

    m.def((prefix + "compress_get_max_output_chunk_size").c_str(), [FuncGetMaxOutput](size_t max_uncompressed_chunk_bytes, OptsT opts) {
        size_t max_out_bytes = 0;
        nvcompStatus_t status = FuncGetMaxOutput(max_uncompressed_chunk_bytes, opts, &max_out_bytes);
        if (status != nvcompSuccess) throw std::runtime_error("CompressGetMaxOutputChunkSize failed");
        return max_out_bytes;
    }, "max_uncompressed_chunk_bytes"_a, "opts"_a);

    m.def((prefix + "compress_async").c_str(), [FuncCompressAsync](
        uintptr_t device_uncompressed_ptrs,
        uintptr_t device_uncompressed_bytes,
        size_t max_uncompressed_chunk_bytes,
        size_t batch_size,
        uintptr_t device_temp_ptr,
        size_t temp_bytes,
        uintptr_t device_compressed_ptrs,
        uintptr_t device_compressed_bytes,
        OptsT opts,
        uintptr_t stream
    ) {
        nvcompStatus_t status = FuncCompressAsync(
            reinterpret_cast<const void* const*>(device_uncompressed_ptrs),
            reinterpret_cast<const size_t*>(device_uncompressed_bytes),
            max_uncompressed_chunk_bytes,
            batch_size,
            reinterpret_cast<void*>(device_temp_ptr),
            temp_bytes,
            reinterpret_cast<void* const*>(device_compressed_ptrs),
            reinterpret_cast<size_t*>(device_compressed_bytes),
            opts,
            (cudaStream_t)stream
        );
         if (status != nvcompSuccess) throw std::runtime_error("CompressAsync failed");
    }, "device_uncompressed_ptrs"_a, "device_uncompressed_bytes"_a, "max_uncompressed_chunk_bytes"_a, 
       "batch_size"_a, "device_temp_ptr"_a, "temp_bytes"_a, 
       "device_compressed_ptrs"_a, "device_compressed_bytes"_a, "opts"_a, "stream"_a=0);

    m.def((prefix + "decompress_get_temp_size").c_str(), [FuncDecompGetTemp](size_t batch_size, size_t max_chunk_bytes) {
        size_t temp_bytes = 0;
        nvcompStatus_t status = FuncDecompGetTemp(batch_size, max_chunk_bytes, &temp_bytes);
        if (status != nvcompSuccess) throw std::runtime_error("DecompressGetTempSize failed");
        return temp_bytes;
    }, "batch_size"_a, "max_chunk_bytes"_a);

    m.def((prefix + "decompress_async").c_str(), [FuncDecompAsync](
        uintptr_t device_compressed_ptrs,
        uintptr_t device_compressed_bytes,
        uintptr_t device_uncompressed_bytes,
        uintptr_t device_actual_uncompressed_bytes,
        size_t batch_size,
        uintptr_t device_temp_ptr,
        size_t temp_bytes,
        uintptr_t device_uncompressed_ptrs,
        uintptr_t device_statuses,
        uintptr_t stream
    ) {
        nvcompStatus_t status = FuncDecompAsync(
            reinterpret_cast<const void* const*>(device_compressed_ptrs),
            reinterpret_cast<const size_t*>(device_compressed_bytes),
            reinterpret_cast<const size_t*>(device_uncompressed_bytes),
            reinterpret_cast<size_t*>(device_actual_uncompressed_bytes),
            batch_size,
            reinterpret_cast<void* const>(device_temp_ptr),
            temp_bytes,
            reinterpret_cast<void* const*>(device_uncompressed_ptrs),
            reinterpret_cast<nvcompStatus_t*>(device_statuses),
            (cudaStream_t)stream
        );
        if (status != nvcompSuccess) throw std::runtime_error("DecompressAsync failed");
    }, "device_compressed_ptrs"_a, "device_compressed_bytes"_a, "device_uncompressed_bytes"_a, 
       "device_actual_uncompressed_bytes"_a, "batch_size"_a, 
       "device_temp_ptr"_a, "temp_bytes"_a, 
       "device_uncompressed_ptrs"_a, "device_statuses"_a, "stream"_a=0);

    m.def((prefix + "get_decompress_size_async").c_str(), [FuncGetDecompSize](
        uintptr_t device_compressed_ptrs,
        uintptr_t device_compressed_bytes,
        uintptr_t device_uncompressed_bytes,
        size_t batch_size,
        uintptr_t stream
    ) {
        nvcompStatus_t status = FuncGetDecompSize(
            reinterpret_cast<const void* const*>(device_compressed_ptrs),
            reinterpret_cast<const size_t*>(device_compressed_bytes),
            reinterpret_cast<size_t*>(device_uncompressed_bytes),
            batch_size,
            (cudaStream_t)stream
        );
        if (status != nvcompSuccess) throw std::runtime_error("GetDecompressSizeAsync failed");
    }, "device_compressed_ptrs"_a, "device_compressed_bytes"_a, "device_uncompressed_bytes"_a, 
       "batch_size"_a, "stream"_a=0);
}

PYBIND11_MODULE(nvcomp_python, m) {
    m.doc() = "Python bindings for nvcomp";

    py::enum_<nvcompType_t>(m, "nvcompType_t")
        .value("CHAR", NVCOMP_TYPE_CHAR)
        .value("UCHAR", NVCOMP_TYPE_UCHAR)
        .value("SHORT", NVCOMP_TYPE_SHORT)
        .value("USHORT", NVCOMP_TYPE_USHORT)
        .value("INT", NVCOMP_TYPE_INT)
        .value("UINT", NVCOMP_TYPE_UINT)
        .value("LONGLONG", NVCOMP_TYPE_LONGLONG)
        .value("ULONGLONG", NVCOMP_TYPE_ULONGLONG)
        .export_values();

    // --- High Level API ---
    py::class_<CompressionConfig>(m, "CompressionConfig")
        .def_readonly("uncompressed_buffer_size", &CompressionConfig::uncompressed_buffer_size)
        .def_readonly("max_compressed_buffer_size", &CompressionConfig::max_compressed_buffer_size)
        .def_readonly("num_chunks", &CompressionConfig::num_chunks);

    py::class_<DecompressionConfig>(m, "DecompressionConfig")
        .def_readonly("decomp_data_size", &DecompressionConfig::decomp_data_size)
        .def_readonly("num_chunks", &DecompressionConfig::num_chunks);

    // nvcompManagerBase bindings
    py::class_<nvcompManagerBase, std::shared_ptr<nvcompManagerBase>>(m, "nvcompManagerBase")
        .def("configure_compression", &nvcompManagerBase::configure_compression)
        // Wrappers for raw pointers: expose as uintptr_t
        .def("compress", [](nvcompManagerBase& self, uintptr_t decomp_buffer, uintptr_t comp_buffer, const CompressionConfig& config) {
            self.compress(reinterpret_cast<const uint8_t*>(decomp_buffer),
                          reinterpret_cast<uint8_t*>(comp_buffer),
                          config);
        })
        .def("configure_decompression", [](nvcompManagerBase& self, uintptr_t comp_buffer) {
             return self.configure_decompression(reinterpret_cast<const uint8_t*>(comp_buffer));
        })
        .def("configure_decompression_with_config", [](nvcompManagerBase& self, const CompressionConfig& config) {
             return self.configure_decompression(config);
        })
        .def("decompress", [](nvcompManagerBase& self, uintptr_t decomp_buffer, uintptr_t comp_buffer, const DecompressionConfig& config) {
            self.decompress(reinterpret_cast<uint8_t*>(decomp_buffer),
                            reinterpret_cast<const uint8_t*>(comp_buffer),
                            config);
        })
        .def("get_compressed_output_size", [](nvcompManagerBase& self, uintptr_t comp_buffer) {
            return self.get_compressed_output_size(reinterpret_cast<uint8_t*>(comp_buffer));
        });

    // LZ4Manager bindings
    py::class_<LZ4Manager, std::shared_ptr<LZ4Manager>, nvcompManagerBase>(m, "LZ4Manager")
        .def(py::init([](size_t uncomp_chunk_size, nvcompType_t data_type, uintptr_t user_stream, int device_id) {
            return std::make_shared<LZ4Manager>(uncomp_chunk_size, data_type, (cudaStream_t)user_stream, device_id);
        }),
             py::arg("uncomp_chunk_size"),
             py::arg("data_type"),
             py::arg("user_stream") = 0,
             py::arg("device_id") = 0);
             
    // Generic create_manager (factory)
    m.def("create_manager", [](uintptr_t comp_buffer, uintptr_t stream, int device_id) {
        return create_manager(reinterpret_cast<const uint8_t*>(comp_buffer), (cudaStream_t)stream, device_id);
    }, py::arg("comp_buffer"), py::arg("stream") = 0, py::arg("device_id") = 0);

    // --- Low Level Batched API ---

    // Define Opts classes
    py::class_<nvcompBatchedLZ4Opts_t>(m, "BatchedLZ4Opts")
        .def(py::init([](nvcompType_t type) { return nvcompBatchedLZ4Opts_t{type}; }))
        .def_readwrite("data_type", &nvcompBatchedLZ4Opts_t::data_type);

    py::class_<nvcompBatchedGdeflateOpts_t>(m, "BatchedGdeflateOpts")
        .def(py::init([](int algo) { return nvcompBatchedGdeflateOpts_t{algo}; }), py::arg("algo")=0)
        .def_readwrite("algo", &nvcompBatchedGdeflateOpts_t::algo);

    py::class_<nvcompBatchedSnappyOpts_t>(m, "BatchedSnappyOpts")
        .def(py::init([]() { return nvcompBatchedSnappyOpts_t{0}; }));

    py::class_<nvcompBatchedCascadedOpts_t>(m, "BatchedCascadedOpts")
        .def(py::init([](size_t chunk_size, nvcompType_t type, int num_RLEs, int num_deltas, int use_bp) {
            return nvcompBatchedCascadedOpts_t{chunk_size, type, num_RLEs, num_deltas, use_bp};
        }), py::arg("chunk_size"), py::arg("type"), py::arg("num_RLEs"), py::arg("num_deltas"), py::arg("use_bp"))
        .def_readwrite("chunk_size", &nvcompBatchedCascadedOpts_t::chunk_size)
        .def_readwrite("type", &nvcompBatchedCascadedOpts_t::type)
        .def_readwrite("num_RLEs", &nvcompBatchedCascadedOpts_t::num_RLEs)
        .def_readwrite("num_deltas", &nvcompBatchedCascadedOpts_t::num_deltas)
        .def_readwrite("use_bp", &nvcompBatchedCascadedOpts_t::use_bp);

    // Bind LZ4 (passing function pointers as arguments)
    bind_batched_algo<nvcompBatchedLZ4Opts_t>(
        m, "lz4",
        nvcompBatchedLZ4CompressGetTempSize,
        nvcompBatchedLZ4CompressGetMaxOutputChunkSize,
        nvcompBatchedLZ4CompressAsync,
        nvcompBatchedLZ4DecompressGetTempSize,
        nvcompBatchedLZ4DecompressAsync,
        nvcompBatchedLZ4GetDecompressSizeAsync
    );

    // Bind GDeflate
    bind_batched_algo<nvcompBatchedGdeflateOpts_t>(
        m, "gdeflate",
        nvcompBatchedGdeflateCompressGetTempSize,
        nvcompBatchedGdeflateCompressGetMaxOutputChunkSize,
        nvcompBatchedGdeflateCompressAsync,
        nvcompBatchedGdeflateDecompressGetTempSize,
        nvcompBatchedGdeflateDecompressAsync,
        nvcompBatchedGdeflateGetDecompressSizeAsync
    );

    // Bind Snappy
    bind_batched_algo<nvcompBatchedSnappyOpts_t>(
        m, "snappy",
        nvcompBatchedSnappyCompressGetTempSize,
        nvcompBatchedSnappyCompressGetMaxOutputChunkSize,
        nvcompBatchedSnappyCompressAsync,
        nvcompBatchedSnappyDecompressGetTempSize,
        nvcompBatchedSnappyDecompressAsync,
        nvcompBatchedSnappyGetDecompressSizeAsync
    );

    // Bind Cascaded
    bind_batched_algo<nvcompBatchedCascadedOpts_t>(
        m, "cascaded",
        nvcompBatchedCascadedCompressGetTempSize,
        nvcompBatchedCascadedCompressGetMaxOutputChunkSize,
        nvcompBatchedCascadedCompressAsync,
        nvcompBatchedCascadedDecompressGetTempSize,
        nvcompBatchedCascadedDecompressAsync,
        nvcompBatchedCascadedGetDecompressSizeAsync
    );
}
