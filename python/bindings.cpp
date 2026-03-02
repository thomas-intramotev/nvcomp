#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "nvcomp/lz4.hpp"
#include "nvcomp/nvcompManager.hpp"
#include "nvcomp/nvcompManagerFactory.hpp"
#include "nvcomp.h"

namespace py = pybind11;
using namespace nvcomp;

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

    py::class_<CompressionConfig>(m, "CompressionConfig")
        .def_readonly("uncompressed_buffer_size", &CompressionConfig::uncompressed_buffer_size)
        .def_readonly("max_compressed_buffer_size", &CompressionConfig::max_compressed_buffer_size)
        .def_readonly("num_chunks", &CompressionConfig::num_chunks);

    py::class_<DecompressionConfig>(m, "DecompressionConfig")
        .def_readonly("decomp_data_size", &DecompressionConfig::decomp_data_size)
        .def_readonly("num_chunks", &DecompressionConfig::num_chunks);

    py::class_<nvcompManagerBase, std::shared_ptr<nvcompManagerBase>>(m, "nvcompManagerBase")
        .def("configure_compression", &nvcompManagerBase::configure_compression)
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

    py::class_<LZ4Manager, std::shared_ptr<LZ4Manager>, nvcompManagerBase>(m, "LZ4Manager")
        .def(py::init([](size_t uncomp_chunk_size, nvcompType_t data_type, uintptr_t user_stream, int device_id) {
            return std::make_shared<LZ4Manager>(uncomp_chunk_size, data_type, (cudaStream_t)user_stream, device_id);
        }),
             py::arg("uncomp_chunk_size"),
             py::arg("data_type"),
             py::arg("user_stream") = 0,
             py::arg("device_id") = 0);

    m.def("create_manager", [](uintptr_t comp_buffer, uintptr_t stream, int device_id) {
        return create_manager(reinterpret_cast<const uint8_t*>(comp_buffer), (cudaStream_t)stream, device_id);
    }, py::arg("comp_buffer"), py::arg("stream") = 0, py::arg("device_id") = 0);
}
