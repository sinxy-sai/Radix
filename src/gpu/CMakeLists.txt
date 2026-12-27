radix_module(gpu
    device.cpp capability.cpp view.cpp
    binding.cpp execute.cpp
    collectives.cpp review.cpp
    codegen/program.cpp codegen/reduce.cpp
    codegen/products.cpp codegen/transfer.cpp
    cuda/codegen.cpp hip/codegen.cpp
    opencl/codegen.cpp metal/codegen.cpp)
target_link_libraries(radix_gpu PRIVATE ${CMAKE_DL_LIBS})
include("${PROJECT_SOURCE_DIR}/cmake/Devices.cmake")
