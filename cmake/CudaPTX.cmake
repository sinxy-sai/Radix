# PTX only. No CUDA host objects, CUDA runtime linkage or Visual Studio
# CUDA integration are required to load the module via cuModuleLoadData.
get_filename_component(host_dir "${HOST}" DIRECTORY)
if(NOT WIN32)
    set(host_dir "${HOST}")
endif()
execute_process(COMMAND "${NVCC}" --ptx -ccbin "${host_dir}" --gpu-architecture=compute_75
    --std=c++17 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true
    -o "${OUTPUT}.ptx" "${SOURCE}" RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_VARIABLE log)
if(status EQUAL 0)
    file(READ "${OUTPUT}.ptx" ptx HEX)
    # A byte initializer avoids MSVC's string literal length limit.
    string(REGEX REPLACE "(..)" "0x\\1," bytes "${ptx}")
    message(STATUS "Radix CUDA static PTX and NVRTC enabled")
elseif(MODE STREQUAL "ON")
    message(FATAL_ERROR "nvcc failed: ${log}${error}")
else()
    message(WARNING "CUDA static PTX unavailable, using NVRTC: ${log}${error}")
endif()
file(WRITE "${OUTPUT}" "static constexpr unsigned char cuda_ptx[] = {${bytes}0};\n")
