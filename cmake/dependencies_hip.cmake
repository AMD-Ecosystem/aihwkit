# (C) Copyright 2020, 2021, 2022, 2023, 2024 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

# ROCm/HIP support, mirroring dependencies_cuda.cmake. The CUDA-spelled device
# sources compile under HIP through the cuda_to_hip.h shim; RPU_USE_CUDA stays
# defined so the device tile code and CudaAnalogTile pybind exposure are built.
if(USE_HIP)
  if(NOT DEFINED ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH})
      set(ROCM_PATH $ENV{ROCM_PATH})
    else()
      set(ROCM_PATH "/opt/rocm")
    endif()
  endif()
  list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})

  enable_language(HIP)

  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hiprand REQUIRED)
  find_package(hipcub REQUIRED)

  add_compile_definitions(RPU_USE_CUDA)
  add_compile_definitions(USE_HIP)

  # Detect the torch hipify generation. hipify v1 renames CUDA spellings to HIP
  # (c10::cuda::getCurrentCUDAStream is removed, only c10::hip::getCurrentHIPStream
  # exists); hipify v2 masquerades, keeping c10::cuda::getCurrentCUDAStream as the
  # public API while c10::hip::getCurrentHIPStream stays guarded by USE_ROCM (which
  # this build does not define). rpu_base_tiles_cuda.cpp selects the c10 stream
  # symbol from this, so probe the torch the build already uses.
  execute_process(COMMAND "${RPU_PYTHON_EXECUTABLE}" -c "from torch.utils.hipify import __version__ as v; print(v)"
      RESULT_VARIABLE TORCH_HIPIFY_VERSION_RESULT
      OUTPUT_VARIABLE TORCH_HIPIFY_VERSION
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
  if(TORCH_HIPIFY_VERSION_RESULT EQUAL 0 AND NOT TORCH_HIPIFY_VERSION STREQUAL "")
    message(STATUS "torch hipify version: ${TORCH_HIPIFY_VERSION}")
    if(TORCH_HIPIFY_VERSION VERSION_GREATER_EQUAL "2.0.0")
      set(RPU_TORCH_HIPIFY_V2 ON)
    endif()
  else()
    message(STATUS "torch hipify version: unknown (assuming v1 stream API)")
  endif()

  if(WIN32)
    # CMake gives HIP sources compiled by clang-cl no exception handling or RTTI
    # flags. The pybind11 bindings are HIP sources and need both: without them
    # every C++ exception raised into Python aborts the interpreter.
    if(CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      string(APPEND CMAKE_HIP_FLAGS " /EHsc /GR")
      # ROCm's clang-cl applies /O2 and /O1 to the host compile only, so the
      # device code of an optimized build is compiled at -O0. Pass the
      # optimization level to the device compile as well.
      string(APPEND CMAKE_HIP_FLAGS_RELEASE " /clang:-Xarch_device /clang:-O3")
      string(APPEND CMAKE_HIP_FLAGS_RELWITHDEBINFO " /clang:-Xarch_device /clang:-O3")
      string(APPEND CMAKE_HIP_FLAGS_MINSIZEREL " /clang:-Xarch_device /clang:-Os")
      # With two or more --offload-arch values, clang-cl writes every target's
      # device object to the /Fo path, so the device link reads one target's
      # code under another's name and fails. Name the object with -o instead.
      # This can go once ROCm's clang-cl carries the driver fix (proposed in
      # llvm/llvm-project pull request 215663).
      string(REPLACE "/Fo<OBJECT>" "-o <OBJECT>" CMAKE_HIP_COMPILE_OBJECT
        "${CMAKE_HIP_COMPILE_OBJECT}")
    endif()

    # The OpenMP code calls the LLVM OpenMP runtime torch ships and loads
    # (libomp140.x86_64.dll), which comes without an import library: generate
    # one from the DLL's exports with the ROCm LLVM tools.
    if(OPENMP_FOUND)
      get_filename_component(_rpu_hip_bin "${CMAKE_HIP_COMPILER}" DIRECTORY)
      find_file(RPU_TORCH_LIBOMP_DLL libomp140.x86_64.dll
        PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH)
      find_program(RPU_LLVM_READOBJ llvm-readobj HINTS "${_rpu_hip_bin}" "${ROCM_PATH}/lib/llvm/bin")
      find_program(RPU_LLVM_DLLTOOL llvm-dlltool HINTS "${_rpu_hip_bin}" "${ROCM_PATH}/lib/llvm/bin")
      if(NOT RPU_TORCH_LIBOMP_DLL OR NOT RPU_LLVM_READOBJ OR NOT RPU_LLVM_DLLTOOL)
        message(FATAL_ERROR "OpenMP on Windows needs libomp140.x86_64.dll from torch "
          "(${RPU_TORCH_LIBOMP_DLL}), llvm-readobj (${RPU_LLVM_READOBJ}) and "
          "llvm-dlltool (${RPU_LLVM_DLLTOOL})")
      endif()
      execute_process(COMMAND "${RPU_LLVM_READOBJ}" --coff-exports "${RPU_TORCH_LIBOMP_DLL}"
        OUTPUT_VARIABLE _rpu_libomp_exports RESULT_VARIABLE _rpu_result)
      string(REGEX MATCHALL "Name: [^\r\n]+" _rpu_libomp_names "${_rpu_libomp_exports}")
      list(TRANSFORM _rpu_libomp_names REPLACE "^Name: " "")
      list(JOIN _rpu_libomp_names "\n" _rpu_libomp_names)
      set(_rpu_libomp_def "${CMAKE_BINARY_DIR}/libomp140.x86_64.def")
      set(RPU_TORCH_LIBOMP_LIB "${CMAKE_BINARY_DIR}/libomp140.x86_64.lib")
      file(WRITE "${_rpu_libomp_def}"
        "LIBRARY libomp140.x86_64.dll\nEXPORTS\n${_rpu_libomp_names}\n")
      if(_rpu_result EQUAL 0)
        execute_process(COMMAND "${RPU_LLVM_DLLTOOL}" -m i386:x86-64
          -d "${_rpu_libomp_def}" -l "${RPU_TORCH_LIBOMP_LIB}" RESULT_VARIABLE _rpu_result)
      endif()
      if(NOT _rpu_result EQUAL 0 OR NOT EXISTS "${RPU_TORCH_LIBOMP_LIB}")
        message(FATAL_ERROR "Could not create an import library for ${RPU_TORCH_LIBOMP_DLL}")
      endif()
      list(APPEND RPU_DEPENDENCY_LIBS "${RPU_TORCH_LIBOMP_LIB}")
    endif()
  endif()
endif()
