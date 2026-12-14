#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME mdl-jit-generator_jit)

# Files to generate
set(_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(_GENERATED_SOURCES 
    ${_GENERATED_DIR}/libmdlrt_bitcode.h
    ${_GENERATED_DIR}/glue_libdevice.h
    ${_GENERATED_DIR}/generator_jit_intrinsic_func.i
    ${_GENERATED_DIR}/libbsdf_general_tables.cpp
    ${_GENERATED_DIR}/libbsdf_multiscatter_tables.cpp
    ${_GENERATED_DIR}/libbsdf_bitcode.h
    )

# Handle-slot variants that are embedded as bitcode. hsm8 is the guaranteed
# morph source; the fixed counts 1/2/4 are intentionally NOT embedded and are
# produced at runtime by the mdl-jit-hsm_xform morph engine. hsmp/hsmn are
# structurally distinct (pointer / no handle array) and must stay embedded.
set(DF_EMBEDDED_HSM "hsmp" "hsmn" "hsm8")

# Set to OFF to build without the debug libbsdf variants. The release variants
# are always embedded; when the debug ones are omitted, a request for a debug
# variant falls back to the release variant at runtime (see load_libbsdf in
# generator_jit_libbsdf.cpp).
option(MDL_EMBED_LIBBSDF_DEBUG "Embed the debug libbsdf bitcode variants" ON)

# scripts/files used to generate the sources above
set(_GENERATOR_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/gen_intrinsic_func.py
    ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf.py
    ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf_data_tables.py
    ${CMAKE_CURRENT_SOURCE_DIR}/gen_libdevice.py
    ${CMAKE_CURRENT_SOURCE_DIR}/gen_libmdlrt.py
    )

# -------------------------------------------------------------------------------------------------
# Main Target 
# -------------------------------------------------------------------------------------------------

# collect sources
set(PROJECT_HEADERS
    "generator_jit.h"
    "generator_jit_ast_compute.h"
    "generator_jit_cns_pass.h"
    "generator_jit_code_printer.h"
    "generator_jit_code_printer_native.h"
    "generator_jit_context.h"
    "generator_jit_exceptions.h"
    "generator_jit_fp_scope.h"
    "generator_jit_generated_code.h"
    "generator_jit_generated_code_value_layout.h"
    "generator_jit_glsl_writer.h"
    "generator_jit_hlsl_writer.h"
    "generator_jit_llvm.h"
    "generator_jit_llvm_passes.h"
    "generator_jit_libbsdf_data.h"
    "generator_jit_opt_pass_gate.h"
    "generator_jit_sl_depgraph.h"
    "generator_jit_sl_function.h"
    "generator_jit_sl_passes.h"
    "generator_jit_sl_utils.h"
    "generator_jit_sl_writer.h"
    "generator_jit_streams.h"
    "generator_jit_type_map.h"
    )

set(PROJECT_SOURCES 
    "generator_jit.cpp"
    "generator_jit_ast_compute.cpp"
    "generator_jit_cns_pass.cpp"
    "generator_jit_code_printer.cpp"
    "generator_jit_code_printer_native.cpp"
    "generator_jit_context.cpp"
    "generator_jit_exceptions.cpp"
    "generator_jit_exceptions_win32.cpp"
    "generator_jit_exceptions_unix.cpp"
    "generator_jit_generated_code.cpp"
    "generator_jit_glsl_writer.cpp"
    "generator_jit_hlsl_writer.cpp"
    "generator_jit_libbsdf.cpp"
    "generator_jit_libbsdf_data.cpp"
    "generator_jit_libdevice.cpp"
    "generator_jit_libmdlrt.cpp"
    "generator_jit_mangle.cpp"
    "generator_jit_llvm.cpp"
    "generator_jit_llvm_df.cpp"
    "generator_jit_llvm_intrinsics.cpp"
    "generator_jit_llvm_passes.cpp"
    "generator_jit_sl.cpp"
    "generator_jit_sl_passes.cpp"
    "generator_jit_sl_utils.cpp"
    "generator_jit_sl_writer.cpp"
    "generator_jit_type_map.cpp"
    ${_GENERATED_SOURCES}
    ${_GENERATOR_FILES}
    ${PROJECT_HEADERS}
    )

# mark files as generated to disable the check for existence during configure
# mark them also as headers since generated .cpp files are included in other sources
set_source_files_properties(${_GENERATED_SOURCES} PROPERTIES GENERATED TRUE)
set_source_files_properties(${_GENERATED_SOURCES} PROPERTIES HEADER_FILE_ONLY TRUE)

# add the generator files to the solution
set_source_files_properties(${_GENERATOR_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)
source_group("generator" FILES ${_GENERATOR_FILES})


# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    ADDITIONAL_INCLUDE_DIRS
        ${_GENERATED_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}/../../compiler/compiler_hlsl/generated
    # these headers depend on generated LLVM headers and/or hlsl_intrinsics.h
    HEADER_CHECK_EXCLUDE
        "generator_jit.h"
        "generator_jit_context.h"
        "generator_jit_glsl_writer.h"
        "generator_jit_hlsl_writer.h"
        "generator_jit_llvm.h"
        "generator_jit_sl_function.h"
        "generator_jit_sl_writer.h"
)

# additional definitions
target_compile_definitions(${PROJECT_NAME} 
    PRIVATE 
        # LLVM include files require this
        "__STDC_CONSTANT_MACROS"
        "__STDC_FORMAT_MACROS"
        "__STDC_LIMIT_MACROS"

        # to get M_PI
        "_USE_MATH_DEFINES" 
    )

if(NOT MSVC)
    # LLVM does not use RTTI
    target_compile_options(${PROJECT_NAME} 
        PRIVATE 
            "$<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>"
        )
    target_compile_definitions(${PROJECT_NAME} 
        PRIVATE 
            "$<$<COMPILE_LANGUAGE:CXX>:NO_RTTI>"
        )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Suppress warning from LLVM code
    target_compile_options(${PROJECT_NAME}
        PRIVATE
            "-Wno-mismatched-new-delete"
        )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    # Suppress warning from LLVM code
    target_compile_options(${PROJECT_NAME}
        PRIVATE
            "-Wno-deprecated-declarations"
        )
endif()

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME} 
    DEPENDS 
        boost
        mdl-jit-libbsdf
        mdl-jit-libmdlrt
        mdl-jit-hsm_xform
        # zlib: the embedded debug libbsdf variants are stored compressed and
        # inflated at load time in generator_jit_libbsdf.cpp.
        base-lib-zlib
    )

# add cuda headers, only required for CUDA_VERSION define
target_add_dependencies(TARGET ${PROJECT_NAME} 
    DEPENDS 
        llvm
    NO_LINKING
    NO_RUNTIME_COPY
    )

# dependency only for build order
add_dependencies(${PROJECT_NAME} 
    mdl-compiler-compiler_hlsl
)

# -------------------------------------------------------------------------------------------------
# Code Generation Step 
# -------------------------------------------------------------------------------------------------

# get tools
target_add_tool_dependency(TARGET ${PROJECT_NAME} TOOL python)
target_add_tool_dependency(TARGET ${PROJECT_NAME} TOOL devlib)

# mdl
set(_STANDARD_MDL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../compiler/stdmodule)
set(_STANDARD_MDL
    ${_STANDARD_MDL_DIR}/std.mdl
    ${_STANDARD_MDL_DIR}/limits.mdl
    ${_STANDARD_MDL_DIR}/anno.mdl
    ${_STANDARD_MDL_DIR}/state.mdl
    ${_STANDARD_MDL_DIR}/math.mdl
    ${_STANDARD_MDL_DIR}/tex.mdl
    ${_STANDARD_MDL_DIR}/df.mdl
    ${_STANDARD_MDL_DIR}/builtins.mdl
    )

# create a target, PRE_BUILD commands only work for visual studio, other platforms interpret it as PRE_LINK, which is to late
add_custom_command(
    OUTPUT ${_GENERATED_DIR}/generator_jit_intrinsic_func.i
    COMMAND ${CMAKE_COMMAND} -E echo "Generating generator_jit_intrinsic_func.i ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${python_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/gen_intrinsic_func.py ${_STANDARD_MDL_DIR} ${_GENERATED_DIR}/generator_jit_intrinsic_func.i
    DEPENDS 
        ${CMAKE_CURRENT_SOURCE_DIR}/gen_intrinsic_func.py
        ${_STANDARD_MDL}
    VERBATIM
    )

# Collect the embedded bitcode inputs (rgb/spectral x plain/debug for each
# embedded handle-slot mode) and inline them all into a single libbsdf_bitcode.h
# together with a registry table describing which variants are present.
set(_LIBBSDF_BC_DIR ${CMAKE_CURRENT_BINARY_DIR}/../libbsdf/generated)
set(_EMBEDDED_LIBBSDF_BC "")
foreach(HS ${DF_EMBEDDED_HSM})
    list(APPEND _EMBEDDED_LIBBSDF_BC
        ${_LIBBSDF_BC_DIR}/libbsdf_${HS}.bc
        # TODO: MDL-1718: spectral variants currently share the source file
        ${_LIBBSDF_BC_DIR}/libbsdf_spectral_${HS}.bc
    )
    if(MDL_EMBED_LIBBSDF_DEBUG)
        list(APPEND _EMBEDDED_LIBBSDF_BC
            ${_LIBBSDF_BC_DIR}/libbsdf_${HS}_debug.bc
            ${_LIBBSDF_BC_DIR}/libbsdf_spectral_${HS}_debug.bc
        )
    endif()
endforeach()

add_custom_command(
    OUTPUT ${_GENERATED_DIR}/libbsdf_bitcode.h
    COMMAND ${CMAKE_COMMAND} -E echo "Generating libbsdf_bitcode.h ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${python_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf.py ${_GENERATED_DIR} ${_EMBEDDED_LIBBSDF_BC}
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf.py
        ${_EMBEDDED_LIBBSDF_BC}
    VERBATIM
    )

# -------------------------------------------------------------------------------------------------
# Build-time HSM morph verification
# -------------------------------------------------------------------------------------------------
# The runtime morph (hsm8 -> hsm{1,2,4}) in mdl-jit-hsm_xform performs the
# transform only; it does not check the result. Run the offline checker
# (mdl-jit-libbsdf_hsm_patch) against the clang-built hsm4/hsm2/hsm1 references so
# that a libbsdf change which breaks the morph fails the generator_jit build
# immediately. verify returns non-zero on any mismatch, which aborts the build.
set(_HSM_VERIFY_TOOL $<TARGET_FILE:mdl-jit-libbsdf_hsm_patch>)
set(_HSM_VERIFY_STAMP ${_GENERATED_DIR}/libbsdf_hsm_verify.stamp)

# Reference inputs: base hsm8 morphed down to hsm4/hsm2/hsm1, for each of the
# four families (rgb / spectral) x (plain / debug).
set(_HSM_VERIFY_INPUTS
    ${_LIBBSDF_BC_DIR}/libbsdf_hsm8.bc ${_LIBBSDF_BC_DIR}/libbsdf_hsm4.bc
    ${_LIBBSDF_BC_DIR}/libbsdf_hsm2.bc ${_LIBBSDF_BC_DIR}/libbsdf_hsm1.bc
    ${_LIBBSDF_BC_DIR}/libbsdf_hsm8_debug.bc ${_LIBBSDF_BC_DIR}/libbsdf_hsm4_debug.bc
    ${_LIBBSDF_BC_DIR}/libbsdf_hsm2_debug.bc ${_LIBBSDF_BC_DIR}/libbsdf_hsm1_debug.bc
    ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm8.bc ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm4.bc
    ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm2.bc ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm1.bc
    ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm8_debug.bc ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm4_debug.bc
    ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm2_debug.bc ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm1_debug.bc
    )

add_custom_command(
    OUTPUT ${_HSM_VERIFY_STAMP}
    COMMAND ${CMAKE_COMMAND} -E echo "Verifying libbsdf fixed-HSM morph (hsm8 -> hsm4/hsm2/hsm1) ..."
    COMMAND ${_HSM_VERIFY_TOOL} verify --mode rgb --from-n 8
        --base ${_LIBBSDF_BC_DIR}/libbsdf_hsm8.bc
        --ref4 ${_LIBBSDF_BC_DIR}/libbsdf_hsm4.bc
        --ref2 ${_LIBBSDF_BC_DIR}/libbsdf_hsm2.bc
        --ref1 ${_LIBBSDF_BC_DIR}/libbsdf_hsm1.bc
    COMMAND ${_HSM_VERIFY_TOOL} verify --mode rgb --from-n 8
        --base ${_LIBBSDF_BC_DIR}/libbsdf_hsm8_debug.bc
        --ref4 ${_LIBBSDF_BC_DIR}/libbsdf_hsm4_debug.bc
        --ref2 ${_LIBBSDF_BC_DIR}/libbsdf_hsm2_debug.bc
        --ref1 ${_LIBBSDF_BC_DIR}/libbsdf_hsm1_debug.bc
    COMMAND ${_HSM_VERIFY_TOOL} verify --mode spectral --from-n 8
        --base ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm8.bc
        --ref4 ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm4.bc
        --ref2 ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm2.bc
        --ref1 ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm1.bc
    COMMAND ${_HSM_VERIFY_TOOL} verify --mode spectral --from-n 8
        --base ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm8_debug.bc
        --ref4 ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm4_debug.bc
        --ref2 ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm2_debug.bc
        --ref1 ${_LIBBSDF_BC_DIR}/libbsdf_spectral_hsm1_debug.bc
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${CMAKE_COMMAND} -E touch ${_HSM_VERIFY_STAMP}
    DEPENDS
        mdl-jit-libbsdf_hsm_patch
        ${_HSM_VERIFY_INPUTS}
    VERBATIM
    )

add_custom_target(mdl-jit-libbsdf_hsm_verify DEPENDS ${_HSM_VERIFY_STAMP})
add_dependencies(mdl-jit-libbsdf_hsm_verify mdl-jit-libbsdf_hsm_patch mdl-jit-libbsdf)
add_dependencies(${PROJECT_NAME} mdl-jit-libbsdf_hsm_verify)

add_custom_command(
    OUTPUT ${_GENERATED_DIR}/libmdlrt_bitcode.h
    COMMAND ${CMAKE_COMMAND} -E echo "Generating libmdlrt_bitcode.h ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${python_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/gen_libmdlrt.py ${CMAKE_CURRENT_BINARY_DIR}/../libmdlrt/generated/libmdlrt.bc ${_GENERATED_DIR}
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/gen_libmdlrt.py
        ${CMAKE_CURRENT_BINARY_DIR}/../libmdlrt/generated/libmdlrt.bc
    VERBATIM
    )

add_custom_command(
    OUTPUT ${_GENERATED_DIR}/glue_libdevice.h
    COMMAND ${CMAKE_COMMAND} -E echo "Generating glue_libdevice.h ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${python_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/gen_libdevice.py ${devlib_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${_GENERATED_DIR}
    DEPENDS 
        ${CMAKE_CURRENT_SOURCE_DIR}/gen_libdevice.py
        ${CMAKE_CURRENT_SOURCE_DIR}/../libdevice/libdevice.10.bc # try to replace this with the cuda sdk file
    VERBATIM
    )

set(_MULTISCATTER_TABLES
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/beckmann_smith.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/beckmann_vc.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/phong_vc.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/disk_bs.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/ggx_smith.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/ggx_vc.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/sink_vc.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/ward_gm.bin
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/multiscatter_tables/microflake_sheen.bin
    )

add_custom_command(
    OUTPUT ${_GENERATED_DIR}/libbsdf_multiscatter_tables.cpp
    COMMAND ${CMAKE_COMMAND} -E echo "Generating libbsdf_multiscatter_tables.cpp ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${python_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf_data_tables.py "multiscatter" ${_GENERATED_DIR}/libbsdf_multiscatter_tables.cpp ${_MULTISCATTER_TABLES}
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf_data_tables.py
        ${_MULTISCATTER_TABLES}
    VERBATIM
    )
    

set(_GENERAL_TABLES
    ${CMAKE_CURRENT_SOURCE_DIR}/../libbsdf/general_tables/microflake_sheen.bin
    )

add_custom_command(
    OUTPUT ${_GENERATED_DIR}/libbsdf_general_tables.cpp
    COMMAND ${CMAKE_COMMAND} -E echo "Generating libbsdf_general_tables.cpp ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${python_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf_data_tables.py "general" ${_GENERATED_DIR}/libbsdf_general_tables.cpp ${_GENERAL_TABLES}
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/gen_libbsdf_data_tables.py
        ${_GENERAL_TABLES}
    VERBATIM
    )
