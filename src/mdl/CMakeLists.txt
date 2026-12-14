#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

add_subdirectory(${MDL_SRC_FOLDER}/mdl/jit/llvm)

add_subdirectory(${MDL_SRC_FOLDER}/mdl/codegenerators/generator_code)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/codegenerators/generator_dag)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/compiler/coco)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/compiler/compiler_glsl)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/compiler/compiler_hlsl)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/compiler/compilercore)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/distiller/dist)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/integration/i18n)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/integration/mdlnr)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/jit/libbsdf)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/jit/libmdlrt)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/jit/devlib)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/jit/hsm_xform)
# Build-time checker; must be configured before generator_jit, which runs it as
# a build step to verify the runtime HSM morph against clang-built references.
add_subdirectory(${MDL_SRC_FOLDER}/mdl/jit/libbsdf_hsm_patch)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/jit/generator_jit)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/no_jit/generator_stub)
add_subdirectory(${MDL_SRC_FOLDER}/mdl/runtime)

set(LINKER_DEPENDENCIES_MDL_JIT
    mdl-codegenerators-generator_code
    mdl-codegenerators-generator_dag
    mdl-compiler-compiler_glsl
    mdl-compiler-compiler_hlsl
    mdl-compiler-compilercore
    mdl-distiller-dist
    mdl-integration-i18n
    mdl-integration-mdlnr
    mdl-jit-generator_jit
    mdl-jit-hsm_xform
    mdl-runtime
    CACHE INTERNAL "" FORCE)

set(LINKER_DEPENDENCIES_MDL_NO_JIT
    mdl-codegenerators-generator_code
    mdl-codegenerators-generator_dag
    mdl-compiler-compiler_glsl
    mdl-compiler-compiler_hlsl
    mdl-compiler-compilercore
    mdl-distiller-dist
    mdl-integration-i18n
    mdl-integration-mdlnr
    mdl-no_jit-generator_stub
    mdl-runtime
    CACHE INTERNAL "" FORCE)

