#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# -------------------------------------------------------------------------------------------------
# script expects the following variables:
# - __TARGET_ADD_DEPENDENCY_TARGET
# - __TARGET_ADD_DEPENDENCY_DEPENDS
# - __TARGET_ADD_DEPENDENCY_COMPONENTS
# - __TARGET_ADD_DEPENDENCY_NO_RUNTIME_COPY
# - __TARGET_ADD_DEPENDENCY_NO_LINKING
# -------------------------------------------------------------------------------------------------

# assuming we can use a non-modified version some day

# up till then we add a build dependency here
# add includes link dependencies

# set platform dependent variables
if(ARCH_ARM)
    set(_LLVM_PLATFORM_NAME_LOWER_CASE "aarch64")
    set(_LLVM_PLATFORM_NAME_MIXED_CASE "AArch64")
    set(_LLVM_PLATFORM_UTILS LLVM${_LLVM_PLATFORM_NAME_MIXED_CASE}Utils)
else()
    set(_LLVM_PLATFORM_NAME_LOWER_CASE "x86")
    set(_LLVM_PLATFORM_NAME_MIXED_CASE "X86")
    set(_LLVM_PLATFORM_UTILS "")
endif()

# list of llvm Libraries we need
set(_LLVM_LIB_NAMES
    LLVMAggressiveInstCombine
    LLVMAnalysis
    LLVMAsmParser
    LLVMAsmPrinter
    LLVMBinaryFormat
    LLVMBitstreamReader
    LLVMBitReader
    LLVMBitWriter
    LLVMCFGuard
    LLVMCodeGen
    LLVMCore
    LLVMDebugInfoCodeView
    LLVMDebugInfoDWARF
    LLVMDebugInfoPDB
    LLVMDebugInfoMSF
    LLVMDemangle
    LLVMExecutionEngine
    LLVMFrontendOpenMP
    LLVMGlobalISel
    LLVMInstCombine
    LLVMInstrumentation
    LLVMipo
    LLVMIRReader
    LLVMJITLink
    LLVMLinker
    LLVMMC
    LLVMMCDisassembler
    LLVMMCJIT
    LLVMMCParser
    LLVMNVPTXCodeGen
    LLVMNVPTXDesc
    LLVMNVPTXInfo
    LLVMObject
    LLVMOption
    LLVMOrcJIT
    LLVMOrcShared
    LLVMOrcTargetProcess
    LLVMProfileData
    LLVMRemarks
    LLVMRuntimeDyld
    LLVMScalarOpts
    LLVMSelectionDAG
    LLVMSupport
    LLVMTableGen
    LLVMTarget
    LLVMTextAPI
    LLVMTransformUtils
    LLVMVectorize
    LLVM${_LLVM_PLATFORM_NAME_MIXED_CASE}AsmParser
    LLVM${_LLVM_PLATFORM_NAME_MIXED_CASE}CodeGen
    LLVM${_LLVM_PLATFORM_NAME_MIXED_CASE}Desc
    LLVM${_LLVM_PLATFORM_NAME_MIXED_CASE}Disassembler
    LLVM${_LLVM_PLATFORM_NAME_MIXED_CASE}Info
    ${_LLVM_PLATFORM_UTILS}
    )

target_include_directories(${__TARGET_ADD_DEPENDENCY_TARGET} BEFORE
    PRIVATE
        ${mdl-jit-llvm_SOURCE_DIR}/dist/include
        ${mdl-jit-llvm_BINARY_DIR}/dist/include
    )

# Some LLVM headers are generated during the LLVM build (e.g. IR/Attributes.inc
# via TableGen, emitted into ${mdl-jit-llvm_BINARY_DIR}/dist/include). Any
# consumer that includes LLVM headers therefore needs the LLVM build to finish
# first - even one that only includes and does not link (NO_LINKING), such as the
# mdl-jit-hsm_xform static library. Hence this build-order dependency is
# unconditional, while the actual linking below stays gated behind NO_LINKING.
add_dependencies(${__TARGET_ADD_DEPENDENCY_TARGET} mdl-jit-llvm)

if(NOT __TARGET_ADD_DEPENDENCY_NO_LINKING)

    # avoid the transitive dependencies here to be able to create a linker group
    # since we simply link all llvm libs, the transitive dependencies are covered
    foreach(_LIB ${_LLVM_LIB_NAMES})
        list(APPEND _STATIC_LIB_FILE_LIST $<TARGET_FILE:${_LIB}>)
        # add_dependencies(${__TARGET_ADD_DEPENDENCY_TARGET} ${_LIB}) # add dependency manually
    endforeach()

    target_link_libraries(${__TARGET_ADD_DEPENDENCY_TARGET} 
        PRIVATE
            ${LINKER_START_GROUP}
            ${_STATIC_LIB_FILE_LIST}
            ${LINKER_END_GROUP}
            # LLVMSupport uses dlopen()
            ${CMAKE_DL_LIBS}
        )
endif()
