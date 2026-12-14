/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <mi/base/config.h>

#ifdef MI_PLATFORM_WINDOWS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "nvcuda.h"

namespace nvcuda {

// Helper to map CUDA driver error codes to CUDA runtime error codes.
cudaError_t cudaError(CUresult res)
{
    switch (res) {
    /*
     * The API call returned with no errors. In the case of query calls, this
     * can also mean that the operation being queried is complete (see
     * ::cuEventQuery() and ::cuStreamQuery()).
     */
    case CUDA_SUCCESS:
        return cudaSuccess;

    /*
     * This indicates that one or more of the parameters passed to the API call
     * is not within an acceptable range of values.
     */
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;

    /*
     * The API call failed because it was unable to allocate enough memory to
     * perform the requested operation.
     */
    case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;

    /*
     * This indicates that the CUDA driver has not been initialized with
     * ::cuInit() or that initialization has failed.
     */
    case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;

    /*
     * This indicates that the CUDA driver is in the process of shutting down.
     */
    case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorInitializationError;

    /*
     * This indicates profiler is not initialized for this run. This can
     * happen when the application is running with external profiling tools
     * like visual profiler.
     */
    case CUDA_ERROR_PROFILER_DISABLED:
        return cudaErrorProfilerDisabled;

    /*
     * \deprecated
     * This error return is deprecated as of CUDA 5.0. It is no longer an error
     * to attempt to enable/disable the profiling via ::cuProfilerStart or
     * ::cuProfilerStop without initialization.
     */
    case CUDA_ERROR_PROFILER_NOT_INITIALIZED:
        return cudaErrorProfilerNotInitialized;

    /*
     * \deprecated
     * This error return is deprecated as of CUDA 5.0. It is no longer an error
     * to call cuProfilerStart() when profiling is already enabled.
     */
    case CUDA_ERROR_PROFILER_ALREADY_STARTED:
        return cudaErrorProfilerAlreadyStarted;

    /*
     * \deprecated
     * This error return is deprecated as of CUDA 5.0. It is no longer an error
     * to call cuProfilerStop() when profiling is already disabled.
     */
    case CUDA_ERROR_PROFILER_ALREADY_STOPPED:
        return cudaErrorProfilerAlreadyStopped;

    /*
     * This indicates that no CUDA-capable devices were detected by the installed
     * CUDA driver.
     */
    case CUDA_ERROR_NO_DEVICE:
        break;

    /*
     * This indicates that the device ordinal supplied by the user does not
     * correspond to a valid CUDA device.
     */
    case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;

    /*
     * This indicates that the device kernel image is invalid. This can also
     * indicate an invalid CUDA module.
     */
    case CUDA_ERROR_INVALID_IMAGE:
        return cudaErrorInvalidKernelImage;

    /*
     * This most frequently indicates that there is no context bound to the
     * current thread. This can also be returned if the context passed to an
     * API call is not a valid handle (such as a context that has had
     * ::cuCtxDestroy() invoked on it). This can also be returned if a user
     * mixes different API versions (i.e. 3010 context with 3020 API calls).
     * See ::cuCtxGetApiVersion() for more details.
     */
    case CUDA_ERROR_INVALID_CONTEXT:
        break;

    /*
     * This indicated that the context being supplied as a parameter to the
     * API call was already the active context.
     * \deprecated
     * This error return is deprecated as of CUDA 3.2. It is no longer an
     * error to attempt to push the active context via ::cuCtxPushCurrent().
     */
    case CUDA_ERROR_CONTEXT_ALREADY_CURRENT:
        break;

    /*
     * This indicates that a map or register operation has failed.
     */
    case CUDA_ERROR_MAP_FAILED:
        break;

    /*
     * This indicates that an unmap or unregister operation has failed.
     */
    case CUDA_ERROR_UNMAP_FAILED:
        break;

    /*
     * This indicates that the specified array is currently mapped and thus
     * cannot be destroyed.
     */
    case CUDA_ERROR_ARRAY_IS_MAPPED:
        break;

    /*
     * This indicates that the resource is already mapped.
     */
    case CUDA_ERROR_ALREADY_MAPPED:
        break;

    /*
     * This indicates that there is no kernel image available that is suitable
     * for the device. This can occur when a user specifies code generation
     * options for a particular CUDA source file that do not include the
     * corresponding device configuration.
     */
    case CUDA_ERROR_NO_BINARY_FOR_GPU:
        return cudaErrorNoKernelImageForDevice;

    /*
     * This indicates that a resource has already been acquired.
     */
    case CUDA_ERROR_ALREADY_ACQUIRED:
        break;

    /*
     * This indicates that a resource is not mapped.
     */
    case CUDA_ERROR_NOT_MAPPED:
        break;

    /*
     * This indicates that a mapped resource is not available for access as an
     * array.
     */
    case CUDA_ERROR_NOT_MAPPED_AS_ARRAY:
        break;

    /*
     * This indicates that a mapped resource is not available for access as a
     * pointer.
     */
    case CUDA_ERROR_NOT_MAPPED_AS_POINTER:
        break;

    /*
     * This indicates that an uncorrectable ECC error was detected during
     * execution.
     */
    case CUDA_ERROR_ECC_UNCORRECTABLE:
        break;

    /*
     * This indicates that the ::CUlimit passed to the API call is not
     * supported by the active device.
     */
    case CUDA_ERROR_UNSUPPORTED_LIMIT:
        break;

    /*
     * This indicates that the ::CUcontext passed to the API call can
     * only be bound to a single CPU thread at a time but is already
     * bound to a CPU thread.
     */
    case CUDA_ERROR_CONTEXT_ALREADY_IN_USE:
        break;

    /*
     * This indicates that peer access is not supported across the given
     * devices.
     */
    case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED:
        return cudaErrorPeerAccessUnsupported;

    /**
     * This indicates that a PTX JIT compilation failed.
     */
    case CUDA_ERROR_INVALID_PTX:
        return cudaErrorInvalidKernelImage;

    /**
     * This indicates an error with OpenGL or DirectX context.
     */
    case CUDA_ERROR_INVALID_GRAPHICS_CONTEXT:
        return cudaErrorInvalidGraphicsContext;

#if CUDA_VERSION >= 8000
    /**
     * This indicates that an uncorrectable NVLink error was detected during the
     * execution.
     */
    case CUDA_ERROR_NVLINK_UNCORRECTABLE:
        break;
#endif

#if CUDA_VERSION >= 9000
    /**
     * This indicates that the PTX JIT compiler library was not found.
     */
    case CUDA_ERROR_JIT_COMPILER_NOT_FOUND:
        break;
#endif

    /*
     * This indicates that the device kernel source is invalid.
     */
    case CUDA_ERROR_INVALID_SOURCE:
        break;

    /*
     * This indicates that the file specified was not found.
     */
    case CUDA_ERROR_FILE_NOT_FOUND:
        break;

    /*
     * This indicates that a link to a shared object failed to resolve.
     */
    case CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND:
        return cudaErrorSharedObjectSymbolNotFound;

    /*
     * This indicates that initialization of a shared object failed.
     */
    case CUDA_ERROR_SHARED_OBJECT_INIT_FAILED:
        return cudaErrorSharedObjectInitFailed;

    /*
     * This indicates that an OS call failed.
     */
    case CUDA_ERROR_OPERATING_SYSTEM:
        return cudaErrorOperatingSystem;

    /*
     * This indicates that a resource handle passed to the API call was not
     * valid. Resource handles are opaque types like ::CUstream and ::CUevent.
     */
    case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;

    /*
     * This indicates that a named symbol was not found. Examples of symbols
     * are global/constant variable names, texture names, and surface names.
     */
    case CUDA_ERROR_NOT_FOUND:
        return cudaErrorInvalidSymbol;

    /*
     * This indicates that asynchronous operations issued previously have not
     * completed yet. This result is not actually an error, but must be indicated
     * differently than ::CUDA_SUCCESS (which indicates completion). Calls that
     * may return this value include ::cuEventQuery() and ::cuStreamQuery().
     */
    case CUDA_ERROR_NOT_READY:
        return cudaErrorNotReady;

    /*
     * An exception occurred on the device while executing a kernel. Common
     * causes include dereferencing an invalid device pointer and accessing
     * out of bounds shared memory. The context cannot be used, so it must
     * be destroyed (and a new one should be created). All existing device
     * memory allocations from this context are invalid and must be
     * reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_LAUNCH_FAILED:
        return cudaErrorLaunchFailure;

#if CUDA_VERSION >= 9000
    /**
     * This error indicates that the number of blocks launched per grid for a kernel that was
     * launched via either ::cuLaunchCooperativeKernel or ::cuLaunchCooperativeKernelMultiDevice
     * exceeds the maximum number of blocks as allowed by
     * ::cuOccupancyMaxActiveBlocksPerMultiprocessor or
     * ::cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags times the number of multiprocessors
     * as specified by the device attribute ::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT.
     */
    case CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE:
        return cudaErrorCooperativeLaunchTooLarge;
#endif

    /**
     * While executing a kernel, the device encountered a
     * load or store instruction on an invalid memory address.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_ILLEGAL_ADDRESS:
        return cudaErrorIllegalAddress;

    /*
     * This indicates that a launch did not occur because it did not have
     * appropriate resources. This error usually indicates that the user has
     * attempted to pass too many arguments to the device kernel, or the
     * kernel launch specifies too many threads for the kernel's register
     * count. Passing arguments of the wrong size (i.e. a 64-bit pointer
     * when a 32-bit int is expected) is equivalent to passing too many
     * arguments and can also result in this error.
     */
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
        return cudaErrorLaunchOutOfResources;

    /*
     * This indicates that the device kernel took too long to execute. This can
     * only occur if timeouts are enabled - see the device attribute
     * ::CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT for more information. The
     * context cannot be used (and must be destroyed similar to
     * ::CUDA_ERROR_LAUNCH_FAILED). All existing device memory allocations from
     * this context are invalid and must be reconstructed if the program is to
     * continue using CUDA.
     */
    case CUDA_ERROR_LAUNCH_TIMEOUT:
        return cudaErrorLaunchTimeout;

    /*
     * This error indicates a kernel launch that uses an incompatible texturing
     * mode.
     */
    case CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING:
        return cudaErrorLaunchFailure;

    /*
     * This error indicates that a call to ::cuCtxEnablePeerAccess() is
     * trying to re-enable peer access to a context which has already
     * had peer access to it enabled.
     */
    case CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
        return cudaErrorPeerAccessAlreadyEnabled;

    /*
     * This error indicates that ::cuCtxDisablePeerAccess() is
     * trying to disable peer access which has not been enabled yet
     * via ::cuCtxEnablePeerAccess().
     */
    case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED:
        return cudaErrorPeerAccessNotEnabled;

    /*
     * This error indicates that the primary context for the specified device
     * has already been initialized.
     */
    case CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE:
        break;

    /*
     * This error indicates that the context current to the calling thread
     * has been destroyed using ::cuCtxDestroy, or is a primary context which
     * has not yet been initialized.
     */
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
        break;

    /*
     * A device-side assert triggered during kernel execution. The context
     * cannot be used anymore, and must be destroyed. All existing device
     * memory allocations from this context are invalid and must be
     * reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_ASSERT:
        return cudaErrorAssert;

    /*
     * This error indicates that the hardware resources required to enable
     * peer access have been exhausted for one or more of the devices
     * passed to ::cuCtxEnablePeerAccess().
     */
    case CUDA_ERROR_TOO_MANY_PEERS:
        return cudaErrorTooManyPeers;

    /*
     * This error indicates that the memory range passed to ::cuMemHostRegister()
     * has already been registered.
     */
    case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED:
        return cudaErrorHostMemoryAlreadyRegistered;

    /*
     * This error indicates that the pointer passed to ::cuMemHostUnregister()
     * does not correspond to any currently registered memory region.
     */
    case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED:
        return cudaErrorHostMemoryNotRegistered;

    /**
     * While executing a kernel, the device encountered a stack error.
     * This can be due to stack corruption or exceeding the stack size limit.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_HARDWARE_STACK_ERROR:
        return cudaErrorHardwareStackError;

    /**
     * While executing a kernel, the device encountered an illegal instruction.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_ILLEGAL_INSTRUCTION:
        return cudaErrorIllegalInstruction;

    /**
     * While executing a kernel, the device encountered a load or store instruction
     * on a memory address which is not aligned.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_MISALIGNED_ADDRESS:
        return cudaErrorMisalignedAddress;

    /**
     * While executing a kernel, the device encountered an instruction
     * which can only operate on memory locations in certain address spaces
     * (global, shared, or local), but was supplied a memory address not
     * belonging to an allowed address space.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_INVALID_ADDRESS_SPACE:
        return cudaErrorInvalidAddressSpace;

    /**
     * While executing a kernel, the device program counter wrapped its address space.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_INVALID_PC:
        return cudaErrorInvalidPc;

    /*
     * This error indicates that the attempted operation is not permitted.
     */
    case CUDA_ERROR_NOT_PERMITTED:
        return cudaErrorNotPermitted;

    /*
     * This error indicates that the attempted operation is not supported
     * on the current system or device.
     */
    case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;

#if  CUDA_VERSION >= 10000
    /**
    * This error indicates that the system is not yet ready to start any CUDA work.
    * To continue using CUDA, verify the system configuration is in a valid state and all required
    * driver daemons are actively running.
    */
    case CUDA_ERROR_SYSTEM_NOT_READY:
        return cudaErrorSystemNotReady;

    /**
    * The operation is not permitted when the stream is capturing
    */
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
        return cudaErrorStreamCaptureUnsupported;

    /**
    * The current capture sequence on the stream has been invalidated due to a previous error.
    **/
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED:
        return cudaErrorStreamCaptureInvalidated;

    /**
    * The operation would have resulted in a merge of two independent capture sequences.
    */
    case CUDA_ERROR_STREAM_CAPTURE_MERGE:
        return cudaErrorStreamCaptureMerge;

    /**
    * The capture was not initiated in this stream.
    */
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED:
        return cudaErrorStreamCaptureUnmatched;

    /**
    * The capture sequence contains a fork that was not joined to the primary stream.
    */
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED:
        return cudaErrorStreamCaptureUnjoined;

    /**
    * A dependency would have been created which crosses the capture sequence boundary.
    * Only implicit in-stream ordering dependencies are allowed to cross the boundary.
    */
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION:
        return cudaErrorStreamCaptureIsolation;

    /**
    * The operation would have resulted in a disallowed implicit dependency
    * on a current capture sequence from cudaStreamLegacy.
    */
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
        return cudaErrorStreamCaptureImplicit;

    /**
    * The operation is not permitted on an event which was last recorded in a capturing stream.
    */
    case CUDA_ERROR_CAPTURED_EVENT:
        return cudaErrorCapturedEvent;

    /**
    * This indicates that a resource required by the API call is not in a valid state
    * to perform the requested operation.
    */
    case CUDA_ERROR_ILLEGAL_STATE:
        return cudaErrorIllegalState;
#endif

#if CUDA_VERSION >= 10010
    /**
    * This error indicates that there is a mismatch between the versions of
    * the display driver and the CUDA driver. Refer to the compatibility documentation
    * for supported versions.
    */
    case CUDA_ERROR_SYSTEM_DRIVER_MISMATCH:
        return cudaErrorIllegalState;
    /**
    * This error indicates that the system was upgraded to run with forward compatibility
    * but the visible hardware detected by CUDA does not support this configuration.
    * Refer to the compatibility documentation for the supported hardware matrix or ensure
    * that only supported hardware is visible during initialization via the CUDA_VISIBLE_DEVICES
    * environment variable.
    */
    case CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE:
        return cudaErrorCompatNotSupportedOnDevice;
    /**
    * A stream capture sequence not initiated with the ::CU_STREAM_CAPTURE_MODE_RELAXED
    * argument to ::cuStreamBeginCapture was passed to ::cuStreamEndCapture in a
    * different thread.
    */
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD:
        return cudaErrorStreamCaptureWrongThread;
#endif

#if CUDA_VERSION >= 10020
// CUDA 10.2 for ARM doesn't have this
#if !defined(MI_ARCH_ARM_64) || (CUDA_VERSION != 10020)
    /**
     * This error indicates that the timeout specified for the wait operation has lapsed.
     */
    case CUDA_ERROR_TIMEOUT:
        return cudaErrorTimeout;
#endif
    /**
     * This error indicates that the graph update was not performed because it included 
     * changes which violated constraints specific to instantiated graph update.
     */
    case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE:
        return cudaErrorGraphExecUpdateFailure;
#endif

#if  CUDA_VERSION >= 11010
    /**
     * This indicates that the CUDA driver that the application has loaded is a
     * stub library. Applications that run with the stub rather than a real
     * driver loaded will result in CUDA API returning this error.
     */
    case CUDA_ERROR_STUB_LIBRARY:
        return cudaErrorStubLibrary;

    /**
     * This error indicates that the Grid license is not applied.
     */
    case CUDA_ERROR_DEVICE_NOT_LICENSED:
        return cudaErrorDeviceNotLicensed;

    /**
     * This indicates that the provided PTX was compiled with an unsupported toolchain.
     */
    case CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
        return cudaErrorUnsupportedPtxVersion;
#endif

#if  CUDA_VERSION >= 11020
    /**
     * This indicates that the PTX JIT compilation was disabled.
     */
    case CUDA_ERROR_JIT_COMPILATION_DISABLED:
        return cudaErrorJitCompilationDisabled;
#endif

#if  CUDA_VERSION >= 11040
    /**
     * This error indicates that the MPS client failed to connect to the MPS control daemon or the MPS server.
     */
    case CUDA_ERROR_MPS_CONNECTION_FAILED:
        return cudaErrorMpsConnectionFailed;

    /**
     * This error indicates that the remote procedural call between the MPS server and the MPS client failed.
     */
    case CUDA_ERROR_MPS_RPC_FAILURE:
        return cudaErrorMpsRpcFailure;

    /**
     * This error indicates that the MPS server is not ready to accept new MPS client requests.
     * This error can be returned when the MPS server is in the process of recovering from a fatal failure.
     */
    case CUDA_ERROR_MPS_SERVER_NOT_READY:
        return cudaErrorMpsServerNotReady;

    /**
     * This error indicates that the hardware resources required to create MPS client have been exhausted.
     */
    case CUDA_ERROR_MPS_MAX_CLIENTS_REACHED:
        return cudaErrorMpsMaxClientsReached;

    /**
     * This error indicates the the hardware resources required to support device connections have been exhausted.
     */
    case CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED:
        return cudaErrorMpsMaxConnectionsReached;

    /**
     * This indicates that the ::CUexecAffinityType passed to the API call is not
     * supported by the active device.
     */
    case CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY:
        return cudaErrorUnsupportedExecAffinity;
#endif


/* CUDA_ERROR_EXTERNAL_DEVICE appeared in CUDA 11.4.1 but this has the same version as 11.4.0 */
#if  CUDA_VERSION >= 11040
 /**
     * This indicates that an async error has occurred in a device outside of CUDA.
     * If CUDA was waiting for an external device's signal before consuming shared data,
     * the external device signaled an error indicating that the data is not valid for
     * consumption. This leaves the process in an inconsistent state and any further CUDA
     * work will return the same error. To continue using CUDA, the process must be
     * terminated and relaunched.
     */
    case CUDA_ERROR_EXTERNAL_DEVICE:
        return cudaErrorExternalDevice;
#endif

#if  CUDA_VERSION >= 11080
    /**  
     * This indicates that requested CUDA device is unavailable at the current
     * time. Devices are often unavailable due to use of
     * ::CU_COMPUTEMODE_EXCLUSIVE_PROCESS or ::CU_COMPUTEMODE_PROHIBITED.
     */
    case CUDA_ERROR_DEVICE_UNAVAILABLE:
        return cudaErrorDevicesUnavailable;
    /**
     * Indicates a kernel launch error due to cluster misconfiguration.
     */
    case CUDA_ERROR_INVALID_CLUSTER_SIZE:
        return cudaErrorInvalidClusterSize;
#endif

#if CUDA_VERSION >= 11080
    /**
     * This error indicates that the MPS client has been terminated by the server. 
     * To continue using CUDA, the process must be terminated and relaunched.
     */
    case CUDA_ERROR_MPS_CLIENT_TERMINATED:
        return cudaErrorMpsClientTerminated;
#endif

#if CUDA_VERSION >= 12000
    case CUDA_ERROR_CDP_NOT_SUPPORTED:
        return cudaErrorCdpNotSupported;

    case CUDA_ERROR_CDP_VERSION_MISMATCH:
        return cudaErrorCdpVersionMismatch;
#endif

#if CUDA_VERSION >= 12010
    case CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC:
        return cudaErrorUnsupportedDevSideSync;
#endif

#if CUDA_VERSION >= 12030
    case CUDA_ERROR_LOSSY_QUERY:
        return cudaErrorLossyQuery;
#endif

#if CUDA_VERSION >= 12040
#if CUDA_VERSION <  12060
    // CUDA 12.4 and 12.5 does not define the cudaError-values (numeric is same though)
    case CUDA_ERROR_FUNCTION_NOT_LOADED:
        return cudaError_t(CUDA_ERROR_FUNCTION_NOT_LOADED);

    case CUDA_ERROR_INVALID_RESOURCE_TYPE:
        return cudaError_t(CUDA_ERROR_INVALID_RESOURCE_TYPE);

    case CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION:
        return cudaError_t(CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION);
#else
    case CUDA_ERROR_FUNCTION_NOT_LOADED:
        return cudaErrorFunctionNotLoaded;

    case CUDA_ERROR_INVALID_RESOURCE_TYPE:
        return cudaErrorInvalidResourceType;

    case CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION:
        return cudaErrorInvalidResourceConfiguration;
#endif
#endif

#if CUDA_VERSION >= 12080
    case CUDA_ERROR_KEY_ROTATION:
        break;

    case CUDA_ERROR_TENSOR_MEMORY_LEAK:
        return cudaErrorTensorMemoryLeak;

    case CUDA_ERROR_CONTAINED:
        return cudaErrorContained;
#endif

    /*
     * This indicates that an unknown internal error has occurred.
     */
    case CUDA_ERROR_UNKNOWN:
        break;
    }
    return cudaError_t(cudaErrorApiFailureBase + res);
}


// Helper to map CUDA driver error codes to readable strings.
char const *cudaErrorStr(CUresult res)
{
    switch (res) {
    /*
     * The API call returned with no errors. In the case of query calls, this
     * can also mean that the operation being queried is complete (see
     * ::cuEventQuery() and ::cuStreamQuery()).
     */
    case CUDA_SUCCESS:
        return "CUDA_SUCCESS";

    /*
     * This indicates that one or more of the parameters passed to the API call
     * is not within an acceptable range of values.
     */
    case CUDA_ERROR_INVALID_VALUE:
        return "CUDA_ERROR_INVALID_VALUE";

    /*
     * The API call failed because it was unable to allocate enough memory to
     * perform the requested operation.
     */
    case CUDA_ERROR_OUT_OF_MEMORY:
        return "CUDA_ERROR_OUT_OF_MEMORY";

    /*
     * This indicates that the CUDA driver has not been initialized with
     * ::cuInit() or that initialization has failed.
     */
    case CUDA_ERROR_NOT_INITIALIZED:
        return "CUDA_ERROR_NOT_INITIALIZED";

    /*
     * This indicates that the CUDA driver is in the process of shutting down.
     */
    case CUDA_ERROR_DEINITIALIZED:
        return "CUDA_ERROR_DEINITIALIZED";

    /*
     * This indicates profiler is not initialized for this run. This can
     * happen when the application is running with external profiling tools
     * like visual profiler.
     */
    case CUDA_ERROR_PROFILER_DISABLED:
        return "CUDA_ERROR_PROFILER_DISABLED";

    /*
     * \deprecated
     * This error return is deprecated as of CUDA 5.0. It is no longer an error
     * to attempt to enable/disable the profiling via ::cuProfilerStart or
     * ::cuProfilerStop without initialization.
     */
    case CUDA_ERROR_PROFILER_NOT_INITIALIZED:
        return "CUDA_ERROR_PROFILER_NOT_INITIALIZED";

    /*
     * \deprecated
     * This error return is deprecated as of CUDA 5.0. It is no longer an error
     * to call cuProfilerStart() when profiling is already enabled.
     */
    case CUDA_ERROR_PROFILER_ALREADY_STARTED:
        return "CUDA_ERROR_PROFILER_ALREADY_STARTED";

    /*
     * \deprecated
     * This error return is deprecated as of CUDA 5.0. It is no longer an error
     * to call cuProfilerStop() when profiling is already disabled.
     */
    case CUDA_ERROR_PROFILER_ALREADY_STOPPED:
        return "CUDA_ERROR_PROFILER_ALREADY_STOPPED";

    /*
     * This indicates that no CUDA-capable devices were detected by the installed
     * CUDA driver.
     */
    case CUDA_ERROR_NO_DEVICE:
        return "CUDA_ERROR_NO_DEVICE";

    /*
     * This indicates that the device ordinal supplied by the user does not
     * correspond to a valid CUDA device.
     */
    case CUDA_ERROR_INVALID_DEVICE:
        return "CUDA_ERROR_INVALID_DEVICE";

    /*
     * This indicates that the device kernel image is invalid. This can also
     * indicate an invalid CUDA module.
     */
    case CUDA_ERROR_INVALID_IMAGE:
        return "CUDA_ERROR_INVALID_IMAGE";

    /*
     * This most frequently indicates that there is no context bound to the
     * current thread. This can also be returned if the context passed to an
     * API call is not a valid handle (such as a context that has had
     * ::cuCtxDestroy() invoked on it). This can also be returned if a user
     * mixes different API versions (i.e. 3010 context with 3020 API calls).
     * See ::cuCtxGetApiVersion() for more details.
     */
    case CUDA_ERROR_INVALID_CONTEXT:
        return "CUDA_ERROR_INVALID_CONTEXT";

    /*
     * This indicated that the context being supplied as a parameter to the
     * API call was already the active context.
     * \deprecated
     * This error return is deprecated as of CUDA 3.2. It is no longer an
     * error to attempt to push the active context via ::cuCtxPushCurrent().
     */
    case CUDA_ERROR_CONTEXT_ALREADY_CURRENT:
        return "CUDA_ERROR_CONTEXT_ALREADY_CURRENT";

    /*
     * This indicates that a map or register operation has failed.
     */
    case CUDA_ERROR_MAP_FAILED:
        return "CUDA_ERROR_MAP_FAILED";

    /*
     * This indicates that an unmap or unregister operation has failed.
     */
    case CUDA_ERROR_UNMAP_FAILED:
        return "CUDA_ERROR_UNMAP_FAILED";

    /*
     * This indicates that the specified array is currently mapped and thus
     * cannot be destroyed.
     */
    case CUDA_ERROR_ARRAY_IS_MAPPED:
        return "CUDA_ERROR_ARRAY_IS_MAPPED";

    /*
     * This indicates that the resource is already mapped.
     */
    case CUDA_ERROR_ALREADY_MAPPED:
        return "CUDA_ERROR_ALREADY_MAPPED";

    /*
     * This indicates that there is no kernel image available that is suitable
     * for the device. This can occur when a user specifies code generation
     * options for a particular CUDA source file that do not include the
     * corresponding device configuration.
     */
    case CUDA_ERROR_NO_BINARY_FOR_GPU:
        return "CUDA_ERROR_NO_BINARY_FOR_GPU";

    /*
     * This indicates that a resource has already been acquired.
     */
    case CUDA_ERROR_ALREADY_ACQUIRED:
        return "CUDA_ERROR_ALREADY_ACQUIRED";

    /*
     * This indicates that a resource is not mapped.
     */
    case CUDA_ERROR_NOT_MAPPED:
        return "CUDA_ERROR_NOT_MAPPED";

    /*
     * This indicates that a mapped resource is not available for access as an
     * array.
     */
    case CUDA_ERROR_NOT_MAPPED_AS_ARRAY:
        return "CUDA_ERROR_NOT_MAPPED_AS_ARRAY";

    /*
     * This indicates that a mapped resource is not available for access as a
     * pointer.
     */
    case CUDA_ERROR_NOT_MAPPED_AS_POINTER:
        return "CUDA_ERROR_NOT_MAPPED_AS_POINTER";

    /*
     * This indicates that an uncorrectable ECC error was detected during
     * execution.
     */
    case CUDA_ERROR_ECC_UNCORRECTABLE:
        return "CUDA_ERROR_ECC_UNCORRECTABLE";

    /*
     * This indicates that the ::CUlimit passed to the API call is not
     * supported by the active device.
     */
    case CUDA_ERROR_UNSUPPORTED_LIMIT:
        return "CUDA_ERROR_UNSUPPORTED_LIMIT";

    /*
     * This indicates that the ::CUcontext passed to the API call can
     * only be bound to a single CPU thread at a time but is already
     * bound to a CPU thread.
     */
    case CUDA_ERROR_CONTEXT_ALREADY_IN_USE:
        return "CUDA_ERROR_CONTEXT_ALREADY_IN_USE";

    /*
     * This indicates that peer access is not supported across the given
     * devices.
     */
    case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED:
        return "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED";

    /**
     * This indicates that a PTX JIT compilation failed.
     */
    case CUDA_ERROR_INVALID_PTX:
        return "CUDA_ERROR_INVALID_PTX";

    /**
     * This indicates an error with OpenGL or DirectX context.
     */
    case CUDA_ERROR_INVALID_GRAPHICS_CONTEXT:
        return "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT";

#if CUDA_VERSION >= 8000
    /**
     * This indicates that an uncorrectable NVLink error was detected during the
     * execution.
     */
    case CUDA_ERROR_NVLINK_UNCORRECTABLE:
        return "CUDA_ERROR_NVLINK_UNCORRECTABLE";
#endif
        
#if CUDA_VERSION >= 9000
    /**
     * This indicates that the PTX JIT compiler library was not found.
     */
    case CUDA_ERROR_JIT_COMPILER_NOT_FOUND:
        return "CUDA_ERROR_JIT_COMPILER_NOT_FOUND";
#endif

    /*
     * This indicates that the device kernel source is invalid.
     */
    case CUDA_ERROR_INVALID_SOURCE:
        return "CUDA_ERROR_INVALID_SOURCE";

    /*
     * This indicates that the file specified was not found.
     */
    case CUDA_ERROR_FILE_NOT_FOUND:
        return "CUDA_ERROR_FILE_NOT_FOUND";

    /*
     * This indicates that a link to a shared object failed to resolve.
     */
    case CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND:
        return "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND";

    /*
     * This indicates that initialization of a shared object failed.
     */
    case CUDA_ERROR_SHARED_OBJECT_INIT_FAILED:
        return "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED";

    /*
     * This indicates that an OS call failed.
     */
    case CUDA_ERROR_OPERATING_SYSTEM:
        return "CUDA_ERROR_OPERATING_SYSTEM";

    /*
     * This indicates that a resource handle passed to the API call was not
     * valid. Resource handles are opaque types like ::CUstream and ::CUevent.
     */
    case CUDA_ERROR_INVALID_HANDLE:
        return "CUDA_ERROR_INVALID_HANDLE";

    /*
     * This indicates that a named symbol was not found. Examples of symbols
     * are global/constant variable names, texture names, and surface names.
     */
    case CUDA_ERROR_NOT_FOUND:
        return "CUDA_ERROR_NOT_FOUND";

    /*
     * This indicates that asynchronous operations issued previously have not
     * completed yet. This result is not actually an error, but must be indicated
     * differently than ::CUDA_SUCCESS (which indicates completion). Calls that
     * may return this value include ::cuEventQuery() and ::cuStreamQuery().
     */
    case CUDA_ERROR_NOT_READY:
        return "CUDA_ERROR_NOT_READY";

    /*
     * An exception occurred on the device while executing a kernel. Common
     * causes include dereferencing an invalid device pointer and accessing
     * out of bounds shared memory. The context cannot be used, so it must
     * be destroyed (and a new one should be created). All existing device
     * memory allocations from this context are invalid and must be
     * reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_LAUNCH_FAILED:
        return "CUDA_ERROR_LAUNCH_FAILED";

#if CUDA_VERSION >= 9000
    /**
     * This error indicates that the number of blocks launched per grid for a kernel that was
     * launched via either ::cuLaunchCooperativeKernel or ::cuLaunchCooperativeKernelMultiDevice
     * exceeds the maximum number of blocks as allowed by
     * ::cuOccupancyMaxActiveBlocksPerMultiprocessor or
     * ::cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags times the number of multiprocessors
     * as specified by the device attribute ::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT.
     */
    case CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE:
        return "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE";
#endif

    /**
     * While executing a kernel, the device encountered a
     * load or store instruction on an invalid memory address.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_ILLEGAL_ADDRESS:
        return "CUDA_ERROR_ILLEGAL_ADDRESS";

    /*
     * This indicates that a launch did not occur because it did not have
     * appropriate resources. This error usually indicates that the user has
     * attempted to pass too many arguments to the device kernel, or the
     * kernel launch specifies too many threads for the kernel's register
     * count. Passing arguments of the wrong size (i.e. a 64-bit pointer
     * when a 32-bit int is expected) is equivalent to passing too many
     * arguments and can also result in this error.
     */
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
        return "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES";

    /*
     * This indicates that the device kernel took too long to execute. This can
     * only occur if timeouts are enabled - see the device attribute
     * ::CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT for more information. The
     * context cannot be used (and must be destroyed similar to
     * ::CUDA_ERROR_LAUNCH_FAILED). All existing device memory allocations from
     * this context are invalid and must be reconstructed if the program is to
     * continue using CUDA.
     */
    case CUDA_ERROR_LAUNCH_TIMEOUT:
        return "CUDA_ERROR_LAUNCH_TIMEOUT";

    /*
     * This error indicates a kernel launch that uses an incompatible texturing
     * mode.
     */
    case CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING:
        return "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING";

    /*
     * This error indicates that a call to ::cuCtxEnablePeerAccess() is
     * trying to re-enable peer access to a context which has already
     * had peer access to it enabled.
     */
    case CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
        return "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED";

    /*
     * This error indicates that ::cuCtxDisablePeerAccess() is
     * trying to disable peer access which has not been enabled yet
     * via ::cuCtxEnablePeerAccess().
     */
    case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED:
        return "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED";

    /*
     * This error indicates that the primary context for the specified device
     * has already been initialized.
     */
    case CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE:
        return "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE";

    /*
     * This error indicates that the context current to the calling thread
     * has been destroyed using ::cuCtxDestroy, or is a primary context which
     * has not yet been initialized.
     */
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
        return "CUDA_ERROR_CONTEXT_IS_DESTROYED";

    /*
     * A device-side assert triggered during kernel execution. The context
     * cannot be used anymore, and must be destroyed. All existing device
     * memory allocations from this context are invalid and must be
     * reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_ASSERT:
        return "CUDA_ERROR_ASSERT";

    /*
     * This error indicates that the hardware resources required to enable
     * peer access have been exhausted for one or more of the devices
     * passed to ::cuCtxEnablePeerAccess().
     */
    case CUDA_ERROR_TOO_MANY_PEERS:
        return "CUDA_ERROR_TOO_MANY_PEERS";

    /*
     * This error indicates that the memory range passed to ::cuMemHostRegister()
     * has already been registered.
     */
    case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED:
        return "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED";

    /*
     * This error indicates that the pointer passed to ::cuMemHostUnregister()
     * does not correspond to any currently registered memory region.
     */
    case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED:
        return "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED";

    /**
     * While executing a kernel, the device encountered a stack error.
     * This can be due to stack corruption or exceeding the stack size limit.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_HARDWARE_STACK_ERROR:
        return "CUDA_ERROR_HARDWARE_STACK_ERROR";

    /**
     * While executing a kernel, the device encountered an illegal instruction.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_ILLEGAL_INSTRUCTION:
        return "CUDA_ERROR_ILLEGAL_INSTRUCTION";

    /**
     * While executing a kernel, the device encountered a load or store instruction
     * on a memory address which is not aligned.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_MISALIGNED_ADDRESS:
        return "CUDA_ERROR_MISALIGNED_ADDRESS";

    /**
     * While executing a kernel, the device encountered an instruction
     * which can only operate on memory locations in certain address spaces
     * (global, shared, or local), but was supplied a memory address not
     * belonging to an allowed address space.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_INVALID_ADDRESS_SPACE:
        return "CUDA_ERROR_INVALID_ADDRESS_SPACE";

    /**
     * While executing a kernel, the device program counter wrapped its address space.
     * The context cannot be used, so it must be destroyed (and a new one should be created).
     * All existing device memory allocations from this context are invalid
     * and must be reconstructed if the program is to continue using CUDA.
     */
    case CUDA_ERROR_INVALID_PC:
        return "CUDA_ERROR_INVALID_PC";

    /*
     * This error indicates that the attempted operation is not permitted.
     */
    case CUDA_ERROR_NOT_PERMITTED:
        return "CUDA_ERROR_NOT_PERMITTED";

    /*
     * This error indicates that the attempted operation is not supported
     * on the current system or device.
     */
    case CUDA_ERROR_NOT_SUPPORTED:
        return "CUDA_ERROR_NOT_SUPPORTED";

#if CUDA_VERSION >= 10000
    /**
    * This error indicates that the system is not yet ready to start any CUDA work.
    * To continue using CUDA, verify the system configuration is in a valid state and all required
    * driver daemons are actively running.
    */
    case CUDA_ERROR_SYSTEM_NOT_READY:
        return "CUDA_ERROR_SYSTEM_NOT_READY";

    /**
    * The operation is not permitted when the stream is capturing
    */
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
        return "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED";

    /**
    * The current capture sequence on the stream has been invalidated due to a previous error.
    **/
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED:
        return "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED";

    /**
    * The operation would have resulted in a merge of two independent capture sequences.
    */
    case CUDA_ERROR_STREAM_CAPTURE_MERGE:
        return "CUDA_ERROR_STREAM_CAPTURE_MERGE";

    /**
    * The capture was not initiated in this stream.
    */
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED:
        return "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED";

    /**
    * The capture sequence contains a fork that was not joined to the primary stream.
    */
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED:
        return "CUDA_ERROR_STREAM_CAPTURE_UNJOINED";

    /**
    * A dependency would have been created which crosses the capture sequence boundary.
    * Only implicit in-stream ordering dependencies are allowed to cross the boundary.
    */
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION:
        return "CUDA_ERROR_STREAM_CAPTURE_ISOLATION";

    /**
    * The operation would have resulted in a disallowed implicit dependency
    * on a current capture sequence from cudaStreamLegacy.
    */
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
        return "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT";

    /**
    * The operation is not permitted on an event which was last recorded in a capturing stream.
    */
    case CUDA_ERROR_CAPTURED_EVENT:
        return "CUDA_ERROR_CAPTURED_EVENT";

    /**
    * This indicates that a resource required by the API call is not in a valid state
    * to perform the requested operation.
    */
    case CUDA_ERROR_ILLEGAL_STATE:
        return "CUDA_ERROR_ILLEGAL_STATE";
#endif

#if CUDA_VERSION >= 10010
    /**
    * This error indicates that there is a mismatch between the versions of
    * the display driver and the CUDA driver. Refer to the compatibility documentation
    * for supported versions.
    */
    case CUDA_ERROR_SYSTEM_DRIVER_MISMATCH:
        return "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH";
    /**
    * This error indicates that the system was upgraded to run with forward compatibility
    * but the visible hardware detected by CUDA does not support this configuration.
    * Refer to the compatibility documentation for the supported hardware matrix or ensure
    * that only supported hardware is visible during initialization via the CUDA_VISIBLE_DEVICES
    * environment variable.
    */
    case CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE:
        return "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE";
    /**
    * A stream capture sequence not initiated with the ::CU_STREAM_CAPTURE_MODE_RELAXED
    * argument to ::cuStreamBeginCapture was passed to ::cuStreamEndCapture in a
    * different thread.
    */
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD:
        return "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD";
#endif

#if CUDA_VERSION >= 10020
// CUDA 10.2 for ARM doesn't have this
#if !defined(MI_ARCH_ARM_64) || CUDA_VERSION != 10020
    /**
     * This error indicates that the timeout specified for the wait operation has lapsed.
     */
    case CUDA_ERROR_TIMEOUT:
        return "CUDA_ERROR_TIMEOUT";
#endif
    /**
     * This error indicates that the graph update was not performed because it included 
     * changes which violated constraints specific to instantiated graph update.
     */
    case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE:
        return "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE";
#endif

#if  CUDA_VERSION >= 11010
    /**
     * This indicates that the CUDA driver that the application has loaded is a
     * stub library. Applications that run with the stub rather than a real
     * driver loaded will result in CUDA API returning this error.
     */
    case CUDA_ERROR_STUB_LIBRARY:
        return "CUDA_ERROR_STUB_LIBRARY";

    /**
     * This error indicates that the Grid license is not applied.
     */
    case CUDA_ERROR_DEVICE_NOT_LICENSED:
        return "CUDA_ERROR_DEVICE_NOT_LICENSED";

    /**
     * This indicates that the provided PTX was compiled with an unsupported toolchain.
     */
    case CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
        return "CUDA_ERROR_UNSUPPORTED_PTX_VERSION";
#endif

#if  CUDA_VERSION >= 11020
    /**
     * This indicates that the PTX JIT compilation was disabled.
     */
    case CUDA_ERROR_JIT_COMPILATION_DISABLED:
        return "CUDA_ERROR_JIT_COMPILATION_DISABLED";
#endif

#if  CUDA_VERSION >= 11040
    /**
     * This error indicates that the MPS client failed to connect to the MPS control daemon or the MPS server.
     */
    case CUDA_ERROR_MPS_CONNECTION_FAILED:
        return "CUDA_ERROR_MPS_CONNECTION_FAILED";

    /**
     * This error indicates that the remote procedural call between the MPS server and the MPS client failed.
     */
    case CUDA_ERROR_MPS_RPC_FAILURE:
        return "CUDA_ERROR_MPS_RPC_FAILURE";

    /**
     * This error indicates that the MPS server is not ready to accept new MPS client requests.
     * This error can be returned when the MPS server is in the process of recovering from a fatal failure.
     */
    case CUDA_ERROR_MPS_SERVER_NOT_READY:
        return "CUDA_ERROR_MPS_SERVER_NOT_READY";

    /**
     * This error indicates that the hardware resources required to create MPS client have been exhausted.
     */
    case CUDA_ERROR_MPS_MAX_CLIENTS_REACHED:
        return "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED";

    /**
     * This error indicates the the hardware resources required to support device connections have been exhausted.
     */
    case CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED:
        return "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED";

    /**
     * This indicates that the ::CUexecAffinityType passed to the API call is not
     * supported by the active device.
     */
    case CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY:
        return "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY";
#endif

/* CUDA_ERROR_EXTERNAL_DEVICE appeared in CUDA 11.4.1 but this has the same version as 11.4.0 */
#if  CUDA_VERSION >= 11040
 /**
     * This indicates that an async error has occurred in a device outside of CUDA.
     * If CUDA was waiting for an external device's signal before consuming shared data,
     * the external device signaled an error indicating that the data is not valid for
     * consumption. This leaves the process in an inconsistent state and any further CUDA
     * work will return the same error. To continue using CUDA, the process must be
     * terminated and relaunched.
     */
    case CUDA_ERROR_EXTERNAL_DEVICE:
        return "CUDA_ERROR_EXTERNAL_DEVICE";
#endif

#if  CUDA_VERSION >= 11080
    /**  
     * This indicates that requested CUDA device is unavailable at the current
     * time. Devices are often unavailable due to use of
     * ::CU_COMPUTEMODE_EXCLUSIVE_PROCESS or ::CU_COMPUTEMODE_PROHIBITED.
     */
    case CUDA_ERROR_DEVICE_UNAVAILABLE:
        return "CUDA_ERROR_DEVICE_UNAVAILABLE";
    /**
     * Indicates a kernel launch error due to cluster misconfiguration.
     */
    case CUDA_ERROR_INVALID_CLUSTER_SIZE:
        return "CUDA_ERROR_INVALID_CLUSTER_SIZE";
#endif

#if CUDA_VERSION >= 11080
    /**
     * This error indicates that the MPS client has been terminated by the server. 
     * To continue using CUDA, the process must be terminated and relaunched.
     */
    case CUDA_ERROR_MPS_CLIENT_TERMINATED:
        return "CUDA_ERROR_MPS_CLIENT_TERMINATED";
#endif

#if CUDA_VERSION >= 12000
    case CUDA_ERROR_CDP_NOT_SUPPORTED:
        return "CUDA_ERROR_CDP_NOT_SUPPORTED";

    case CUDA_ERROR_CDP_VERSION_MISMATCH:
        return "CUDA_ERROR_CDP_VERSION_MISMATCH";
#endif

#if CUDA_VERSION >= 12010
    case CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC:
        return "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC";
#endif

#if CUDA_VERSION >= 12030
    case CUDA_ERROR_LOSSY_QUERY:
        return "CUDA_ERROR_LOSSY_QUERY";
#endif

#if CUDA_VERSION >= 12040
    case CUDA_ERROR_FUNCTION_NOT_LOADED:
        return "CUDA_ERROR_FUNCTION_NOT_LOADED";

    case CUDA_ERROR_INVALID_RESOURCE_TYPE:
        return "CUDA_ERROR_INVALID_RESOURCE_TYPE";

    case CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION:
        return "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION";
#endif

#if CUDA_VERSION >= 12080
    case CUDA_ERROR_KEY_ROTATION:
        return "CUDA_ERROR_KEY_ROTATION";

    case CUDA_ERROR_TENSOR_MEMORY_LEAK:
        return "CUDA_ERROR_TENSOR_MEMORY_LEAK";

    case CUDA_ERROR_CONTAINED:
        return "CUDA_ERROR_CONTAINED";
#endif

    /*
     * This indicates that an unknown internal error has occurred.
     */
    case CUDA_ERROR_UNKNOWN:
        return "CUDA_ERROR_UNKNOWN";
    }
    return "unknown error";
}


#ifdef MI_PLATFORM_WINDOWS
#  define CUDA_LIB_NAME "nvcuda"
#elif defined(MI_PLATFORM_MACOSX)
#  define CUDA_LIB_NAME "libcuda.dylib"
#else // linux
#  define CUDA_LIB_NAME "libcuda.so.1"
#endif

// Constructor.
Shared_library::Shared_library()
: m_library(nullptr)
, m_loaded(false)
{
}

// Destructor.
Shared_library::~Shared_library()
{
    unload();
}

// Lookup a symbol.
void *Shared_library::lookup_symbol(char const *symbol)
{
    if (!m_loaded)
        return NULL;
#ifdef MI_PLATFORM_WINDOWS
    return (void *)GetProcAddress(HMODULE(m_library), symbol);
#else // POSIX
    return (void *)dlsym(m_library, symbol);
#endif
}

// Load the library.
void Shared_library::load(char const *name)
{
    if (m_loaded)
        unload();

#ifdef MI_PLATFORM_WINDOWS
    if (name) {
        m_library = (void *)LoadLibraryA(name);
        m_loaded = m_library != NULL;
    } else {
        m_library = NULL;
        m_loaded = true;
    }
#else // POSIX
#if defined(MI_PLATFORM_MACOSX)
    // try with explicit path
    m_library = dlopen("/usr/local/cuda/lib/libcuda.dylib", RTLD_NOW);
    if (m_library == NULL)
#endif
    m_library = dlopen(name, RTLD_NOW);
    m_loaded = m_library != NULL;
#endif
}

// Unload the library.
void Shared_library::unload()
{
#ifdef MI_PLATFORM_WINDOWS
    if (m_library)
        FreeLibrary(HMODULE(m_library));
#else // POSIX
    if (m_library)
        dlclose(m_library);
#endif
    m_loaded = false;
    m_library = nullptr;
}

// Constructor.
Driver_functions::Driver_functions()
: m_driver_dll()
, m_cacheConfigAvailable(true)
, m_sharedConfigAvailable(true)
, m_profilerAvailable(true)
, m_cuInit(nullptr)
, m_cuDeviceGet(nullptr)
, m_cuDeviceGetCount(nullptr)
, m_cuDeviceGetName(nullptr)
, m_cuDeviceComputeCapability(nullptr)
, m_cuDeviceTotalMem_v2(nullptr)
, m_cuDeviceGetAttribute(nullptr)
, m_cuDriverGetVersion(nullptr)
, m_cuCtxCreate_v2(nullptr)
, m_cuCtxDestroy(nullptr)
, m_cuCtxSetLimit(nullptr)
, m_cuCtxGetLimit(nullptr)
, m_cuCtxSetCurrent(nullptr)
, m_cuCtxGetCurrent(nullptr)
, m_cuCtxGetDevice(nullptr)
, m_cuCtxGetFlags(nullptr)
, m_cuCtxGetApiVersion(nullptr)
, m_cuCtxPushCurrent(nullptr)
, m_cuCtxPopCurrent(nullptr)
, m_cuCtxSynchronize(nullptr)
, m_cuModuleLoad(nullptr)
, m_cuModuleLoadData(nullptr)
, m_cuModuleLoadDataEx(nullptr)
, m_cuModuleLoadFatBinary(nullptr)
, m_cuModuleUnload(nullptr)
, m_cuModuleGetFunction(nullptr)
, m_cuModuleGetGlobal_v2(nullptr)
, m_cuModuleGetTexRef(nullptr)
, m_cuLinkCreate(nullptr)
, m_cuLinkAddData(nullptr)
, m_cuLinkAddFile(nullptr)
, m_cuLinkComplete(nullptr)
, m_cuLinkDestroy(nullptr)
, m_cuMemGetInfo_v2(nullptr)
, m_cuMemAlloc_v2(nullptr)
, m_cuMemAllocPitch_v2(nullptr)
, m_cuMemFree_v2(nullptr)
, m_cuMemGetAddressRange_v2(nullptr)
, m_cuMemAllocHost_v2(nullptr)
, m_cuMemFreeHost(nullptr)
, m_cuMemHostAlloc(nullptr)
, m_cuMemHostGetDevicePointer_v2(nullptr)
, m_cuMemcpyHtoD_v2(nullptr)
, m_cuMemcpyDtoH_v2(nullptr)
, m_cuMemcpyDtoD_v2(nullptr)
, m_cuMemcpyDtoA_v2(nullptr)
, m_cuMemcpyAtoD_v2(nullptr)
, m_cuMemcpyHtoA_v2(nullptr)
, m_cuMemcpyAtoH_v2(nullptr)
, m_cuMemcpyAtoA_v2(nullptr)
, m_cuMemcpyHtoAAsync_v2(nullptr)
, m_cuMemcpyAtoHAsync_v2(nullptr)
, m_cuMemcpyPeer(nullptr)
, m_cuMemcpyPeerAsync(nullptr)
, m_cuMemcpy2D_v2(nullptr)
, m_cuMemcpy2DUnaligned_v2(nullptr)
, m_cuMemcpy3D_v2(nullptr)
, m_cuMemcpyHtoDAsync_v2(nullptr)
, m_cuMemcpyDtoHAsync_v2(nullptr)
, m_cuMemcpyDtoDAsync_v2(nullptr)
, m_cuMemcpy2DAsync_v2(nullptr)
, m_cuMemcpy3DAsync_v2(nullptr)
, m_cuMemcpy3DPeer(nullptr)
, m_cuMemcpy3DPeerAsync(nullptr)
, m_cuMemsetD8_v2(nullptr)
, m_cuMemsetD16_v2(nullptr)
, m_cuMemsetD32_v2(nullptr)
, m_cuMemsetD32Async(nullptr)
, m_cuMemsetD2D8_v2(nullptr)
, m_cuMemsetD2D16_v2(nullptr)
, m_cuMemsetD2D32_v2(nullptr)
, m_cuArrayCreate_v2(nullptr)
, m_cuArrayGetDescriptor_v2(nullptr)
, m_cuArrayDestroy(nullptr)
, m_cuArray3DCreate_v2(nullptr)
, m_cuArray3DGetDescriptor_v2(nullptr)
, m_cuStreamCreate(nullptr)
, m_cuStreamQuery(nullptr)
, m_cuStreamSynchronize(nullptr)
, m_cuStreamDestroy(nullptr)
, m_cuEventCreate(nullptr)
, m_cuEventRecord(nullptr)
, m_cuEventQuery(nullptr)
, m_cuEventSynchronize(nullptr)
, m_cuEventDestroy(nullptr)
, m_cuEventElapsedTime(nullptr)
, m_cuFuncSetBlockShape(nullptr)
, m_cuFuncSetSharedSize(nullptr)
, m_cuFuncGetAttribute(nullptr)
, m_cuParamSetSize(nullptr)
, m_cuParamSetv(nullptr)
, m_cuPointerGetAttribute(nullptr)
, m_cuPointerGetAttributes(nullptr)
, m_cuLaunchGrid(nullptr)
, m_cuLaunchGridAsync(nullptr)
, m_cuParamSetTexRef(nullptr)
, m_cuTexRefSetArray(nullptr)
, m_cuTexRefSetAddress_v2(nullptr)
, m_cuTexRefSetAddress2D_v2(nullptr)
, m_cuTexRefSetFormat(nullptr)
, m_cuTexRefSetAddressMode(nullptr)
, m_cuTexRefSetFilterMode(nullptr)
, m_cuTexRefSetFlags(nullptr)
, m_cuTexRefGetAddress_v2(nullptr)
, m_cuTexRefGetArray(nullptr)
, m_cuTexRefGetAddressMode(nullptr)
, m_cuTexRefGetFilterMode(nullptr)
, m_cuTexRefGetFormat(nullptr)
, m_cuTexRefGetFlags(nullptr)
, m_cuTexObjectCreate(nullptr)
, m_cuTexObjectDestroy(nullptr)
, m_cuGraphicsResourceGetMappedPointer_v2(nullptr)
, m_cuFuncSetCacheConfig(nullptr)
, m_cuFuncSetSharedMemConfig(nullptr)
, m_cuLaunchKernel(nullptr)
, m_cuGetErrorString(nullptr)
, m_cuGetExportTable(nullptr)
{
}

const char * Driver_functions::getDllName() const
{
    return CUDA_LIB_NAME;
}

// Load the driver API.
bool Driver_functions::loadCuda()
{
#ifdef HAS_CUDA
    m_driver_dll.load(CUDA_LIB_NAME);
#if !defined(MI_PLATFORM_WINDOWS) && !defined(MI_PLATFORM_MACOSX)
    if (!m_driver_dll.is_loaded())
        m_driver_dll.load("libcuda.so");
#endif
#endif
    if (isCudaAvailable()) {

        // TODO report error on failure
#define GETFUNC(name) if (nullptr == (m_##name = (name##_t)getFunc(#name))) { \
    m_driver_dll.unload(); return false; }

        GETFUNC(cuInit);
        GETFUNC(cuDeviceGet);
        GETFUNC(cuDeviceGetCount);
        GETFUNC(cuDeviceGetName);
        GETFUNC(cuDeviceComputeCapability);
        GETFUNC(cuDeviceTotalMem_v2);
        GETFUNC(cuDeviceGetAttribute);
        GETFUNC(cuDriverGetVersion);
        GETFUNC(cuCtxCreate_v2);
        GETFUNC(cuCtxDestroy);
        GETFUNC(cuCtxSetLimit);
        GETFUNC(cuCtxGetLimit);
        GETFUNC(cuCtxSetCurrent);
        GETFUNC(cuCtxGetCurrent);
        GETFUNC(cuCtxGetDevice);
        GETFUNC(cuCtxGetFlags);
        GETFUNC(cuCtxGetApiVersion);
        GETFUNC(cuCtxPushCurrent);
        GETFUNC(cuCtxPopCurrent);
        GETFUNC(cuCtxSynchronize);
        GETFUNC(cuModuleLoad);
        GETFUNC(cuModuleLoadData);
        GETFUNC(cuModuleLoadDataEx);
        GETFUNC(cuModuleLoadFatBinary);
        GETFUNC(cuModuleUnload);
        GETFUNC(cuModuleGetFunction);
        GETFUNC(cuModuleGetGlobal_v2);
        GETFUNC(cuModuleGetTexRef);
        GETFUNC(cuLinkCreate);
        GETFUNC(cuLinkAddData);
        GETFUNC(cuLinkAddFile);
        GETFUNC(cuLinkComplete);
        GETFUNC(cuLinkDestroy);
        GETFUNC(cuMemGetInfo_v2);
        GETFUNC(cuMemAlloc_v2);
        GETFUNC(cuMemAllocPitch_v2);
        GETFUNC(cuMemFree_v2);
        GETFUNC(cuMemGetAddressRange_v2);
        GETFUNC(cuMemAllocHost_v2);
        GETFUNC(cuMemFreeHost);
        GETFUNC(cuMemHostAlloc);
        GETFUNC(cuMemHostGetDevicePointer_v2);
        GETFUNC(cuMemcpyHtoD_v2);
        GETFUNC(cuMemcpyDtoH_v2);
        GETFUNC(cuMemcpyDtoD_v2);
        GETFUNC(cuMemcpyDtoA_v2);
        GETFUNC(cuMemcpyAtoD_v2);
        GETFUNC(cuMemcpyHtoA_v2);
        GETFUNC(cuMemcpyAtoH_v2);
        GETFUNC(cuMemcpyAtoA_v2);
        GETFUNC(cuMemcpyHtoAAsync_v2);
        GETFUNC(cuMemcpyAtoHAsync_v2);
        GETFUNC(cuMemcpyPeer);
        GETFUNC(cuMemcpyPeerAsync);
        GETFUNC(cuMemcpy2D_v2);
        GETFUNC(cuMemcpy2DUnaligned_v2);
        GETFUNC(cuMemcpy3D_v2);
        GETFUNC(cuMemcpyHtoDAsync_v2);
        GETFUNC(cuMemcpyDtoHAsync_v2);
        GETFUNC(cuMemcpyDtoDAsync_v2);
        GETFUNC(cuMemcpy2DAsync_v2);
        GETFUNC(cuMemcpy3DAsync_v2);
        GETFUNC(cuMemcpy3DPeer);
        GETFUNC(cuMemcpy3DPeerAsync);
        GETFUNC(cuMemsetD8_v2);
        GETFUNC(cuMemsetD16_v2);
        GETFUNC(cuMemsetD32_v2);
        GETFUNC(cuMemsetD32Async);
        GETFUNC(cuMemsetD2D8_v2);
        GETFUNC(cuMemsetD2D16_v2);
        GETFUNC(cuMemsetD2D32_v2);
        GETFUNC(cuArrayCreate_v2);
        GETFUNC(cuArrayGetDescriptor_v2);
        GETFUNC(cuArrayDestroy);
        GETFUNC(cuArray3DCreate_v2);
        GETFUNC(cuArray3DGetDescriptor_v2);
        GETFUNC(cuStreamCreate);
        GETFUNC(cuStreamQuery);
        GETFUNC(cuStreamSynchronize);
        GETFUNC(cuStreamDestroy);
        GETFUNC(cuEventCreate);
        GETFUNC(cuEventRecord);
        GETFUNC(cuEventQuery);
        GETFUNC(cuEventSynchronize);
        GETFUNC(cuEventDestroy);
        GETFUNC(cuEventElapsedTime);
        GETFUNC(cuFuncSetBlockShape);
        GETFUNC(cuFuncSetSharedSize);
        GETFUNC(cuFuncGetAttribute);
        GETFUNC(cuParamSetSize);
        GETFUNC(cuParamSetv);
        GETFUNC(cuPointerGetAttribute);
        GETFUNC(cuPointerGetAttributes);
        GETFUNC(cuLaunchGrid);
        GETFUNC(cuLaunchGridAsync);
        GETFUNC(cuParamSetTexRef);
        GETFUNC(cuTexRefSetArray);
        GETFUNC(cuTexRefSetAddress_v2);
        GETFUNC(cuTexRefSetAddress2D_v2);
        GETFUNC(cuTexRefSetFormat);
        GETFUNC(cuTexRefSetAddressMode);
        GETFUNC(cuTexRefSetFilterMode);
        GETFUNC(cuTexRefSetFlags);
        GETFUNC(cuTexRefGetAddress_v2);
        GETFUNC(cuTexRefGetArray);
        GETFUNC(cuTexRefGetAddressMode);
        GETFUNC(cuTexRefGetFilterMode);
        GETFUNC(cuTexRefGetFormat);
        GETFUNC(cuTexRefGetFlags);
        GETFUNC(cuTexObjectCreate);
        GETFUNC(cuTexObjectDestroy);
        GETFUNC(cuGraphicsResourceGetMappedPointer_v2);
        GETFUNC(cuFuncSetCacheConfig);
        GETFUNC(cuFuncSetSharedMemConfig);
        GETFUNC(cuLaunchKernel);
        GETFUNC(cuGetErrorString);
        GETFUNC(cuGetExportTable);

#undef GETFUNC

        CUresult res = cuInit(0);
        if (res != CUDA_SUCCESS) {
            // init failed, unusable
            m_driver_dll.unload();
        }
    }
    return isCudaAvailable();
}

void Driver_functions::unloadCuda()
{
    m_driver_dll.unload();
}

// Get a function from the nvcuda dll.
void *Driver_functions::getFunc(char const *name)
{
    return m_driver_dll.lookup_symbol(name);
}

// Driver functions

CUresult Driver_functions::cuInit(unsigned int Flags) const
{
    return m_cuInit(Flags);
}

CUresult Driver_functions::cuDeviceGet(CUdevice *device, int ordinal) const
{
    return m_cuDeviceGet(device, ordinal);
}

CUresult Driver_functions::cuDeviceGetCount(int *count) const
{
    return m_cuDeviceGetCount(count);
}

CUresult Driver_functions::cuDeviceGetName(char *name, int len, CUdevice dev) const
{
    return m_cuDeviceGetName(name, len, dev);
}

CUresult Driver_functions::cuDeviceComputeCapability(int *major, int *minor, CUdevice dev) const
{
    return m_cuDeviceComputeCapability(major, minor, dev);
}

CUresult Driver_functions::cuDeviceTotalMem(size_t *bytes, CUdevice dev) const
{
    return m_cuDeviceTotalMem_v2(bytes, dev);
}

CUresult Driver_functions::cuDeviceGetAttribute(
        int *pi, CUdevice_attribute attrib, CUdevice dev
        ) const
{
    return m_cuDeviceGetAttribute(pi, attrib, dev);
}

CUresult Driver_functions::cuDriverGetVersion(int *ver) const
{
    return m_cuDriverGetVersion(ver);
}

CUresult Driver_functions::cuCtxCreate (CUcontext *pctx, unsigned int flags, CUdevice dev) const
{
    return m_cuCtxCreate_v2(pctx, flags, dev);
}

CUresult Driver_functions::cuCtxDestroy(CUcontext ctx) const
{
    return m_cuCtxDestroy(ctx);
}

CUresult Driver_functions::cuCtxSetLimit(CUlimit limit, size_t value) const
{
    return m_cuCtxSetLimit(limit, value);
}

CUresult Driver_functions::cuCtxGetLimit(size_t *pvalue, CUlimit limit) const
{
    return m_cuCtxGetLimit(pvalue, limit);
}

CUresult Driver_functions::cuCtxGetCurrent(CUcontext *pctx ) const
{
    return m_cuCtxGetCurrent(pctx);
}

CUresult Driver_functions::cuCtxSetCurrent(CUcontext ctx) const
{
    return m_cuCtxSetCurrent(ctx);
}

CUresult Driver_functions::cuCtxGetDevice(CUdevice *pdev) const
{
    return m_cuCtxGetDevice(pdev);
}

CUresult Driver_functions::cuCtxGetFlags(unsigned int* flags) const
{
    return m_cuCtxGetFlags(flags);
}

CUresult Driver_functions::cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) const
{
    return m_cuCtxGetApiVersion(ctx, version);
}

CUresult Driver_functions::cuCtxPushCurrent(CUcontext ctx) const
{
    return m_cuCtxPushCurrent(ctx);
}

CUresult Driver_functions::cuCtxPopCurrent(CUcontext *pctx) const
{
    return m_cuCtxPopCurrent(pctx);
}

CUresult Driver_functions::cuCtxSynchronize() const
{
    return m_cuCtxSynchronize();
}

CUresult Driver_functions::cuModuleLoad(CUmodule *module, char const *fname) const
{
    return m_cuModuleLoad(module, fname);
}

CUresult Driver_functions::cuModuleLoadData(CUmodule *module, void const *image) const
{
    return m_cuModuleLoadData(module, image);
}

CUresult Driver_functions::cuModuleLoadDataEx(
    CUmodule     *module,
    void const   *image,
    unsigned int numOptions,
    CUjit_option *options,
    void         **optionValues) const
{
    return m_cuModuleLoadDataEx(module, image, numOptions, options, optionValues);
}

CUresult Driver_functions::cuModuleLoadFatBinary(CUmodule *module, void const *fatCubin) const
{
    return m_cuModuleLoadFatBinary(module, fatCubin);
}

CUresult Driver_functions::cuModuleUnload(CUmodule hmod) const
{
    return m_cuModuleUnload(hmod);
}

CUresult Driver_functions::cuModuleGetFunction(
        CUfunction *hfunc, CUmodule hmod, char const *name) const
{
    return m_cuModuleGetFunction(hfunc, hmod, name);
}

CUresult Driver_functions::cuModuleGetGlobal(
    CUdeviceptr *dptr,
    size_t      *bytes,
    CUmodule    hmod,
    char const  *name) const
{
    return m_cuModuleGetGlobal_v2(dptr, bytes, hmod, name);
}

CUresult Driver_functions::cuModuleGetTexRef(
        CUtexref *pTexRef, CUmodule hmod, char const *name) const
{
    return m_cuModuleGetTexRef(pTexRef, hmod, name);
}

CUresult Driver_functions::cuLinkCreate(
    unsigned int numOptions,
    CUjit_option *options,
    void         **optionValues,
    CUlinkState  *stateOut) const
{
    return m_cuLinkCreate(numOptions, options, optionValues, stateOut);
}

CUresult Driver_functions::cuLinkAddData(
    CUlinkState    state,
    CUjitInputType type,
    void           *data,
    size_t         size,
    char const     *name,
    unsigned int   numOptions,
    CUjit_option   *options,
    void           **optionValues) const
{
    return m_cuLinkAddData(state, type, data, size, name, numOptions, options, optionValues);
}

CUresult Driver_functions::cuLinkAddFile(
    CUlinkState    state,
    CUjitInputType type,
    char const     *path,
    unsigned int   numOptions,
    CUjit_option  *options,
    void          **optionValues) const
{
    return m_cuLinkAddFile(state, type, path, numOptions, options, optionValues);
}

CUresult Driver_functions::cuLinkComplete(
        CUlinkState state, void **cubinOut, size_t *sizeOut) const
{
    return m_cuLinkComplete(state, cubinOut, sizeOut);
}

CUresult Driver_functions::cuLinkDestroy(CUlinkState state) const
{
    return m_cuLinkDestroy(state);
}

CUresult Driver_functions::cuMemGetInfo(size_t *free, size_t *total) const
{
    return m_cuMemGetInfo_v2(free, total);
}

CUresult Driver_functions::cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) const
{
    return m_cuMemAlloc_v2(dptr, bytesize);
}

CUresult Driver_functions::cuMemAllocPitch(
    CUdeviceptr  *dptr,
    size_t       *pPitch,
    size_t       WidthInBytes,
    size_t       Height,
    unsigned int ElementSizeBytes) const
{
    return m_cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
}

CUresult Driver_functions::cuMemFree(CUdeviceptr dptr) const
{
    return m_cuMemFree_v2(dptr);
}

CUresult Driver_functions::cuMemGetAddressRange(
    CUdeviceptr *pbase,
    size_t      *psize,
    CUdeviceptr dptr) const
{
    return m_cuMemGetAddressRange_v2(pbase, psize, dptr);
}

CUresult Driver_functions::cuMemAllocHost(void **pp, size_t bytesize) const
{
    return m_cuMemAllocHost_v2(pp, bytesize);
}

CUresult Driver_functions::cuMemFreeHost(void *p) const
{
    return m_cuMemFreeHost(p);
}

CUresult Driver_functions::cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags) const
{
    return m_cuMemHostAlloc(pp, bytesize, Flags);
}

CUresult Driver_functions::cuMemHostGetDevicePointer(
    CUdeviceptr *pdptr,
    void        *p,
    unsigned int Flags) const
{
    return m_cuMemHostGetDevicePointer_v2(pdptr, p, Flags);
}

CUresult Driver_functions::cuMemcpyHtoD(
    CUdeviceptr dstDevice, void const *srcHost, size_t ByteCount) const
{
    return m_cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount);
}

CUresult Driver_functions::cuMemcpyDtoH(
        void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) const
{
    return m_cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}

CUresult Driver_functions::cuMemcpyDtoD(
    CUdeviceptr dstDevice,
    CUdeviceptr srcDevice,
    size_t      ByteCount) const
{
    return m_cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}

CUresult Driver_functions::cuMemcpyDtoA(
    CUarray     dstArray,
    size_t      dstOffset,
    CUdeviceptr srcDevice,
    size_t      ByteCount) const
{
    return m_cuMemcpyDtoA_v2(dstArray, dstOffset, srcDevice, ByteCount);
}

CUresult Driver_functions::cuMemcpyAtoD(
    CUdeviceptr dstDevice,
    CUarray     srcArray,
    size_t      srcOffset,
    size_t      ByteCount) const
{
    return m_cuMemcpyAtoD_v2(dstDevice, srcArray, srcOffset, ByteCount);
}

CUresult Driver_functions::cuMemcpyHtoA(
    CUarray    dstArray,
    size_t     dstOffset,
    void const *srcHost,
    size_t     ByteCount) const
{
    return m_cuMemcpyHtoA_v2(dstArray, dstOffset, srcHost, ByteCount);
}

CUresult Driver_functions::cuMemcpyAtoH(
    void    *dstHost,
    CUarray srcArray,
    size_t  srcOffset,
    size_t  ByteCount) const
{
    return m_cuMemcpyAtoH_v2(dstHost, srcArray, srcOffset, ByteCount);
}

CUresult Driver_functions::cuMemcpyAtoA(
    CUarray dstArray,
    size_t  dstOffset,
    CUarray srcArray,
    size_t  srcOffset,
    size_t  ByteCount) const
{
    return m_cuMemcpyAtoA_v2(dstArray, dstOffset, srcArray, srcOffset, ByteCount);
}

CUresult Driver_functions::cuMemcpyHtoAAsync(
    CUarray    dstArray,
    size_t     dstOffset,
    void const *srcHost,
    size_t     ByteCount,
    CUstream   hStream) const
{
    return m_cuMemcpyHtoAAsync_v2(dstArray, dstOffset, srcHost, ByteCount, hStream);
}

CUresult Driver_functions::cuMemcpyAtoHAsync(
    void     *dstHost,
    CUarray  srcArray,
    size_t   srcOffset,
    size_t   ByteCount,
    CUstream hStream) const
{
    return m_cuMemcpyAtoHAsync_v2(dstHost, srcArray, srcOffset, ByteCount, hStream);
}

CUresult Driver_functions::cuMemcpyPeer(
    CUdeviceptr dstDevice,
    CUcontext   dstContext,
    CUdeviceptr srcDevice,
    CUcontext   srcContext,
    size_t      bytes) const
{
    return m_cuMemcpyPeer(dstDevice, dstContext, srcDevice, srcContext, bytes);
}

CUresult Driver_functions::cuMemcpyPeerAsync(
    CUdeviceptr dstDevice,
    CUcontext   dstContext,
    CUdeviceptr srcDevice,
    CUcontext   srcContext,
    size_t      bytes,
    CUstream    hstream) const
{
    return m_cuMemcpyPeerAsync(dstDevice, dstContext, srcDevice, srcContext, bytes, hstream);
}


CUresult Driver_functions::cuMemcpy2D(CUDA_MEMCPY2D const *pCopy) const
{
    return m_cuMemcpy2D_v2( pCopy );
}

CUresult Driver_functions::cuMemcpy2DUnaligned(CUDA_MEMCPY2D const *pCopy) const
{
    return m_cuMemcpy2DUnaligned_v2( pCopy );
}

CUresult Driver_functions::cuMemcpy3D(CUDA_MEMCPY3D const *pCopy) const
{
    return m_cuMemcpy3D_v2( pCopy );
}

CUresult Driver_functions::cuMemcpyHtoDAsync(
    CUdeviceptr dstDevice,
    void const *srcHost,
    size_t     ByteCount,
    CUstream   hStream) const
{
    return m_cuMemcpyHtoDAsync_v2(dstDevice, srcHost, ByteCount, hStream);
}

CUresult Driver_functions::cuMemcpyDtoHAsync(
    void        *dstHost,
    CUdeviceptr srcDevice,
    size_t      ByteCount,
    CUstream    hStream) const
{
    return m_cuMemcpyDtoHAsync_v2(dstHost, srcDevice, ByteCount, hStream);
}

CUresult Driver_functions::cuMemcpyDtoDAsync(
    CUdeviceptr dstDevice,
    CUdeviceptr srcDevice,
    size_t      ByteCount,
    CUstream    hStream) const
{
    return m_cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, hStream);
}

CUresult Driver_functions::cuMemcpy2DAsync(CUDA_MEMCPY2D const *pCopy, CUstream hStream) const
{
    return m_cuMemcpy2DAsync_v2(pCopy, hStream);
}

CUresult Driver_functions::cuMemcpy3DAsync(CUDA_MEMCPY3D const *pCopy, CUstream hStream) const
{
    return m_cuMemcpy3DAsync_v2( pCopy, hStream );
}

CUresult Driver_functions::cuMemcpy3DPeer(CUDA_MEMCPY3D_PEER const *pCopy) const
{
    return m_cuMemcpy3DPeer(pCopy);
}

CUresult Driver_functions::cuMemcpy3DPeerAsync(
        CUDA_MEMCPY3D_PEER const *pCopy, CUstream hStream) const
{
    return m_cuMemcpy3DPeerAsync(pCopy, hStream);
}

CUresult Driver_functions::cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) const
{
    return m_cuMemsetD8_v2( dstDevice, uc, N );
}

CUresult Driver_functions::cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) const
{
    return m_cuMemsetD16_v2(dstDevice, us, N);
}

CUresult Driver_functions::cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) const
{
    return m_cuMemsetD32_v2(dstDevice, ui, N);
}

CUresult Driver_functions::cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream stream) const
{
    return m_cuMemsetD32Async(dstDevice, ui, N, stream);
}

CUresult Driver_functions::cuMemsetD2D8(
    CUdeviceptr   dstDevice,
    size_t        dstPitch,
    unsigned char uc,
    size_t        Width,
    size_t        Height) const
{
    return m_cuMemsetD2D8_v2(dstDevice, dstPitch, uc, Width, Height);
}

CUresult Driver_functions::cuMemsetD2D16(
    CUdeviceptr    dstDevice,
    size_t         dstPitch,
    unsigned short us,
    size_t         Width,
    size_t         Height) const
{
    return m_cuMemsetD2D16_v2(dstDevice, dstPitch, us, Width, Height);
}

CUresult Driver_functions::cuMemsetD2D32(
    CUdeviceptr  dstDevice,
    size_t       dstPitch,
    unsigned int ui,
    size_t       Width,
    size_t       Height) const
{
    return m_cuMemsetD2D32_v2(dstDevice, dstPitch, ui, Width, Height);
}

CUresult Driver_functions::cuArrayCreate(
    CUarray                     *pHandle,
    CUDA_ARRAY_DESCRIPTOR const *pAllocateArray) const
{
    return m_cuArrayCreate_v2( pHandle, pAllocateArray );
}

CUresult Driver_functions::cuArrayGetDescriptor(
    CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor,
    CUarray               hArray) const
{
    return m_cuArrayGetDescriptor_v2( pArrayDescriptor, hArray );
}

CUresult Driver_functions::cuArrayDestroy(CUarray hArray) const
{
    return m_cuArrayDestroy(hArray);
}

CUresult Driver_functions::cuArray3DCreate(
    CUarray                       *pHandle,
    const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) const
{
    return m_cuArray3DCreate_v2(pHandle, pAllocateArray);
}

CUresult Driver_functions::cuArray3DGetDescriptor(
    CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor,
    CUarray                 hArray) const
{
    return m_cuArray3DGetDescriptor_v2(pArrayDescriptor, hArray);
}

CUresult Driver_functions::cuStreamCreate(CUstream *phStream, unsigned int Flags) const
{
    return m_cuStreamCreate(phStream, Flags);
}

CUresult Driver_functions::cuStreamQuery(CUstream hStream) const
{
    return m_cuStreamQuery(hStream);
}

CUresult Driver_functions::cuStreamSynchronize(CUstream hStream) const
{
    return m_cuStreamSynchronize(hStream);
}

CUresult Driver_functions::cuStreamDestroy(CUstream hStream) const
{
    return m_cuStreamDestroy(hStream);
}

CUresult Driver_functions::cuEventCreate(CUevent *phEvent, unsigned int Flags) const
{
    return m_cuEventCreate(phEvent, Flags);
}

CUresult Driver_functions::cuEventRecord(CUevent hEvent, CUstream hStream) const
{
    return m_cuEventRecord(hEvent, hStream);
}

CUresult Driver_functions::cuEventQuery(CUevent hEvent) const
{
    return m_cuEventQuery(hEvent);
}

CUresult Driver_functions::cuEventSynchronize(CUevent hEvent) const
{
    return m_cuEventSynchronize(hEvent);
}

CUresult Driver_functions::cuEventDestroy(CUevent hEvent) const
{
    return m_cuEventDestroy(hEvent);
}

CUresult Driver_functions::cuEventElapsedTime(
        float *pMilliseconds, CUevent hStart, CUevent hEnd) const
{
    return m_cuEventElapsedTime(pMilliseconds, hStart, hEnd);
}

CUresult Driver_functions::cuFuncSetBlockShape(CUfunction hfunc, int x, int y, int z) const
{
    return m_cuFuncSetBlockShape(hfunc, x, y, z);
}

CUresult Driver_functions::cuFuncSetSharedSize(CUfunction hfunc, unsigned int bytes) const
{
    return m_cuFuncSetSharedSize(hfunc, bytes);
}

CUresult Driver_functions::cuFuncGetAttribute(
    int                  *pi,
    CUfunction_attribute attrib,
    CUfunction           hfunc) const
{
    return m_cuFuncGetAttribute(pi, attrib, hfunc);
}

CUresult Driver_functions::cuParamSetSize(CUfunction hfunc, unsigned int numbytes) const
{
    return m_cuParamSetSize(hfunc, numbytes);
}

CUresult Driver_functions::cuParamSetv(
    CUfunction   hfunc,
    int          offset,
    void         *ptr,
    unsigned int numbytes) const
{
    return m_cuParamSetv(hfunc, offset, ptr, numbytes);
}

CUresult Driver_functions::cuPointerGetAttribute(void* res, CUpointer_attribute attr, CUdeviceptr ptr) const
{
    return m_cuPointerGetAttribute(res,attr,ptr);
}

CUresult Driver_functions::cuPointerGetAttributes(unsigned int count, CUpointer_attribute* attr, void** res, CUdeviceptr ptr) const
{
    return m_cuPointerGetAttributes(count,attr,res,ptr);
}

CUresult Driver_functions::cuLaunchGrid(CUfunction f, int grid_width, int grid_height) const
{
    return m_cuLaunchGrid(f, grid_width, grid_height);
}

CUresult Driver_functions::cuLaunchGridAsync(
    CUfunction f,
    int        grid_width, int grid_height, CUstream hStream) const
{
    return m_cuLaunchGridAsync(f, grid_width, grid_height, hStream);
}

CUresult Driver_functions::cuParamSetTexRef(CUfunction hfunc, int texunit, CUtexref hTexRef) const
{
    return m_cuParamSetTexRef(hfunc, texunit, hTexRef);
}

CUresult Driver_functions::cuTexRefSetArray(
        CUtexref hTexRef, CUarray hArray, unsigned int Flags) const
{
    return m_cuTexRefSetArray(hTexRef, hArray, Flags);
}

CUresult Driver_functions::cuTexRefSetAddress(
    size_t      *ByteOffset,
    CUtexref    hTexRef,
    CUdeviceptr dptr,
    size_t      bytes) const
{
    return m_cuTexRefSetAddress_v2( ByteOffset, hTexRef, dptr, bytes );
}

CUresult Driver_functions::cuTexRefSetAddress2D(
    CUtexref                    hTexRef,
    CUDA_ARRAY_DESCRIPTOR const *desc,
    CUdeviceptr                 dptr,
    size_t                      Pitch) const
{
    return m_cuTexRefSetAddress2D_v2(hTexRef, desc, dptr, Pitch);
}

CUresult Driver_functions::cuTexRefSetFormat(
    CUtexref       hTexRef,
    CUarray_format fmt,
    int            NumPackedComponents) const
{
    return m_cuTexRefSetFormat(hTexRef, fmt, NumPackedComponents);
}

CUresult Driver_functions::cuTexRefSetAddressMode(
        CUtexref hTexRef, int dim, CUaddress_mode am) const
{
    return m_cuTexRefSetAddressMode(hTexRef, dim, am);
}

CUresult Driver_functions::cuTexRefSetFilterMode(CUtexref hTexRef, CUfilter_mode fm) const
{
    return m_cuTexRefSetFilterMode(hTexRef, fm);
}

CUresult Driver_functions::cuTexRefSetFlags(CUtexref hTexRef, unsigned int Flags) const
{
    return m_cuTexRefSetFlags(hTexRef, Flags);
}

CUresult Driver_functions::cuTexRefGetAddress(CUdeviceptr *pdptr, CUtexref hTexRef) const
{
    return m_cuTexRefGetAddress_v2(pdptr, hTexRef);
}

CUresult Driver_functions::cuTexRefGetArray(CUarray *phArray, CUtexref hTexRef) const
{
    return m_cuTexRefGetArray(phArray, hTexRef);
}

CUresult Driver_functions::cuTexRefGetAddressMode(
        CUaddress_mode *pam, CUtexref hTexRef, int dim) const
{
    return m_cuTexRefGetAddressMode(pam, hTexRef, dim);
}

CUresult Driver_functions::cuTexRefGetFilterMode(CUfilter_mode *pfm, CUtexref hTexRef) const
{
    return m_cuTexRefGetFilterMode(pfm, hTexRef);
}

CUresult Driver_functions::cuTexRefGetFormat(
    CUarray_format *pFormat,
    int            *pNumChannels,
    CUtexref       hTexRef) const
{
    return m_cuTexRefGetFormat(pFormat, pNumChannels, hTexRef);
}

CUresult Driver_functions::cuTexRefGetFlags(unsigned int *pFlags, CUtexref hTexRef) const
{
    return m_cuTexRefGetFlags(pFlags, hTexRef);
}

CUresult Driver_functions::cuTexObjectCreate(
    CUtexObject                   *pTexObject,
    CUDA_RESOURCE_DESC const      *pResDesc,
    CUDA_TEXTURE_DESC const       *pTexDesc,
    CUDA_RESOURCE_VIEW_DESC const *pResViewDesc) const
{
    return m_cuTexObjectCreate(pTexObject, pResDesc, pTexDesc, pResViewDesc);
}

CUresult Driver_functions::cuTexObjectDestroy(CUtexObject texObject) const
{
    return m_cuTexObjectDestroy(texObject);
}

CUresult Driver_functions::cuFuncSetCacheConfig(CUfunction function, CUfunc_cache config) const
{
    return m_cuFuncSetCacheConfig(function, config);
}

CUresult Driver_functions::cuFuncSetSharedMemConfig(
        CUfunction function, CUsharedconfig config) const
{
    return m_cuFuncSetSharedMemConfig(function, config);
}

CUresult Driver_functions::cuLaunchKernel(
    CUfunction function,
    unsigned int gridDimX,
    unsigned int gridDimY,
    unsigned int gridDimZ,
    unsigned int blockDimX,
    unsigned int blockDimY,
    unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void **kernelParams,
    void **extra) const
{
     return m_cuLaunchKernel(
         function,
         gridDimX,
         gridDimY,
         gridDimZ,
         blockDimX,
         blockDimY,
         blockDimZ,
         sharedMemBytes,
         hStream,
         kernelParams,
         extra);
}

CUresult Driver_functions::cuGetExportTable(const void** ppExportTable,
                                            const CUuuid* pExportTableId) const
{
    return m_cuGetExportTable(ppExportTable,pExportTableId);
}

const char* Driver_functions::cuGetErrorString(const CUresult code) const
{
    const char* msg = nullptr;
    m_cuGetErrorString(code,&msg);
    return msg;
}

}  // nvcuda
