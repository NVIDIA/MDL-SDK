/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef NVCUDA_H
#define NVCUDA_H 1

// Gets rid of the #defines that redirect the calls to
// the _v2 functions, which avoids compilation problems that
// may arise from getting the entry points from the DLL manually.
#include <cuda.h>
#include <driver_types.h>
#undef cuDeviceTotalMem
#undef cuCtxCreate
#undef cuModuleGetGlobal
#undef cuMemGetInfo
#undef cuMemAlloc
#undef cuMemAllocPitch
#undef cuMemFree
#undef cuMemGetAddressRange
#undef cuMemAllocHost
#undef cuMemHostGetDevicePointer
#undef cuMemcpyHtoD
#undef cuMemcpyDtoH
#undef cuMemcpyDtoD
#undef cuMemcpyDtoA
#undef cuMemcpyAtoD
#undef cuMemcpyHtoA
#undef cuMemcpyAtoH
#undef cuMemcpyAtoA
#undef cuMemcpyHtoAAsync
#undef cuMemcpyAtoHAsync
#undef cuMemcpy2D
#undef cuMemcpy2DUnaligned
#undef cuMemcpy3D
#undef cuMemcpyHtoDAsync
#undef cuMemcpyDtoHAsync
#undef cuMemcpyDtoDAsync
#undef cuMemcpy2DAsync
#undef cuMemcpy3DAsync
#undef cuMemsetD8
#undef cuMemsetD16
#undef cuMemsetD32
#undef cuMemsetD32Async
#undef cuMemsetD2D8
#undef cuMemsetD2D16
#undef cuMemsetD2D32
#undef cuArrayCreate
#undef cuArrayGetDescriptor
#undef cuArray3DCreate
#undef cuArray3DGetDescriptor
#undef cuTexRefSetAddress
#undef cuTexRefSetAddress2D
#undef cuTexRefGetAddress
#undef cuGraphicsResourceGetMappedPointer

namespace nvcuda {

typedef CUdeviceptr  CUdeviceptr_v2;

// Device pointers with explicit bitness. Normally, a CUdeviceptr should
// do, but sometimes it's necessary to use one of these.
typedef unsigned int       CUdeviceptr32;
typedef unsigned long long CUdeviceptr64;  

  
// clarify v1 and v2 versions
typedef CUDA_MEMCPY2D      CUDA_MEMCPY2D_v2;
typedef CUDA_MEMCPY3D      CUDA_MEMCPY3D_v2;
typedef CUDA_ARRAY_DESCRIPTOR        CUDA_ARRAY_DESCRIPTOR_v2;
typedef CUDA_ARRAY3D_DESCRIPTOR      CUDA_ARRAY3D_DESCRIPTOR_v2;

/// Helper to map CUDA driver error codes to CUDA runtime error codes.
cudaError_t cudaError(CUresult res);

/// Helper to map CUDA driver error codes to readable strings.
char const *cudaErrorStr(CUresult res);

/// Helper class to load a DLL.
class Shared_library {
public:
    /// Constructor.
    explicit Shared_library();

    /// Destructor.
    ~Shared_library();

    /// Returns true if this library was correctly loaded.
    bool is_loaded() const { return m_loaded; }

    /// Lookup a symbol.
    ///
    /// \param symbol  the name of the symbol
    void *lookup_symbol(char const *symbol);

    /// Load a library.
    ///
    /// \param name  the name of the shared library
    void load(char const *name);

    /// Unload the library.
    void unload();

private:
    /// The library handle.
    void *m_library;

    /// True, if the shared library was loaded, false otherwise.
    bool m_loaded;
};

/// Helper class to access CUDA driver functions.
class Driver_functions
{
public:
    /// Constructor.
    Driver_functions();

    /// Get driver API dll name.
    const char * getDllName() const;

    /// Load the driver API.
    bool loadCuda();
    void unloadCuda();

    /// Check if the nvcuda DLL is available.
    bool isCudaAvailable() const { return m_driver_dll.is_loaded(); }

    // Driver functions.
    // accessors
    CUresult cuInit(unsigned int Flags) const;
    CUresult cuDeviceGet(CUdevice *device, int ordinal) const;
    CUresult cuDeviceGetCount(int *count) const;
    CUresult cuDeviceGetName(char *name, int len, CUdevice dev) const;
    CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice dev) const;
    CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) const;
    CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) const;
    CUresult cuDriverGetVersion(int* ver) const;
    CUresult cuCtxCreate (CUcontext *pctx, unsigned int flags, CUdevice dev) const;
    CUresult cuCtxDestroy(CUcontext ctx) const;
    CUresult cuCtxSetLimit(CUlimit limit, size_t value) const;
    CUresult cuCtxGetLimit(size_t *pvalue, CUlimit limit) const;
    CUresult cuCtxGetCurrent(CUcontext *pctx) const;
    CUresult cuCtxSetCurrent(CUcontext pctx) const;
    CUresult cuCtxGetDevice( CUdevice *pdev ) const;
    CUresult cuCtxGetFlags(unsigned int* flags) const;
    CUresult cuCtxGetApiVersion( CUcontext ctx, unsigned int *version ) const;
    CUresult cuCtxPushCurrent(CUcontext ctx ) const;
    CUresult cuCtxPopCurrent(CUcontext *pctx) const;
    CUresult cuCtxSynchronize() const;
    CUresult cuModuleLoad(CUmodule *module, const char *fname) const;
    CUresult cuModuleLoadData(
        CUmodule *module, const void *image) const;
    CUresult cuModuleLoadDataEx(
        CUmodule *module, const void *image, unsigned int numOptions,
        CUjit_option *options, void **optionValues) const;
    CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) const;
    CUresult cuModuleUnload(CUmodule hmod) const;
    CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) const;
    CUresult cuModuleGetGlobal(
            CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) const;
    CUresult cuModuleGetTexRef(CUtexref *pTexRef, CUmodule hmod, const char *name) const;
    CUresult cuLinkCreate(
        unsigned int numOptions, CUjit_option *options,
        void **optionValues, CUlinkState *stateOut) const;
    CUresult cuLinkAddData(
        CUlinkState state, CUjitInputType type, void *data, size_t size, const char *name,
        unsigned int numOptions, CUjit_option *options, void **optionValues) const;
    CUresult cuLinkAddFile(
        CUlinkState state, CUjitInputType type, const char *path, unsigned int numOptions,
        CUjit_option *options, void **optionValues) const;
    CUresult cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut) const;
    CUresult cuLinkDestroy(CUlinkState state) const;
    CUresult cuMemGetInfo(size_t *free, size_t *total) const;
    CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) const;
    CUresult cuMemAllocPitch(
        CUdeviceptr *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height,
        unsigned int ElementSizeBytes) const;
    CUresult cuMemFree (CUdeviceptr dptr) const;
    CUresult cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) const;
    CUresult cuMemAllocHost(void **pp, size_t bytesize) const;
    CUresult cuMemFreeHost(void *p) const;
    CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags) const;
    CUresult cuMemHostGetDevicePointer (CUdeviceptr *pdptr, void *p, unsigned int Flags) const;
    CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) const;
    CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) const;
    CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) const;
    CUresult cuMemcpyDtoA(
        CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) const;
    CUresult cuMemcpyAtoD(
        CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) const;
    CUresult cuMemcpyHtoA(
        CUarray dstArray, size_t dstOffset, const void *srcHost, size_t ByteCount) const;
    CUresult cuMemcpyAtoH(
            void *dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) const;
    CUresult cuMemcpyAtoA(
        CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount
        ) const;
    CUresult cuMemcpyHtoAAsync(
        CUarray dstArray, size_t dstOffset, const void *srcHost,
        size_t ByteCount, CUstream hStream) const;
    CUresult cuMemcpyAtoHAsync(
        void *dstHost, CUarray srcArray, size_t srcOffset,
        size_t ByteCount, CUstream hStream) const;
    CUresult cuMemcpyPeer(
        CUdeviceptr dstDevice, CUcontext dstContext,
        CUdeviceptr srcDevice, CUcontext srcContext, size_t bytes) const;
    CUresult cuMemcpyPeerAsync(
        CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice, CUcontext srcContext,
        size_t bytes, CUstream hstream) const;
    CUresult cuMemcpy2D(const CUDA_MEMCPY2D *pCopy) const;
    CUresult cuMemcpy2DUnaligned(const CUDA_MEMCPY2D *pCopy) const;
    CUresult cuMemcpy3D(const CUDA_MEMCPY3D *pCopy) const;
    CUresult cuMemcpyHtoDAsync(
        CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) const;
    CUresult cuMemcpyDtoHAsync(
        void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) const;
    CUresult cuMemcpyDtoDAsync(
        CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) const;
    CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D *pCopy, CUstream hStream) const;
    CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D *pCopy, CUstream hStream) const;
    CUresult cuMemcpy3DPeer( const CUDA_MEMCPY3D_PEER *pCopy ) const;
    CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy,  CUstream hStream) const;
    CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) const;
    CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) const;
    CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) const;
    CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream=nullptr) const;
    CUresult cuMemsetD2D8(
        CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height
        ) const;
    CUresult cuMemsetD2D16(
        CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height
        ) const;
    CUresult cuMemsetD2D32(
        CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height
        ) const;
    CUresult cuArrayCreate(
        CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) const;
    CUresult cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor, CUarray hArray) const;
    CUresult cuArrayDestroy(CUarray hArray) const;
    CUresult cuArray3DCreate(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) const;
    CUresult cuArray3DGetDescriptor(
            CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray) const;
    CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags) const;
    CUresult cuStreamQuery(CUstream hStream) const;
    CUresult cuStreamSynchronize(CUstream hStream) const;
    CUresult cuStreamDestroy(CUstream hStream) const;
    CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags) const;
    CUresult cuEventRecord(CUevent hEvent, CUstream hStream) const;
    CUresult cuEventQuery(CUevent hEvent) const;
    CUresult cuEventSynchronize(CUevent hEvent) const;
    CUresult cuEventDestroy(CUevent hEvent) const;
    CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) const;
    CUresult cuFuncSetBlockShape(CUfunction hfunc, int x, int y, int z) const;
    CUresult cuFuncSetSharedSize(CUfunction hfunc, unsigned int bytes) const;
    CUresult cuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc) const;
    CUresult cuParamSetSize(CUfunction hfunc, unsigned int numbytes) const;
    CUresult cuParamSetv(CUfunction hfunc, int offset, void *ptr, unsigned int numbytes) const;
    CUresult cuPointerGetAttribute(void*, CUpointer_attribute , CUdeviceptr) const;
    CUresult cuPointerGetAttributes(unsigned int count, CUpointer_attribute* attributes, void** result, CUdeviceptr ptr) const;
    CUresult cuLaunchGrid(CUfunction f, int grid_width, int grid_height) const;
    CUresult cuLaunchGridAsync(
            CUfunction f, int grid_width, int grid_height, CUstream hStream) const;
    CUresult cuParamSetTexRef(CUfunction hfunc, int texunit, CUtexref hTexRef) const;
    CUresult cuTexRefSetArray(CUtexref hTexRef, CUarray hArray, unsigned int Flags) const;
    CUresult cuTexRefSetAddress(
        size_t *ByteOffset, CUtexref hTexRef, CUdeviceptr dptr, size_t bytes) const;
    CUresult cuTexRefSetAddress2D(
        CUtexref hTexRef, const CUDA_ARRAY_DESCRIPTOR *desc, CUdeviceptr dptr, size_t Pitch) const;
    CUresult cuTexRefSetFormat(CUtexref hTexRef, CUarray_format fmt, int NumPackedComponents) const;
    CUresult cuTexRefSetAddressMode(CUtexref hTexRef, int dim, CUaddress_mode am) const;
    CUresult cuTexRefSetFilterMode(CUtexref hTexRef, CUfilter_mode fm) const;
    CUresult cuTexRefSetFlags(CUtexref hTexRef, unsigned int Flags) const;
    CUresult cuTexRefGetAddress (CUdeviceptr *pdptr, CUtexref hTexRef) const;
    CUresult cuTexRefGetArray(CUarray *phArray, CUtexref hTexRef) const;
    CUresult cuTexRefGetAddressMode(CUaddress_mode *pam, CUtexref hTexRef, int dim) const;
    CUresult cuTexRefGetFilterMode(CUfilter_mode *pfm, CUtexref hTexRef) const;
    CUresult cuTexRefGetFormat(CUarray_format *pFormat, int *pNumChannels, CUtexref hTexRef) const;
    CUresult cuTexRefGetFlags(unsigned int *pFlags, CUtexref hTexRef) const;
    CUresult cuTexObjectCreate(
        CUtexObject *pTexObject, const CUDA_RESOURCE_DESC *pResDesc,
        const CUDA_TEXTURE_DESC *pTexDesc, const CUDA_RESOURCE_VIEW_DESC *pResViewDesc) const;
    CUresult cuTexObjectDestroy(CUtexObject texObject) const;
    CUresult cuFuncSetCacheConfig (CUfunction function, CUfunc_cache config) const;
    CUresult cuFuncSetSharedMemConfig (CUfunction function, CUsharedconfig config) const;
    CUresult cuLaunchKernel(CUfunction function,
        unsigned int gridDimX,
        unsigned int gridDimY,
        unsigned int gridDimZ,
        unsigned int blockDimX,
        unsigned int blockDimY,
        unsigned int blockDimZ,
        unsigned int sharedMemBytes,
        CUstream hStream,
        void **kernelParams,
        void **extra) const;
    const char* cuGetErrorString(CUresult) const;
    CUresult cuGetExportTable(const void **ppExportTable, const CUuuid *pExportTableId) const;
private:
    /// Get a function from the nvcuda DLL.
    ///
    /// This function returns \c 0 in case of failure.
    ///
    /// \param name  the name of the function to retrieve.
    void *getFunc(char const *name);

private:
    /// The driver DLL.
    Shared_library m_driver_dll;

    // Capabilities.
    bool m_cacheConfigAvailable;
    bool m_sharedConfigAvailable;
    bool m_profilerAvailable;

private:
    // functions that have both a v1 and v2 version (introduced in CUDA 3.2)
    // from cuda.h
    typedef CUresult (CUDAAPI *cuInit_t)(unsigned int Flags);
    typedef CUresult (CUDAAPI *cuDeviceGet_t)(CUdevice *device, int ordinal);
    typedef CUresult (CUDAAPI *cuDeviceGetCount_t)(int *count);
    typedef CUresult (CUDAAPI *cuDeviceGetName_t)(char *name, int len, CUdevice dev);
    typedef CUresult (CUDAAPI *cuDeviceComputeCapability_t)(int *major, int *minor, CUdevice dev);
    typedef CUresult (CUDAAPI *cuDeviceTotalMem_v2_t)(size_t *bytes, CUdevice dev);
    typedef CUresult (CUDAAPI *cuDeviceGetAttribute_t)(
        int *pi, CUdevice_attribute attrib, CUdevice dev);
    typedef CUresult (CUDAAPI *cuDriverGetVersion_t)(int *ver);
    typedef CUresult (CUDAAPI *cuCtxCreate_v2_t)(
        CUcontext *pctx, unsigned int flags, CUdevice dev);
    typedef CUresult (CUDAAPI *cuCtxDestroy_t)(CUcontext ctx);
    typedef CUresult (CUDAAPI *cuCtxGetCurrent_t)(CUcontext *pctx);
    typedef CUresult (CUDAAPI *cuCtxSetLimit_t)(CUlimit limit, size_t value);
    typedef CUresult (CUDAAPI *cuCtxGetLimit_t)(size_t *pvalue, CUlimit limit);
    typedef CUresult (CUDAAPI *cuCtxSetCurrent_t)(CUcontext pctx);
    typedef CUresult (CUDAAPI *cuCtxGetDevice_t)(CUdevice *pdev);
    typedef CUresult (CUDAAPI *cuCtxGetFlags_t)(unsigned int* flags);
    typedef CUresult (CUDAAPI *cuCtxGetApiVersion_t)(CUcontext pctx, unsigned int *version);
    typedef CUresult (CUDAAPI *cuCtxPushCurrent_t)(CUcontext ctx );
    typedef CUresult (CUDAAPI *cuCtxPopCurrent_t)(CUcontext *pctx);
    typedef CUresult (CUDAAPI *cuCtxSynchronize_t)(void);
    typedef CUresult (CUDAAPI *cuModuleLoad_t)(CUmodule *module, const char *fname);
    typedef CUresult (CUDAAPI *cuModuleLoadData_t)(CUmodule *module, const void *image);
    typedef CUresult (CUDAAPI *cuModuleLoadDataEx_t)(
        CUmodule *module, const void *image, unsigned int numOptions,
        CUjit_option *options, void **optionValues);
    typedef CUresult (CUDAAPI *cuModuleLoadFatBinary_t)(CUmodule *module, const void *fatCubin);
    typedef CUresult (CUDAAPI *cuModuleUnload_t)(CUmodule hmod);
    typedef CUresult (CUDAAPI *cuModuleGetFunction_t)(
        CUfunction *hfunc, CUmodule hmod, const char *name);
    typedef CUresult (CUDAAPI *cuModuleGetGlobal_v2_t)(
        CUdeviceptr_v2 *dptr, size_t *bytes, CUmodule hmod, const char *name);
    typedef CUresult (CUDAAPI *cuModuleGetTexRef_t)(
        CUtexref *pTexRef, CUmodule hmod, const char *name);
    typedef CUresult (CUDAAPI *cuLinkCreate_t)(
        unsigned int numOptions, CUjit_option *options,
        void **optionValues, CUlinkState *stateOut);
    typedef CUresult (CUDAAPI *cuLinkAddData_t)(
        CUlinkState state, CUjitInputType type, void *data, size_t size, const char *name,
        unsigned int numOptions, CUjit_option *options, void **optionValues);
    typedef CUresult (CUDAAPI *cuLinkAddFile_t)(
        CUlinkState state, CUjitInputType type, const char *path, unsigned int numOptions,
        CUjit_option *options, void **optionValues);
    typedef CUresult (CUDAAPI *cuLinkComplete_t)(
        CUlinkState state, void **cubinOut, size_t *sizeOut);
    typedef CUresult (CUDAAPI *cuLinkDestroy_t)(
        CUlinkState state);
    typedef CUresult (CUDAAPI *cuMemGetInfo_v2_t)(size_t *free, size_t *total);
    typedef CUresult (CUDAAPI *cuMemAlloc_v2_t)(CUdeviceptr_v2 *dptr, size_t bytesize);
    typedef CUresult (CUDAAPI *cuMemAllocPitch_v2_t)(
        CUdeviceptr_v2 *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height,
        unsigned int ElementSizeBytes);
    typedef CUresult (CUDAAPI *cuMemFree_v2_t)(CUdeviceptr_v2 dptr);
    typedef CUresult (CUDAAPI *cuMemGetAddressRange_v2_t)(
        CUdeviceptr_v2 *pbase, size_t *psize, CUdeviceptr_v2 dptr);
    typedef CUresult (CUDAAPI *cuMemAllocHost_v2_t)(void **pp, size_t bytesize);
    typedef CUresult (CUDAAPI *cuMemFreeHost_t)(void *p);
    typedef CUresult (CUDAAPI *cuMemHostAlloc_t)(void **pp, size_t bytesize, unsigned int Flags);
    typedef CUresult (CUDAAPI *cuMemHostGetDevicePointer_v2_t)(
        CUdeviceptr_v2 *pdptr, void *p, unsigned int Flags);
    typedef CUresult (CUDAAPI *cuMemcpyHtoD_v2_t)(
        CUdeviceptr_v2 dstDevice, const void *srcHost, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyDtoH_v2_t)(
        void *dstHost, CUdeviceptr_v2 srcDevice, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyDtoD_v2_t)(
        CUdeviceptr_v2 dstDevice, CUdeviceptr_v2 srcDevice, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyDtoA_v2_t)(
        CUarray dstArray, size_t dstOffset, CUdeviceptr_v2 srcDevice, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyAtoD_v2_t)(
        CUdeviceptr_v2 dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyHtoA_v2_t)(
        CUarray dstArray, size_t dstOffset, const void *srcHost, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyAtoH_v2_t)(
        void *dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyAtoA_v2_t)(
        CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount);
    typedef CUresult (CUDAAPI *cuMemcpyHtoAAsync_v2_t)(
        CUarray dstArray, size_t dstOffset, const void *srcHost,
        size_t ByteCount, CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemcpyAtoHAsync_v2_t)(
        void *dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemcpyPeer_t)(
        CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice,
        CUcontext srcContext, size_t bytes);
    typedef CUresult (CUDAAPI *cuMemcpyPeerAsync_t)(
        CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice,
        CUcontext srcContext, size_t bytes, CUstream hstream);
    typedef CUresult (CUDAAPI *cuMemcpy2D_v2_t)(const CUDA_MEMCPY2D_v2 *pCopy);
    typedef CUresult (CUDAAPI *cuMemcpy2DUnaligned_v2_t)(const CUDA_MEMCPY2D_v2 *pCopy);
    typedef CUresult (CUDAAPI *cuMemcpy3D_v2_t)(const CUDA_MEMCPY3D_v2 *pCopy);
    typedef CUresult (CUDAAPI *cuMemcpyHtoDAsync_v2_t)(
        CUdeviceptr_v2 dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemcpyDtoHAsync_v2_t)(
        void *dstHost, CUdeviceptr_v2 srcDevice, size_t ByteCount, CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemcpyDtoDAsync_v2_t)(
        CUdeviceptr_v2 dstDevice, CUdeviceptr_v2 srcDevice, size_t ByteCount, CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemcpy2DAsync_v2_t)(
        const CUDA_MEMCPY2D_v2 *pCopy, CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemcpy3DAsync_v2_t)(
        const CUDA_MEMCPY3D_v2 *pCopy, CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemcpy3DPeer_t)(const CUDA_MEMCPY3D_PEER *pCopy);
    typedef CUresult (CUDAAPI *cuMemcpy3DPeerAsync_t)(
        const CUDA_MEMCPY3D_PEER *pCopy,  CUstream hStream);
    typedef CUresult (CUDAAPI *cuMemsetD8_v2_t)(
        CUdeviceptr_v2 dstDevice, unsigned char uc, size_t N);
    typedef CUresult (CUDAAPI *cuMemsetD16_v2_t)(
        CUdeviceptr_v2 dstDevice, unsigned short us, size_t N);
    typedef CUresult (CUDAAPI *cuMemsetD32_v2_t)(
        CUdeviceptr_v2 dstDevice, unsigned int ui, size_t N);
    typedef CUresult(CUDAAPI *cuMemsetD32Async_t)(
        CUdeviceptr_v2 dstDevice, unsigned int ui, size_t N, CUstream);
    typedef CUresult (CUDAAPI *cuMemsetD2D8_v2_t)(
        CUdeviceptr_v2 dstDevice, size_t dstPitch, unsigned char uc,
        size_t Width, size_t Height);
    typedef CUresult (CUDAAPI *cuMemsetD2D16_v2_t)(
        CUdeviceptr_v2 dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height);
    typedef CUresult (CUDAAPI *cuMemsetD2D32_v2_t)(
        CUdeviceptr_v2 dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height);
    typedef CUresult (CUDAAPI *cuArrayCreate_v2_t)(
        CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR_v2 *pAllocateArray);
    typedef CUresult (CUDAAPI *cuArrayGetDescriptor_v2_t)(
        CUDA_ARRAY_DESCRIPTOR_v2 *pArrayDescriptor, CUarray hArray);
    typedef CUresult (CUDAAPI *cuArrayDestroy_t)(CUarray hArray);
    typedef CUresult (CUDAAPI *cuArray3DCreate_v2_t)(
        CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR_v2 *pAllocateArray);
    typedef CUresult (CUDAAPI *cuArray3DGetDescriptor_v2_t)(
        CUDA_ARRAY3D_DESCRIPTOR_v2 *pArrayDescriptor, CUarray hArray);
    typedef CUresult (CUDAAPI *cuStreamCreate_t)(CUstream *phStream, unsigned int Flags);
    typedef CUresult (CUDAAPI *cuStreamQuery_t)(CUstream hStream);
    typedef CUresult (CUDAAPI *cuStreamSynchronize_t)(CUstream hStream);
    typedef CUresult (CUDAAPI *cuStreamDestroy_t)(CUstream hStream);
    typedef CUresult (CUDAAPI *cuEventCreate_t)(CUevent *phEvent, unsigned int Flags);
    typedef CUresult (CUDAAPI *cuEventRecord_t)(CUevent hEvent, CUstream hStream);
    typedef CUresult (CUDAAPI *cuEventQuery_t)(CUevent hEvent);
    typedef CUresult (CUDAAPI *cuEventSynchronize_t)(CUevent hEvent);
    typedef CUresult (CUDAAPI *cuEventDestroy_t)(CUevent hEvent);
    typedef CUresult (CUDAAPI *cuEventElapsedTime_t)(
        float *pMilliseconds, CUevent hStart, CUevent hEnd);
    typedef CUresult (CUDAAPI *cuFuncSetBlockShape_t)(CUfunction hfunc, int x, int y, int z);
    typedef CUresult (CUDAAPI *cuFuncSetSharedSize_t)(CUfunction hfunc, unsigned int bytes);
    typedef CUresult (CUDAAPI *cuFuncGetAttribute_t)(
        int *pi, CUfunction_attribute attrib, CUfunction hfunc);
    typedef CUresult (CUDAAPI *cuParamSetSize_t)(CUfunction hfunc, unsigned int numbytes);
    typedef CUresult (CUDAAPI *cuParamSetv_t)(
        CUfunction hfunc, int offset, void *ptr, unsigned int numbytes);
    typedef CUresult (CUDAAPI *cuPointerGetAttribute_t)(void*, CUpointer_attribute, CUdeviceptr);
    typedef CUresult (CUDAAPI *cuPointerGetAttributes_t)(unsigned int, CUpointer_attribute*, void**, CUdeviceptr);
    typedef CUresult (CUDAAPI *cuLaunchGrid_t)(CUfunction f, int grid_width, int grid_height);
    typedef CUresult (CUDAAPI *cuLaunchGridAsync_t)(
        CUfunction f, int grid_width, int grid_height, CUstream hStream);
    typedef CUresult (CUDAAPI *cuParamSetTexRef_t)(
        CUfunction hfunc, int texunit, CUtexref hTexRef);
    typedef CUresult (CUDAAPI *cuTexRefSetArray_t)(
        CUtexref hTexRef, CUarray hArray, unsigned int Flags);
    typedef CUresult (CUDAAPI *cuTexRefSetAddress_v2_t)(
        size_t *ByteOffset, CUtexref hTexRef, CUdeviceptr_v2 dptr, size_t bytes);
    typedef CUresult (CUDAAPI *cuTexRefSetAddress2D_v2_t)(
        CUtexref hTexRef, const CUDA_ARRAY_DESCRIPTOR_v2 *desc,
        CUdeviceptr_v2 dptr, size_t Pitch);
    typedef CUresult (CUDAAPI *cuTexRefSetFormat_t)(
        CUtexref hTexRef, CUarray_format fmt, int NumPackedComponents);
    typedef CUresult (CUDAAPI *cuTexRefSetAddressMode_t)(
        CUtexref hTexRef, int dim, CUaddress_mode am);
    typedef CUresult (CUDAAPI *cuTexRefSetFilterMode_t)(CUtexref hTexRef, CUfilter_mode fm);
    typedef CUresult (CUDAAPI *cuTexRefSetFlags_t)(CUtexref hTexRef, unsigned int Flags);
    typedef CUresult (CUDAAPI *cuTexRefGetAddress_v2_t)(CUdeviceptr_v2 *pdptr, CUtexref hTexRef);
    typedef CUresult (CUDAAPI *cuTexRefGetArray_t)(CUarray *phArray, CUtexref hTexRef);
    typedef CUresult (CUDAAPI *cuTexRefGetAddressMode_t)(
        CUaddress_mode *pam, CUtexref hTexRef, int dim);
    typedef CUresult (CUDAAPI *cuTexRefGetFilterMode_t)(CUfilter_mode *pfm, CUtexref hTexRef);
    typedef CUresult (CUDAAPI *cuTexRefGetFormat_t)(
        CUarray_format *pFormat, int *pNumChannels, CUtexref hTexRef);
    typedef CUresult (CUDAAPI *cuTexRefGetFlags_t)(unsigned int *pFlags, CUtexref hTexRef);
    typedef CUresult (CUDAAPI *cuTexObjectCreate_t)(
        CUtexObject *pTexObject, const CUDA_RESOURCE_DESC *pResDesc,
        const CUDA_TEXTURE_DESC *pTexDesc, const CUDA_RESOURCE_VIEW_DESC *pResViewDesc);
    typedef CUresult (CUDAAPI *cuTexObjectDestroy_t)(CUtexObject texObject);
    typedef CUresult (CUDAAPI *cuGraphicsResourceGetMappedPointer_v2_t)(
        CUdeviceptr_v2 *pDevPtr, size_t *pSize, CUgraphicsResource resource);
    typedef CUresult (CUDAAPI *cuGetErrorString_t)(CUresult, const char**);
    typedef CUresult (CUDAAPI *cuGetExportTable_t)(const void **ppExportTable, const CUuuid *pExportTableId);

    // other functions that don't distinguish v1 vs. v2, but aren't available in
    // every driver we support
    typedef CUresult (CUDAAPI *cuFuncSetCacheConfig_t)(
        CUfunction function, CUfunc_cache config);
    typedef CUresult (CUDAAPI *cuFuncSetSharedMemConfig_t)(
        CUfunction function, CUsharedconfig config);
    typedef CUresult (CUDAAPI *cuLaunchKernel_t)(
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
        void **extra);

    // pointers
    cuInit_t                                      m_cuInit;
    cuDeviceGet_t                                 m_cuDeviceGet;
    cuDeviceGetCount_t                            m_cuDeviceGetCount;
    cuDeviceGetName_t                             m_cuDeviceGetName;
    cuDeviceComputeCapability_t                   m_cuDeviceComputeCapability;
    cuDeviceTotalMem_v2_t                         m_cuDeviceTotalMem_v2;
    cuDeviceGetAttribute_t                        m_cuDeviceGetAttribute;
    cuDriverGetVersion_t                          m_cuDriverGetVersion;
    cuCtxCreate_v2_t                              m_cuCtxCreate_v2;
    cuCtxDestroy_t                                m_cuCtxDestroy;
    cuCtxSetLimit_t                               m_cuCtxSetLimit;
    cuCtxGetLimit_t                               m_cuCtxGetLimit;
    cuCtxSetCurrent_t                             m_cuCtxSetCurrent;
    cuCtxGetCurrent_t                             m_cuCtxGetCurrent;
    cuCtxGetDevice_t                              m_cuCtxGetDevice;
    cuCtxGetFlags_t                               m_cuCtxGetFlags;
    cuCtxGetApiVersion_t                          m_cuCtxGetApiVersion;
    cuCtxPushCurrent_t                            m_cuCtxPushCurrent;
    cuCtxPopCurrent_t                             m_cuCtxPopCurrent;
    cuCtxSynchronize_t                            m_cuCtxSynchronize;
    cuModuleLoad_t                                m_cuModuleLoad;
    cuModuleLoadData_t                            m_cuModuleLoadData;
    cuModuleLoadDataEx_t                          m_cuModuleLoadDataEx;
    cuModuleLoadFatBinary_t                       m_cuModuleLoadFatBinary;
    cuModuleUnload_t                              m_cuModuleUnload;
    cuModuleGetFunction_t                         m_cuModuleGetFunction;
    cuModuleGetGlobal_v2_t                        m_cuModuleGetGlobal_v2;
    cuModuleGetTexRef_t                           m_cuModuleGetTexRef;
    cuLinkCreate_t                                m_cuLinkCreate;
    cuLinkAddData_t                               m_cuLinkAddData;
    cuLinkAddFile_t                               m_cuLinkAddFile;
    cuLinkComplete_t                              m_cuLinkComplete;
    cuLinkDestroy_t                               m_cuLinkDestroy;
    cuMemGetInfo_v2_t                             m_cuMemGetInfo_v2;
    cuMemAlloc_v2_t                               m_cuMemAlloc_v2;
    cuMemAllocPitch_v2_t                          m_cuMemAllocPitch_v2;
    cuMemFree_v2_t                                m_cuMemFree_v2;
    cuMemGetAddressRange_v2_t                     m_cuMemGetAddressRange_v2;
    cuMemAllocHost_v2_t                           m_cuMemAllocHost_v2;
    cuMemFreeHost_t                               m_cuMemFreeHost;
    cuMemHostAlloc_t                              m_cuMemHostAlloc;
    cuMemHostGetDevicePointer_v2_t                m_cuMemHostGetDevicePointer_v2;
    cuMemcpyHtoD_v2_t                             m_cuMemcpyHtoD_v2;
    cuMemcpyDtoH_v2_t                             m_cuMemcpyDtoH_v2;
    cuMemcpyDtoD_v2_t                             m_cuMemcpyDtoD_v2;
    cuMemcpyDtoA_v2_t                             m_cuMemcpyDtoA_v2;
    cuMemcpyAtoD_v2_t                             m_cuMemcpyAtoD_v2;
    cuMemcpyHtoA_v2_t                             m_cuMemcpyHtoA_v2;
    cuMemcpyAtoH_v2_t                             m_cuMemcpyAtoH_v2;
    cuMemcpyAtoA_v2_t                             m_cuMemcpyAtoA_v2;
    cuMemcpyHtoAAsync_v2_t                        m_cuMemcpyHtoAAsync_v2;
    cuMemcpyAtoHAsync_v2_t                        m_cuMemcpyAtoHAsync_v2;
    cuMemcpyPeer_t                                m_cuMemcpyPeer;
    cuMemcpyPeerAsync_t                           m_cuMemcpyPeerAsync;
    cuMemcpy2D_v2_t                               m_cuMemcpy2D_v2;
    cuMemcpy2DUnaligned_v2_t                      m_cuMemcpy2DUnaligned_v2;
    cuMemcpy3D_v2_t                               m_cuMemcpy3D_v2;
    cuMemcpyHtoDAsync_v2_t                        m_cuMemcpyHtoDAsync_v2;
    cuMemcpyDtoHAsync_v2_t                        m_cuMemcpyDtoHAsync_v2;
    cuMemcpyDtoDAsync_v2_t                        m_cuMemcpyDtoDAsync_v2;
    cuMemcpy2DAsync_v2_t                          m_cuMemcpy2DAsync_v2;
    cuMemcpy3DAsync_v2_t                          m_cuMemcpy3DAsync_v2;
    cuMemcpy3DPeer_t                              m_cuMemcpy3DPeer;
    cuMemcpy3DPeerAsync_t                         m_cuMemcpy3DPeerAsync;
    cuMemsetD8_v2_t                               m_cuMemsetD8_v2;
    cuMemsetD16_v2_t                              m_cuMemsetD16_v2;
    cuMemsetD32_v2_t                              m_cuMemsetD32_v2;
    cuMemsetD32Async_t                            m_cuMemsetD32Async;
    cuMemsetD2D8_v2_t                             m_cuMemsetD2D8_v2;
    cuMemsetD2D16_v2_t                            m_cuMemsetD2D16_v2;
    cuMemsetD2D32_v2_t                            m_cuMemsetD2D32_v2;
    cuArrayCreate_v2_t                            m_cuArrayCreate_v2;
    cuArrayGetDescriptor_v2_t                     m_cuArrayGetDescriptor_v2;
    cuArrayDestroy_t                              m_cuArrayDestroy;
    cuArray3DCreate_v2_t                          m_cuArray3DCreate_v2;
    cuArray3DGetDescriptor_v2_t                   m_cuArray3DGetDescriptor_v2;
    cuStreamCreate_t                              m_cuStreamCreate;
    cuStreamQuery_t                               m_cuStreamQuery;
    cuStreamSynchronize_t                         m_cuStreamSynchronize;
    cuStreamDestroy_t                             m_cuStreamDestroy;
    cuEventCreate_t                               m_cuEventCreate;
    cuEventRecord_t                               m_cuEventRecord;
    cuEventQuery_t                                m_cuEventQuery;
    cuEventSynchronize_t                          m_cuEventSynchronize;
    cuEventDestroy_t                              m_cuEventDestroy;
    cuEventElapsedTime_t                          m_cuEventElapsedTime;
    cuFuncSetBlockShape_t                         m_cuFuncSetBlockShape;
    cuFuncSetSharedSize_t                         m_cuFuncSetSharedSize;
    cuFuncGetAttribute_t                          m_cuFuncGetAttribute;
    cuParamSetSize_t                              m_cuParamSetSize;
    cuParamSetv_t                                 m_cuParamSetv;
    cuPointerGetAttribute_t                       m_cuPointerGetAttribute;
    cuPointerGetAttributes_t                      m_cuPointerGetAttributes;
    cuLaunchGrid_t                                m_cuLaunchGrid;
    cuLaunchGridAsync_t                           m_cuLaunchGridAsync;
    cuParamSetTexRef_t                            m_cuParamSetTexRef;
    cuTexRefSetArray_t                            m_cuTexRefSetArray;
    cuTexRefSetAddress_v2_t                       m_cuTexRefSetAddress_v2;
    cuTexRefSetAddress2D_v2_t                     m_cuTexRefSetAddress2D_v2;
    cuTexRefSetFormat_t                           m_cuTexRefSetFormat;
    cuTexRefSetAddressMode_t                      m_cuTexRefSetAddressMode;
    cuTexRefSetFilterMode_t                       m_cuTexRefSetFilterMode;
    cuTexRefSetFlags_t                            m_cuTexRefSetFlags;
    cuTexRefGetAddress_v2_t                       m_cuTexRefGetAddress_v2;
    cuTexRefGetArray_t                            m_cuTexRefGetArray;
    cuTexRefGetAddressMode_t                      m_cuTexRefGetAddressMode;
    cuTexRefGetFilterMode_t                       m_cuTexRefGetFilterMode;
    cuTexRefGetFormat_t                           m_cuTexRefGetFormat;
    cuTexRefGetFlags_t                            m_cuTexRefGetFlags;
    cuTexObjectCreate_t                           m_cuTexObjectCreate;
    cuTexObjectDestroy_t                          m_cuTexObjectDestroy;
    cuGraphicsResourceGetMappedPointer_v2_t       m_cuGraphicsResourceGetMappedPointer_v2;
    cuFuncSetCacheConfig_t                        m_cuFuncSetCacheConfig;
    cuFuncSetSharedMemConfig_t                    m_cuFuncSetSharedMemConfig;
    cuLaunchKernel_t                              m_cuLaunchKernel;
    cuGetErrorString_t                            m_cuGetErrorString;
    cuGetExportTable_t                            m_cuGetExportTable;
};

}  // nvcuda

#undef NO_ERROR

#endif // NVCUDA_H
