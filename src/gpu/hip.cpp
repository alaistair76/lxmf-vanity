#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using i32 = int;
using u32 = unsigned int;
using i64 = long long;
using u64 = unsigned long long;
#define BATCH 64
#define FN __device__ __forceinline__
#define TABLE __device__ __constant__
#define GLOBAL
#define LOCAL_U32_PTR u32*
#define LOCAL_I64_PTR i64*
#define HIT_COUNTER u32
#define ATOMIC_INC(p) atomicAdd((p), 1u)
#define rotr(x,n) __funnelshift_r((x),(x),(n))
#define bswap(x) __builtin_bswap32(x)
#include "common.h"

__global__ void init_walk(i32* state, const u32* keys, u32 threads) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < threads) init_thread(t, state, keys);
}
__global__ void walk(i32* state, u64* ns, u32 threads, u32 iters,
    const u32* ed, u32 nh0, u32 nh1, u32 nh2, const u32* want, const u32* mask,
    u32* count, u64* hits, u32 max_hits, u32* dump, u32 dump_threads, const u32* q) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < threads) walk_thread(t, state, ns, iters, ed, nh0, nh1, nh2,
        want, mask, count, hits, max_hits, dump, dump_threads, q);
}

struct HipState {
    u32 threads;
    i32* state;
    u64* ns;
    char name[256];
};
static thread_local char error_text[512];
static bool check(hipError_t code) {
    if (code == hipSuccess) return true;
    std::snprintf(error_text, sizeof(error_text), "%s", hipGetErrorString(code));
    return false;
}
#define CHECK(x) if (!check(x)) return -1
extern "C" const char* lxmf_hip_error() { return error_text; }
extern "C" HipState* lxmf_hip_open() {
    int count = 0;
    if (!check(hipGetDeviceCount(&count))) return nullptr;
    if (!count) { std::strcpy(error_text, "no HIP device found"); return nullptr; }
    hipDeviceProp_t prop;
    if (!check(hipGetDeviceProperties(&prop, 0))) return nullptr;
    auto* h = new HipState{};
    h->threads = prop.multiProcessorCount * 1024;
    std::snprintf(h->name, sizeof(h->name), "%s (HIP, %d compute units)", prop.name, prop.multiProcessorCount);
    if (!check(hipMalloc(&h->state, size_t(h->threads) * 40 * sizeof(i32))) ||
        !check(hipMalloc(&h->ns, size_t(h->threads) * sizeof(u64))) ||
        !check(hipMemset(h->ns, 0, size_t(h->threads) * sizeof(u64)))) {
        if (h->state) hipFree(h->state);
        if (h->ns) hipFree(h->ns);
        delete h; return nullptr;
    }
    return h;
}
extern "C" void lxmf_hip_close(HipState* h) {
    if (!h) return;
    hipFree(h->state); hipFree(h->ns); delete h;
}
extern "C" u32 lxmf_hip_threads(HipState* h) { return h->threads; }
extern "C" const char* lxmf_hip_name(HipState* h) { return h->name; }
extern "C" int lxmf_hip_init(HipState* h, const u32* keys) {
    u32* d = nullptr;
    CHECK(hipMalloc(&d, size_t(h->threads) * 16 * sizeof(u32)));
    auto result = hipMemcpy(d, keys, size_t(h->threads) * 16 * sizeof(u32), hipMemcpyHostToDevice);
    if (result == hipSuccess) {
        hipLaunchKernelGGL(init_walk, dim3((h->threads + 127) / 128), dim3(128), 0, 0, h->state, d, h->threads);
        result = hipGetLastError();
        if (result == hipSuccess) result = hipDeviceSynchronize();
    }
    hipFree(d);
    return check(result) ? 0 : -1;
}
extern "C" int lxmf_hip_launch(HipState* h, u32 iters, const u32* ed,
    const u32* nh, const u32* want, const u32* mask, const u32* q,
    u32 max_hits, u32 dump_threads, u32* count, u64* hits, u32* dump) {
    u32 *de=nullptr, *dw=nullptr, *dm=nullptr, *dq=nullptr, *dc=nullptr, *dd=nullptr;
    u64* dh=nullptr;
    hipError_t result = hipSuccess;
#define ALLOC_COPY(dst,src,n) do { result=hipMalloc(&(dst),sizeof(u32)*(n)); if(result!=hipSuccess) goto done; result=hipMemcpy(dst,src,sizeof(u32)*(n),hipMemcpyHostToDevice); if(result!=hipSuccess) goto done; } while(0)
    ALLOC_COPY(de,ed,8); ALLOC_COPY(dw,want,4); ALLOC_COPY(dm,mask,4); ALLOC_COPY(dq,q,8);
    result=hipMalloc(&dc,sizeof(u32)); if(result!=hipSuccess) goto done;
    result=hipMalloc(&dh,sizeof(u64)*max_hits*2); if(result!=hipSuccess) goto done;
    result=hipMalloc(&dd,sizeof(u32)*size_t(dump_threads ? dump_threads : 1)*BATCH*8); if(result!=hipSuccess) goto done;
    result=hipMemset(dc,0,sizeof(u32)); if(result!=hipSuccess) goto done;
    hipLaunchKernelGGL(walk,dim3((h->threads+127)/128),dim3(128),0,0,
        h->state,h->ns,h->threads,iters,de,nh[0],nh[1],nh[2],dw,dm,dc,dh,max_hits,dd,dump_threads,dq);
    result=hipGetLastError(); if(result!=hipSuccess) goto done;
    result=hipDeviceSynchronize(); if(result!=hipSuccess) goto done;
    result=hipMemcpy(count,dc,sizeof(u32),hipMemcpyDeviceToHost); if(result!=hipSuccess) goto done;
    result=hipMemcpy(hits,dh,sizeof(u64)*size_t((*count < max_hits ? *count : max_hits))*2,hipMemcpyDeviceToHost); if(result!=hipSuccess) goto done;
    if(dump_threads) result=hipMemcpy(dump,dd,sizeof(u32)*size_t(dump_threads)*BATCH*8,hipMemcpyDeviceToHost);
done:
    if(de)hipFree(de); if(dw)hipFree(dw); if(dm)hipFree(dm); if(dq)hipFree(dq);
    if(dc)hipFree(dc); if(dh)hipFree(dh); if(dd)hipFree(dd);
    return check(result) ? 0 : -1;
}
