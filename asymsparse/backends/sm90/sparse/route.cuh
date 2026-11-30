#pragma once
#include <cuda_runtime.h>
// Producer-only barrier 7 does not alias FlashInfer reserved barriers 0..6.
// Exactly 128 producer threads participate; consumer WGs continue computing.
__device__ __forceinline__ void route_sync() { asm volatile("bar.sync 7, 128;" ::: "memory"); }
#ifndef DECODE_WORDS
#define DECODE_WORDS 128
#endif
struct RouteState {
  int ids[DECODE_WORDS*32+96];
  int scan[4];
};
struct RouteCursor { int begin, end, next_word; unsigned pending; };
__device__ __forceinline__ void prefetch_mask(RouteCursor& c,const unsigned* mask) {
  int base=max(0,c.next_word-DECODE_WORDS),wi=base+int(threadIdx.x);
  c.pending=0;
  if(threadIdx.x<DECODE_WORDS && wi<c.next_word){
    // Issue now, consume only after the current decoded window is exhausted.
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(c.pending) : "l"(mask+wi) : "memory");
  }
}
__device__ __forceinline__ void route_init(RouteCursor& c,int selected,int words,const unsigned* mask) {
  c.begin=selected;c.end=selected;c.next_word=words;
  prefetch_mask(c,mask);
}
// Upstream FA3 traverses logical KV tiles from high to low. Retain the low
// (<96 token) remainder, prepend another batch of decoded ascending IDs.
__device__ __forceinline__ void route_prepare(RouteState& s,RouteCursor& c,const unsigned* mask,
                                             int tile_start,int total) {
  if(tile_start+96<=PREFIX)return;
  int low=max(0,tile_start-PREFIX),high=min(total-PREFIX,tile_start+96-PREFIX);
  int tid=threadIdx.x,lane=tid%32,warp=tid/32;
  while(low<c.begin){
    int carry=max(0,min(c.end,high)-c.begin);
    int saved=tid<carry?s.ids[tid]:0;
    int base=max(0,c.next_word-DECODE_WORDS),wi=base+tid;
    unsigned bits=c.pending;
    int count=__popc(bits),sum=count;
    #pragma unroll
    for(int delta=1;delta<32;delta*=2){int v=__shfl_up_sync(0xffffffff,sum,delta);if(lane>=delta)sum+=v;}
    if(lane==31)s.scan[warp]=sum;
    route_sync();
    int offset=0,batch=0;
    #pragma unroll
    for(int w=0;w<4;w++){batch+=s.scan[w];if(w<warp)offset+=s.scan[w];}
    int pos=offset+sum-count;
    while(bits){int bit=__ffs(bits)-1;s.ids[pos++]=PREFIX+wi*32+bit;bits&=bits-1;}
    if(tid<carry)s.ids[batch+tid]=saved;
    route_sync();
    // Uniform cursor metadata is private to each producer thread.
    c.end=c.begin+carry;c.begin-=batch;c.next_word=base;
    prefetch_mask(c,mask);
  }
}
