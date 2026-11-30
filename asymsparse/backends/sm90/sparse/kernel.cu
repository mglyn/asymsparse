// CoRoute routing/launch integration; FlashInfer attention math is included unchanged.
#include <flashinfer/attention/hopper/prefill_sm90.cuh>
#include "route.cuh"
#include "bitmask_mainloop.cuh"
#include "entry.cuh"
#include "direct_epilogue.cuh"
using namespace flashinfer;
using namespace cute;
using DT=cutlass::bfloat16_t;
struct Extra { const unsigned* mask; int n,h,groups,words; float sm_scale; };
using Base=AttentionKernelTraits<false,128,128,128,96,2,DT,DT,DT,int,DefaultAttention<false>>;
struct Traits:Base { struct SharedStorage:Base::SharedStorage { RouteState route; }; };
// Direct grid scheduler: independent Q128 work units, no expanded CSR/planner.
struct Scheduler {
 struct Params {const int* counts;int n,h,groups;};
 struct WorkTileInfo {
  int row;bool valid;
  __device__ bool is_valid(Params const&)const{return valid;}
  __device__ auto get_block_coord(Params const& p)const{
   int head=row/p.groups,g=row%p.groups;
   int length=g<PREFIX/128?p.n:p.counts[head*(p.groups-PREFIX/128)+g-PREFIX/128];
   return cute::tuple{0,0,0,head*p.n+g*128,0,min(128,p.n-g*128),length,row};
  }
 };
 __device__ WorkTileInfo get_initial_work(Params const&)const{return {int(blockIdx.x),true};}
 template<bool is_producer=false> __device__ WorkTileInfo get_next_work(Params const&,WorkTileInfo const& w)const{return{w.row,false};}
 __device__ void init_consumer()const{}
 __device__ void prefetch_next_work(Params const&,WorkTileInfo&)const{}
 __device__ void broadcast_next_work(WorkTileInfo&)const{}
};
using Main=BitmaskCollectiveMainloop<Extra,Traits,false>;
using Epi=DirectEpilogue<Traits>;
extern "C" int run_lse(void* q,void* k,void* v,void* o,void* mask,void* counts,void* lse,void* order,int n,int h,unsigned long long stream){
 int groups=(n+127)/128,words=(n-PREFIX+31)/32;
 auto main=Main::to_underlying_arguments({(DT*)q,get_gmem_layout(n*h,1,128,128,128),
 (DT*)k,get_gmem_layout(0,1,128,128,128),(DT*)v,get_gmem_layout(0,1,128,128,128),
 nullptr,-1,128,128,1,{(unsigned*)mask,n,h,groups,words,float(1.0/sqrt(128.0))}});
 auto epi=Epi::to_underlying_arguments({(DT*)o,get_gmem_layout(n*h,1,128,128,128),(float*)lse,get_lse_gmem_layout(n*h,1),(const int*)order,n,h});
 Scheduler::Params sched{(int*)counts,n,h,groups};
 auto kernel=CoRoutePrefillKernel<Main,Epi,Traits,false,false,Scheduler>;
 int smem=sizeof(Traits::SharedStorage);
 auto err=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);if(err)return err;
 void* args[]={&main,&epi,&sched};
 return cudaLaunchKernel((void*)kernel,dim3(groups*h),dim3(384),args,smem,(cudaStream_t)stream);
}
extern "C" int resources(int* out){
 cudaFuncAttributes a;auto kernel=CoRoutePrefillKernel<Main,Epi,Traits,false,false,Scheduler>;
 auto err=cudaFuncGetAttributes(&a,kernel);if(err)return err;
 out[0]=a.numRegs;out[1]=a.localSizeBytes;out[2]=sizeof(Traits::SharedStorage);return 0;
}

extern "C" int run(void* q,void* k,void* v,void* o,void* mask,void* counts,void* order,int n,int h,unsigned long long stream){
 return run_lse(q,k,v,o,mask,counts,nullptr,order,n,h,stream);
}
