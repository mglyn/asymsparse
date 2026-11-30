#pragma once
__device__ __forceinline__ float moments_div_full(float a,float b){
 float c;asm("div.full.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));return c;
}
