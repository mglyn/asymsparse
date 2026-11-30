# Third-Party Notices

AsymSparse incorporates or adapts components from the following open-source projects:

---

## 1. ClusterAttention (MIT License)

Files under `asymsparse/backends/_clustering/` adapt clustering, covariance contraction,
batched eigendecomposition, and histogram partitioning primitives from ClusterAttention.

```text
MIT License

Copyright (c) 2026 Kasper Nordenram and Amelie Dittmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. FlashInfer (Apache License 2.0)

`asymsparse/backends/sm90/sparse/build.py`, `asymsparse/backends/sm90/routing/native_select.py`,
and `asymsparse/backends/sm80/sparse/flashinfer_bitmask.cu` build against or adapt
FlashInfer's sparse mainloop, radix top-k, and FA2 prefill headers.

- Copyright (c) 2024 by FlashInfer team.
- Licensed under the Apache License, Version 2.0 (see `LICENSE` and `asymsparse/backends/sm80/sparse/THIRD_PARTY_LICENSE`).

---

## 3. FlashAttention-3 / Hopper Prefill Entry (BSD 3-Clause License)

`asymsparse/backends/sm90/sparse/build.py` adapts the Hopper kernel entry point from
FlashInfer's `prefill_sm90.cuh`, originally derived from FlashAttention-3:

```text
Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang,
Vijay Thakkar, Pradeep Ramani, Tri Dao. Modified by the FlashInfer team.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
