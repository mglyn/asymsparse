# Upstream attribution

The build generates a locally modified copy of FlashInfer's sparse_mainloop.cuh
and the kernel entry function from prefill_sm90.cuh. All numerical mainloop and
epilogue code is included from the installed FlashInfer headers.

sparse_mainloop.cuh: Copyright (c) 2024 by FlashInfer team. Apache License 2.0;
full license is retained at ../../sm80/THIRD_PARTY_LICENSE.

prefill_sm90.cuh: Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang,
Vijay Thakkar, Pradeep Ramani, Tri Dao. Modified by the FlashInfer team.
BSD 3-Clause:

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
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

CoRoute modifications: producer-only bounded routing, direct work scheduling,
optional load unrolling and producer/consumer register quota changes. Upstream
source fingerprint is recorded in source.json and each generated build manifest.
