// The experts' first half as ds41-fast's rt_prefill_moe_w1w3_pipe_kernel runs it (include/ds41_prefill_w1w3_pipe.cuh, MIT): one block an SM until the work is
// gone. Twelve warps calculate with 152 registers a lane, three load, one looks ahead (56 registers each: setmaxnreg moves the rest to the calculating ones).
// Tiles of 96 rows x 192 columns; a ring of four 64-k stages runs on across the tiles, so the next tile loads while this one's results are packed. This file
// keeps their schedule and this engine's formats and arithmetic: the same MMAs in the same order for every output as k_moe_up_p, the same rounding.
// Included by prefill.cu inside its anonymous namespace.
constexpr int kPipeRows = 96, kPipeCols = 192, kPipeGrps = kPipeCols / 16, kPipePans = kInterP / kPipeCols;
constexpr int kPipeStages = 4, kPipeLoad = 3, kPipeCalc = 12, kPipeThreads = 512;
constexpr int kPipeRunSteps = 8, kPipeRunRing = 4;  // the look-ahead into the L2: runs of 512 k, at most four ahead of the loaders
static_assert(kInterP % kPipeCols == 0 && kP1P % kPipeRunSteps == 0 && kP1P % 2 == 0 && kPipeStages % 2 == 0);
struct PipeHead {
  int tiles;           // written by k_moe_pipe_tiles
  int pad[31];
  uint32_t ticket;     // the next piece
  int pad2[31];
};
inline size_t pipe_room_bytes(size_t P, int E) { return sizeof(PipeHead) + (E + P / kPipeRows + 1) * kPipePans * sizeof(int4); }
struct alignas(128) PipeSmem {
  struct Stage {
    uint8_t a[kPipeRows * 64];              // activations, 64 k a row, 32-byte units swapped by row
    uint8_t w[2 * kPipeGrps * 512];         // w1's then w3's n16 groups, each lane's 16 bytes at lane * 16
    uint8_t ws[2 * kPipeGrps * 32];         // the groups' scale words, the 8 words of g: raw from memory, or written out of the code by the loader
  } st[kPipeStages];
  static_assert(sizeof(Stage) % 128 == 0);  // so that a place in a stage keeps its bits below 128 in every stage
  uint4 xsc[kPipeRunRing][kPipeRows];       // a run's scales: 16 bytes a row, the scout's one request for 512 k (a request a stage is eight times as many)
  uint32_t code[kPipeRunRing][2 * kPipeGrps][kPipeRunSteps];  // CS: the groups' code words
  uint4 place[32 * kPipeCalc];  // a calculating lane's addresses, at_a, at_w, at_s, at_g: one load where their making is thirty instructions and four registers
  uint64_t full[kPipeStages], empty[kPipeStages], job_full[2], job_empty[2], run_full[kPipeRunRing], run_empty[kPipeRunRing];
  int tok[2][kPipeRows];
  float rw[2][kPipeRows];
  uint32_t raw[2][kPipeGrps * 8];           // CS: [group][3 mat + j]: steps 32 j .. 32 j + 31 whose scale word is raw
  int4 job[2];                              // expert (-1: no more), first n16 group, first bucket position, rows
  int keep[2];                              // bit 0 the weights, bit 1 the activations stay in the L2 for the next piece
};
constexpr int kPipeSmem = sizeof(PipeSmem);
static_assert(kPipeSmem <= 99 * 1024);

template <int AT = 0>
__device__ __forceinline__ uint2 lds2(uint32_t p) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2+%3];" : "=r"(v.x), "=r"(v.y) : "r"(p), "n"(AT));
  return v;
}
template <int AT = 0>
__device__ __forceinline__ uint4 lds4(uint32_t p) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+%5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(p), "n"(AT));
  return v;
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t done;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  return __all_sync(0xffffffffu, done);
}
__device__ __forceinline__ void cp_bulk_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar),
               "l"(pol) : "memory");
}
__device__ __forceinline__ void prefetch_l2_keep(const void* p) { asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p)); }

// The work queue, ds41-fast's emit_p43a (include/ds41_prefill_w1w3_tiled.cuh): waves of 48 pieces, one an SM, that mix experts with several tiles, whose weights are in the
// L2 after the first, with experts of one tile, which stream theirs. Within a wave an expert's tiles of one panel stand side by side, and a tile's panels a short
// way apart. One CTA of 1024 threads after k_moe_bucket; one prefix over (experts of one tile) << 16 | tiles of the others.
__device__ __forceinline__ int pipe_count(int rows) { return rows > kPipeRows ? (rows + kPipeRows - 1) / kPipeRows : (int)(rows > 0) << 16; }
__global__ void __launch_bounds__(1024) k_moe_pipe_tiles(const int* cnt, const int* off, int E, PipeHead* head, int4* out) {
  constexpr int NT = kPipePans, PER = 48 / NT;  // tiles a wave
  static_assert(PER * NT == 48);
  __shared__ int sn[1024], stot;
  pdl_launch_dependents();
  pdl_wait();
  const int e = threadIdx.x, rows = e < E ? cnt[e] : 0;
  sn[e] = pipe_count(rows);
  __syncthreads();
  int begin = 0;
  for (int j = 0; j < e; ++j) begin += sn[j];
  if (e == 1023) stot = begin + sn[e];
  __syncthreads();
  const int total = stot, hot = total & 65535, cold = total >> 16;
  if (e == 0) head->tiles = hot + cold, head->ticket = 0;
  if (rows <= 0) return;
  const int share = (PER * hot + (hot + cold) / 2) / (hot + cold);
  const int hot_run = (share == 0 && hot) ? 1 : (share == PER && cold) ? PER - 1 : share;
  const bool multi = rows > kPipeRows;
  const int run = multi ? hot_run : PER - hot_run, other = multi ? cold : hot, tiles = (rows + kPipeRows - 1) / kPipeRows;
  int idx = multi ? (begin & 65535) : (begin >> 16), wave = idx / run;
  for (int first = 0; first < tiles;) {
    const int before = (wave + (int)!multi) * (PER - run);
    int pos = NT * (idx + (before < other ? before : other));
    const int room = (wave + 1) * run - idx, end = first + room < tiles ? first + room : tiles;
    for (int n = 0; n < NT; ++n)
      for (int j = first; j < end; ++j)
        out[pos++] = make_int4(e, off[e] + j * kPipeRows, min(kPipeRows, rows - j * kPipeRows), n * kPipeGrps << 8 | (multi ? 1 : 0) | (n + 1 < NT ? 2 : 0) | (j == 0 ? 4 : 0));
    idx += end - first, first = end, ++wave;
  }
}

// x again, as a value the compiler does not know: what is made of it is made here, not kept in a register from an earlier place
__device__ __forceinline__ uint32_t anew(uint32_t x) {
  asm volatile("" : "+r"(x));
  return x;
}

template <bool CS>
__global__ void __launch_bounds__(kPipeThreads, 1) k_moe_up_pipe(MoePArgs a, PipeHead* head, const int4* tiles) {
  extern __shared__ __align__(128) uint8_t raw_smem[];
  PipeSmem& sm = *reinterpret_cast<PipeSmem*>(raw_smem);
  const int tid = threadIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  if (tid == 0) {
    const uint32_t full0 = smem_addr(sm.full), empty0 = smem_addr(sm.empty), jfull0 = smem_addr(sm.job_full), jempty0 = smem_addr(sm.job_empty), rempty0 = smem_addr(sm.run_empty);
    for (int s = 0; s < kPipeStages; ++s) mbar_init(full0 + 8 * s, 32), mbar_init(empty0 + 8 * s, kPipeCalc);
    for (int s = 0; s < 2; ++s) mbar_init(jfull0 + 8 * s, 32), mbar_init(jempty0 + 8 * s, kPipeCalc + kPipeLoad);
    for (int s = 0; s < kPipeRunRing; ++s) mbar_init(smem_addr(sm.run_full) + 8 * s, 32), mbar_init(rempty0 + 8 * s, kPipeLoad + kPipeCalc);
    fence_proxy_async_smem();
  }
  __syncthreads();
  // The three loaders and the scout are one group of four warps: they give their registers up together, before their ways part. Nothing but tid lives across a
  // setmaxnreg: what does is saved to memory and read back in every stage (ds41-fast keeps such values in shared memory for the same reason).
  if (tid >= 32 * kPipeCalc) asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");

  if (tid >= 32 * (kPipeCalc + kPipeLoad)) {  // the scout: the next piece's rows, weights and flags ahead of everyone, and its lines into the L2
    const int lane = tid & 31, pieces = head->tiles * kPipePans;
    const uint32_t jfull0 = smem_addr(sm.job_full), jempty0 = smem_addr(sm.job_empty), rempty0 = smem_addr(sm.run_empty);
    uint32_t runs = 0;
#pragma unroll 1
    for (uint32_t n = 0;; ++n) {
      const int s = n & 1u;
      if (n >= 2) mbar_wait(jempty0 + 8 * s, ((n >> 1) - 1) & 1u);
      if (lane == 0) {
        const int id = (int)atomicAdd(&head->ticket, 1u);
        int4 j = make_int4(-1, 0, 0, 0);
        int keep = 0;
        if (id < pieces) {
          const int4 te = tiles[id];
          j = make_int4(te.x, te.w >> 8, te.y, te.z), keep = te.w & 255;
        }
        sm.job[s] = j, sm.keep[s] = keep;
      }
      __syncwarp();
      const int4 j = sm.job[s];
      const int e = j.x, pan = j.y / kPipeGrps, rows = j.w;
      if (e >= 0) {
#pragma unroll 1
        for (int r = lane; r < kPipeRows; r += 32) sm.tok[s][r] = r < rows ? a.perm_tok[j.z + r] : 0, sm.rw[s][r] = r < rows ? a.perm_w[j.z + r] : 0.f;
        if constexpr (CS)
#pragma unroll 1
          for (int i = lane; i < kPipeGrps * 6; i += 32) {
            const int w = i / 6, k = i % 6;
            sm.raw[s][w * 8 + k] = __ldg((k < 3 ? a.w.c1.code : a.w.c3.code) + ((uint32_t)e * kT13P + j.y + w) * kB13P + kP1P + k % 3);
          }
      }
      __syncwarp();
      mbar_arrive(jfull0 + 8 * s);
      if (e < 0) return;
      const int pr = lane * kPipePans + pan;  // the tile's panels share its rows: each fetches a third of them
      const uint8_t* const x = pr < rows ? a.xq + (size_t)sm.tok[s][pr] * kDimP : nullptr;
      const bool first = sm.keep[s] & 4;
#pragma unroll 1
      for (int w = 0; w < kP1P / kPipeRunSteps; ++w, ++runs) {
        if (runs >= kPipeRunRing) mbar_wait(rempty0 + 8 * (runs % kPipeRunRing), (runs / kPipeRunRing - 1) & 1u);
        if (x)
#pragma unroll
          for (int l = 0; l < 4; ++l) prefetch_l2_keep(x + w * 512 + l * 128);
        if (first)  // later tiles of the expert find its weights there
#pragma unroll 1
          for (int i = lane; i < 2 * kPipeGrps * 32; i += 32) {
            const int k = i >> 5, line = (k % 4) * 32 + lane, grp = (k >> 2) % kPipeGrps;  // 2 x 12 groups x 32 lines of 128 bytes a run
            const uint8_t* const p = (i >= kPipeGrps * 32 ? a.w.w3 : a.w.w1) + (size_t)e * a.w.step13 + ((size_t)(j.y + grp) * kP1P + w * kPipeRunSteps) * 512;
            if (line < 32) prefetch_l2_keep(p + line * 128);
          }
        const uint32_t q = runs % kPipeRunRing;
        const uint64_t plain = l2_policy(0);
#pragma unroll
        for (int i = 0; i < kPipeRows / 32; ++i) {
          const int r = lane + 32 * i;
          cp_async16<true>(smem_addr(&sm.xsc[q][r]), a.xs + (size_t)sm.tok[s][r] * kKB1P + w * 16, r < rows, plain);
        }
        if (CS && lane < 2 * kPipeGrps) {
          const uint32_t* const c = (lane >= kPipeGrps ? a.w.c3.code : a.w.c1.code) + ((uint32_t)e * kT13P + j.y + lane % kPipeGrps) * kB13P + w * kPipeRunSteps;
          cp_async16<true>(smem_addr(sm.code[q][lane]), c, true, plain), cp_async16<true>(smem_addr(sm.code[q][lane]) + 16, c + 4, true, plain);
        }
        cp_async_commit();
        cp_async_wait<0>();
        mbar_arrive(smem_addr(sm.run_full) + 8 * q);
      }
    }
  }

  if (tid >= 32 * kPipeCalc) {  // the loaders, a stage in three each, up to two of its stages on their way
    const int lane = tid & 31;
    const uint32_t full0 = smem_addr(sm.full), empty0 = smem_addr(sm.empty), jfull0 = smem_addr(sm.job_full), jempty0 = smem_addr(sm.job_empty), rempty0 = smem_addr(sm.run_empty);
    const uint64_t drop = l2_policy(1), keep = l2_policy(2);
    const uint32_t first = (tid >> 5) - kPipeCalc;
    uint32_t gi = first, ga = first, n = 0, run = ~0u;  // the next stage to load, the oldest not handed over yet, the piece
    int ks = first;
    bool fresh = true, drained = false;
#pragma unroll 1
    for (;;) {
      bool issue = false;
      if (!drained && gi - ga < 2u * kPipeLoad) {
        if (fresh) {
          mbar_wait(jfull0 + 8 * (n & 1u), (n >> 1) & 1u);
          fresh = false, drained = sm.job[n & 1u].x < 0;
        }
        if (!drained) {
          const uint32_t use = gi / kPipeStages, bar = empty0 + 8 * (gi % kPipeStages);
          issue = use == 0 || mbar_test(bar, (use - 1) & 1u);
          if (!issue && gi == ga) mbar_wait(bar, (use - 1) & 1u), issue = true;
        }
      }
      if (!issue) {
        if (gi == ga) return;
        if (gi - ga == kPipeLoad) cp_async_wait<0>();
        else cp_async_wait<1>();
        mbar_arrive(full0 + 8 * (ga % kPipeStages));
        ga += kPipeLoad;
        continue;
      }
      const int s = n & 1u, st = gi % kPipeStages;
      PipeSmem::Stage& S = sm.st[st];
      const int4 j = sm.job[s];
      const uint64_t pol_w = sm.keep[s] & 1 ? keep : drop, pol_x = sm.keep[s] & 2 ? keep : drop;
      bool israw = false;
      if (lane < 2 * kPipeGrps) {  // a group's 64 k are 512 bytes in a row
        const bool m3 = lane >= kPipeGrps;
        const int grp = m3 ? lane - kPipeGrps : lane;
        const uint32_t to = smem_addr(S.ws) + lane * 32;
        bool raw = true;
        if constexpr (CS) raw = sm.raw[s][grp * 8 + (m3 ? 3 : 0) + (ks >> 5)] >> (ks & 31) & 1u;
        israw = raw;
        if (raw) {
          const uint8_t* const p = (m3 ? a.w.s3 : a.w.s1) + (size_t)j.x * kS13P + ((size_t)(j.y + grp) * kP1P + ks) * 32;
          cp_async16<true>(to, p, true, pol_w), cp_async16<true>(to + 16, p + 16, true, pol_w);
        }
      }
      const uint32_t raws = __ballot_sync(0xffffffffu, israw);
      if (gi / kPipeRunSteps != run) {  // every loader has a stage or more in every run
        if (run != ~0u) {
          __syncwarp();
          if (lane == 0) mbar_arrive(rempty0 + 8 * (run % kPipeRunRing));
        }
        run = gi / kPipeRunSteps;
        if constexpr (CS) mbar_wait(smem_addr(sm.run_full) + 8 * (run % kPipeRunRing), (run / kPipeRunRing) & 1u);  // its code words
      }
      if constexpr (CS) {  // braces: without them nvcc 13.0 drops the NEXT loop from the kernel without codes
#pragma unroll 1
        for (int x = lane; x < 2 * kPipeGrps * 8; x += 32) {  // the coded groups' scale words, whole: the calculating lanes only read them
          const int grp = x >> 3, g = x & 7;
          if (raws >> grp & 1u) continue;
          *reinterpret_cast<uint32_t*>(S.ws + grp * 32 + g * 4) =
              ((sm.code[run % kPipeRunRing][grp][gi % kPipeRunSteps] >> g) & 0x01010101u) + (grp >= kPipeGrps ? a.w.c3.base4 : a.w.c1.base4);
        }
      }
      // the weights, 16 bytes a thread: the copy engine takes its orders one after another, about 125 clocks each
#pragma unroll 6
      for (int i = 0; i < 2 * kPipeGrps; ++i)
        cp_async16<true>(smem_addr(S.w) + i * 512 + lane * 16,
                         (i >= kPipeGrps ? a.w.w3 : a.w.w1) + (size_t)j.x * a.w.step13 + ((size_t)(j.y + i % kPipeGrps) * kP1P + ks) * 512 + 16 * lane, true, pol_w);
#pragma unroll 4
      for (int i = 0; i < kPipeRows * 4 / 32; ++i) {
        const int u = lane + 32 * i, r = u >> 2, c = u & 3;
        cp_async16<true>(smem_addr(S.a) + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1), a.xq + (size_t)sm.tok[s][r] * kDimP + ks * 64 + 16 * c, r < j.w, pol_x);
      }
      cp_async_commit();
      gi += kPipeLoad, ks += kPipeLoad;
      if (ks >= kP1P) {
        ks -= kP1P, ++n, fresh = true;
        __syncwarp();
        if (lane == 0) mbar_arrive(jempty0 + 8 * s);
      }
    }
  }

  // the calculating warps: 48 rows x 32 columns each
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
  using St = PipeSmem::Stage;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp / 6 * 48, wn = warp % 6;
  uint32_t smb = smem_addr(raw_smem);
  asm volatile("" : "+r"(smb));  // one register, not rebuilt
  // this lane's places inside a stage
  const uint32_t at_a = (wm + g) * 64 + 32 * ((g >> 1) & 1) + 8 * t;             // its two rows (the other 512 bytes on), 8 bytes of the first 32-k unit
  const uint32_t at_w = offsetof(St, w) + 2 * wn * 512 + lane * 16;              // w1 of the warp's first group
  const uint32_t at_s = offsetof(PipeSmem, xsc) + (wm + g + 8 * (lane & 1)) * 16;
  const uint32_t at_g = offsetof(St, ws) + 2 * wn * 32 + g * 4;                   // its scale word of the warp's first group, w1
  sm.place[tid] = make_uint4(smb + at_a, smb + at_w, smb + at_s, smb + at_g);
  uint32_t me = smb + 16 * tid;
  asm volatile("" : "+r"(me) : : "memory");  // the store above must be done before the hand-written loads read it
#pragma unroll 1
  for (uint32_t n = 0;; ++n) {
    const int js = n & 1u;
    mbar_wait(smb + offsetof(PipeSmem, job_full) + 8 * js, (n >> 1) & 1u);
    if (sm.job[js].x < 0) return;
    const int rows = sm.job[js].w, sub = min(3, max(0, (rows - wm + 15) >> 4));  // m16 tiles with rows
    float acc[3][2][4][4];  // [m16 tile][n16 group][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
    for (int mi = 0; mi < 3; ++mi)
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[mi][i][k][0] = acc[mi][i][k][1] = acc[mi][i][k][2] = acc[mi][i][k][3] = 0.f;
    // A step's multiplications over the first SUB m16 tiles. The stage lies AT bytes behind the addresses: pa the lane's two rows, by 32-k unit, pw its weights.
    // sfa: the tiles' scale words, whose byte SA + blk is the unit's; pg the lane's scale word of the warp's first group.
    auto run64 = [&](auto subs, auto att, auto sat, uint32_t pa0, uint32_t pw, const uint32_t (&sfa)[3], uint32_t pg) {
      constexpr int SUB = decltype(subs)::value, AT = decltype(att)::value, SA = decltype(sat)::value;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const uint32_t pa = pa0 ^ (32 * blk);  // the block of shared memory starts on 128 bytes
        uint32_t af[SUB][4];
        auto rows16 = [&](auto mt) {
          constexpr int mi = decltype(mt)::value;
          if constexpr (mi < SUB)
            af[mi][0] = lds1v<AT + mi * 1024>(pa), af[mi][1] = lds1v<AT + mi * 1024 + 512>(pa), af[mi][2] = lds1v<AT + mi * 1024 + 4>(pa), af[mi][3] = lds1v<AT + mi * 1024 + 516>(pa);
        };
        rows16(std::integral_constant<int, 0>{}), rows16(std::integral_constant<int, 1>{}), rows16(std::integral_constant<int, 2>{});
        auto group = [&](auto it, auto mt) {
          constexpr int i = decltype(it)::value, mat = decltype(mt)::value;
          const uint4 v = lds4<AT + i * 512 + mat * kPipeGrps * 512>(pw);  // read for each half: kept, the other half's words cost eight registers, and those spills
          const uint32_t w[2] = {blk ? v.y : v.x, blk ? v.w : v.z}, sb = lds1<AT + i * 32 + mat * kPipeGrps * 32>(pg);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint32_t b0, b1;
            e2m1x8_split(w[h], b0, b1);
#pragma unroll
            for (int mi = 0; mi < SUB; ++mi)
              mma_e4m3_e2m1_sel(acc[mi][i][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], (uint16_t)(SA + blk), sb,
                                (uint16_t)(2 * h + blk));
          }
        };
        constexpr std::integral_constant<int, 0> c0{};
        constexpr std::integral_constant<int, 1> c1{};
        group(c0, c0), group(c0, c1), group(c1, c0), group(c1, c1);
      }
    };
    // The piece for a warp with SUB m16 tiles, two steps at a time: they share their small loads. SUB 0: no row here, the warp only keeps the ring going.
    auto piece = [&](auto subs) {
      constexpr int SUB = decltype(subs)::value;
      constexpr uint32_t kPairs = kP1P / 2;  // in a piece; four make a run, two a round of the ring
      static_assert(kPipeStages == 4 && kPipeRunSteps == 8 && kPipeRunRing == 4 && kP1P % kPipeRunSteps == 0);
#pragma unroll 1
      for (uint32_t p = n * kPairs; p != n * kPairs + kPairs; ++p) {
        const uint4 at = lds4<offsetof(PipeSmem, place)>(me);
        if ((p & 3u) == 0) mbar_wait(smb + offsetof(PipeSmem, run_full) + 8 * (p >> 2 & 3u), p >> 4 & 1u);
        const uint32_t two = (p & 1u) * 2, S = two * (uint32_t)sizeof(St);  // the pair's first stage
        mbar_wait(smb + offsetof(PipeSmem, full) + 8 * two, p >> 1 & 1u);
        const uint32_t px = at.z + (p >> 2 & 3u) * (kPipeRows * 16) + 4 * (p & 3u);
        const uint32_t sfa[3] = {SUB > 0 ? lds1<0>(px) : 0u, SUB > 1 ? lds1<256>(px) : 0u, SUB > 2 ? lds1<512>(px) : 0u};  // four units' scales: the pair's
        const uint32_t pa = at.x + S, pw = at.y + S, pg = at.w + S;
        auto stage = [&](auto kt) {
          constexpr int k = decltype(kt)::value;
          if constexpr (k == 1) {  // its scales are here since the run came in: only the stage is waited for
            const uint32_t x = anew(p);
            mbar_wait(smb + offsetof(PipeSmem, full) + 16 * (x & 1u) + 8, x >> 1 & 1u);
          }
          if constexpr (SUB > 0) run64(subs, std::integral_constant<int, k * (int)sizeof(St)>{}, std::integral_constant<int, 2 * k>{}, pa, pw, sfa, pg);
          __syncwarp();
          if (lane == 0) mbar_arrive(smb + offsetof(PipeSmem, empty) + 16 * (anew(p) & 1u) + 8 * k);
        };
        stage(std::integral_constant<int, 0>{}), stage(std::integral_constant<int, 1>{});
        const uint32_t x = anew(p);
        if (lane == 0 && (x & 3u) == 3u) mbar_arrive(smb + offsetof(PipeSmem, run_empty) + 8 * (x >> 2 & 3u));
      }
    };
    if (sub == 3) piece(std::integral_constant<int, 3>{});
    else if (sub == 2) piece(std::integral_constant<int, 2>{});
    else if (sub == 1) piece(std::integral_constant<int, 1>{});
    else piece(std::integral_constant<int, 0>{});
    // SwiGLU, the routing weight, act_quant per row and 32 columns, from the registers: the four lanes of a g hold a row's 32 columns between them
    const int base = sm.job[js].z, col0 = sm.job[js].y * 16 + wn * 32;
    const uint64_t drop = l2_policy(1);
#pragma unroll
    for (int mi = 0; mi < 3; ++mi) {
      if (mi >= sub) break;
      uint32_t own[4];  // [row half h2][16-column half]: bytes of columns 2 t, 2 t + 1, 8 + 2 t, 8 + 2 t + 1
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int r = wm + mi * 16 + g + 8 * h2;
        const float rw = r < rows ? sm.rw[js][r] : 0.f;
        float v[8], am = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][k >> 1][k & 1][2 * h2 + c]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][k >> 1][2 + (k & 1)][2 * h2 + c]));
            v[2 * k + c] = __bfloat162float(__float2bfloat16_rn(rw * swiglu(gt, up)));
            am = fmaxf(am, fabsf(v[2 * k + c]));
          }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const uint32_t ex = act_scale_byte(am);
#pragma unroll
        for (int q = 0; q < 2; ++q)
          own[2 * h2 + q] = quant_e4m3(v[4 * q], ex) | quant_e4m3(v[4 * q + 1], ex) << 8 | quant_e4m3(v[4 * q + 2], ex) << 16 | quant_e4m3(v[4 * q + 3], ex) << 24;
        if (t == 0 && r < rows) a.hs[(size_t)(base + r) * kKB2P + col0 / 32] = (uint8_t)ex;
      }
      // lane t takes row half t >> 1, 16-column half t & 1, from the four lanes: a store of 16 bytes
      uint32_t from[4];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int want = t ^ x;
        const uint32_t send = (want & 2) ? ((want & 1) ? own[3] : own[2]) : ((want & 1) ? own[1] : own[0]);
        from[x] = x ? __shfl_xor_sync(0xffffffffu, send, x) : send;  // lane t ^ x's bytes
      }
      auto of = [&](int l) { return (l ^ t) & 2 ? ((l ^ t) & 1 ? from[3] : from[2]) : ((l ^ t) & 1 ? from[1] : from[0]); };
      const uint32_t c0 = of(0), c1 = of(1), c2 = of(2), c3 = of(3);
      const int r = wm + mi * 16 + g + 8 * (t >> 1);
      if (r < rows)
        stg128<true>(a.hq + (size_t)(base + r) * kInterP + col0 + 16 * (t & 1),
                     make_uint4(__byte_perm(c0, c1, 0x5410u), __byte_perm(c2, c3, 0x5410u), __byte_perm(c0, c1, 0x7632u), __byte_perm(c2, c3, 0x7632u)), drop);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smb + offsetof(PipeSmem, job_empty) + 8 * js);
  }
}
