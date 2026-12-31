// The experts' second half as ds41-fast's rt_prefill_moe_w2_p24a_kernel runs it (include/ds41_prefill_w2_l2reuse.cuh, MIT): one block an SM, tiles of 128 rows x
// 256 columns, one launch a band of 512 columns, over half of a pass's rows at a time, so that the band's running totals fit the L2 and never leave it. The
// picks of a row add in ascending expert id, each when the row's turn has come; the last one adds the shared expert and stores the sum in the ring's send
// buffer. No kernel waits for another rank: a band's launch waits on the stream for the band before the last to be received (moe_band_down).
// This file keeps their schedule and this engine's formats and arithmetic: an expert's output is rounded to bf16 before it is added, the shared one comes last.
// Included by prefill.cu inside its anonymous namespace.
constexpr int kBandPinMiB = 13;  // of the L2: the running totals' lines alone
constexpr int kBandRows = 128, kBandTile = 256, kBandCols = 512, kBands = kDimP / kBandCols, kBandClasses = 4, kBandThreads = 512;
constexpr int kBandLdo = kBandTile + 8;
// A 128-byte line whose content nobody reads again: it leaves the L2 without being written back.
__device__ __forceinline__ void discard_l2(const void* p) { asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory"); }
struct BandSmem {
  union {
    struct {
      uint8_t a[kBandRows * 128];   // 128 k of a row, 32-byte units swapped by row
      uint8_t w[16 * 1024];         // 16 n16 groups x 2 steps of 64 k, each lane's 16 bytes at lane * 16
    } st[2];
    struct {                        // the shared expert's tile: 64 k of its rows and of 256 columns, the 16-byte chunk c of row r at c ^ (r >> 1 & 3)
      uint8_t a[kBandRows * 64], b[kBandTile * 64];
    } sh[2];
    __nv_bfloat16 out[kBandRows * kBandLdo];
  } u;
  uint32_t sfa[5][kBandRows];       // the activations' scale words, 4 units of 32 k each
  uint32_t sfb[16][kP2P][8];        // the weights', [group][step][g]
  int at[kBandRows];  // the row's place in the band's buffers
  uint8_t slot[kBandRows];
  int id;
};
static_assert(sizeof(BandSmem) <= 99 * 1024);

// What the picks' classes (chunk * 2 + half) need, in one room: [class][expert] first bucket position and cursor, the 128-row tiles, the bands' work counters.
struct BandHead {
  int ntiles[kBandClasses];
  uint32_t ctr[kBandClasses * kBands];
  unsigned long long mark[2];       // [chunk's half in work] the sequence number of its first band
  int base[kBandClasses][1024], cur[kBandClasses][1024];
};
size_t band_room_bytes(int M, int E) { return sizeof(BandHead) + kBandClasses * (E + (size_t)M * kTopK / kBandRows + 1) * sizeof(int4); }
int band_tiles_max(int M, int E) { return E + (int)((size_t)M * kTopK / kBandRows) + 1; }
// A chunk of more than 8,192 rows goes through its bands in two groups, the first and the second half of every rank's rows: 8,192 rows x 512 columns of running
// totals are what the L2 holds.
__host__ __device__ inline int band_groups(int Q) { return Q > kBandGroup ? 2 : 1; }
struct BandShape {
  int MA, QA, QB;  // chunk 0's rows; rows a rank owns of chunk 0, of chunk 1
  __device__ int cls(int row) const {
    const bool b = row >= MA;
    const int q = b ? QB : QA, i = (b ? row - MA : row) % q;
    return 2 * b + (i >= q / band_groups(q));
  }
};

// Counts, bucket positions and tiles of every class. One CTA of 1024 threads after k_moe_bucket (off).
__global__ void __launch_bounds__(1024) k_moe_band_count(const int* idx, int P, int E, const int* off, BandShape sh, BandHead* h, int4* tiles, int maxt) {
  __shared__ int sc[kBandClasses][1024], nt[1024];
  const int e = threadIdx.x;
  for (int c = 0; c < kBandClasses; ++c) sc[c][e] = 0;
  pdl_launch_dependents();
  pdl_wait();
  __syncthreads();
  for (int i = e; i < P; i += 1024) atomicAdd(&sc[sh.cls(i / kTopK)][idx[i]], 1);
  __syncthreads();
  if (e < kBandClasses * kBands) h->ctr[e] = 0;
  int at = e < E ? off[e] : 0;
  for (int c = 0; c < kBandClasses; ++c) {
    const int n = e < E ? sc[c][e] : 0;
    if (e < E) h->base[c][e] = at, h->cur[c][e] = 0;
    nt[e] = (n + kBandRows - 1) / kBandRows;
    __syncthreads();
    int first = 0;
    for (int j = 0; j < e; ++j) first += nt[j];
    for (int j = 0; j < nt[e]; ++j) tiles[(size_t)c * maxt + first + j] = make_int4(e, at + j * kBandRows, min(kBandRows, n - j * kBandRows), j + 1 < nt[e]);
    if (e == 1023) h->ntiles[c] = first + nt[e];
    at += n;
    __syncthreads();
  }
}
// Tiles over every pick of an expert, as class 1's
__global__ void __launch_bounds__(1024) k_moe_band_whole(int P, int E, const int* off, BandHead* h, int4* tiles) {
  __shared__ int nt[1024];
  const int e = threadIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  const int at = e < E ? off[e] : 0, n = e < E ? (e + 1 < E ? off[e + 1] : P) - at : 0;
  nt[e] = (n + kBandRows - 1) / kBandRows;
  __syncthreads();
  int first = 0;
  for (int j = 0; j < e; ++j) first += nt[j];
  for (int j = 0; j < nt[e]; ++j) tiles[first + j] = make_int4(e, at + j * kBandRows, min(kBandRows, n - j * kBandRows), j + 1 < nt[e]);
  if (e == 1023) h->ntiles[1] = first + nt[e];
}
// k_moe_scatter with an expert's bucket in the order of the classes.
__global__ void k_moe_band_scatter(const int* idx, const float* wts, int n, BandShape sh, BandHead* h, int* perm_tok, float* perm_w, int* pos_of) {
  pdl_launch_dependents();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= n) return;
  const int e = idx[i], c = sh.cls(i / kTopK);
  const unsigned peers = __match_any_sync(__activemask(), e * kBandClasses + c);
  const int leader = __ffs(peers) - 1;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&h->cur[c][e], __popc(peers));
  pos = h->base[c][e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / kTopK, perm_w[pos] = wts[i], pos_of[i] = pos;
}

struct BandArgs {
  const int4* tiles;
  const int* ntiles;
  uint32_t* ctr;
  const uint8_t* slot;                 // each pick's place in its row
  uint32_t* turn;                      // [row][2] whose turn it is: 0 between bands
  float* room;                         // [row][kBandCols] the running totals, the same room for every band
  const unsigned long long* mark;
  uint8_t* sb[comm::kSlots];
  int nth, band, row0, Q, half;        // the band's place behind mark; its columns; the chunk's first row, rows a rank, which half
  int m;                               // the chunk's rows
  const uint8_t *shq, *shs;            // the shared expert's first-half outputs
  int MA, QA;                          // PAIR: chunk 0's rows, and a rank's of them
};
// The shared expert's second half runs in the same launch, its tiles behind the experts' (ds41-fast has them in front: there it is the first addend), and its rows
// add last, as a seventh pick. PAIR: both chunks' rows
template <bool CS, bool PAIR = false>
__global__ void __launch_bounds__(kBandThreads, 1) k_moe_down_band(const __grid_constant__ MoePArgs a, const __grid_constant__ BandArgs q) {
  extern __shared__ __align__(16) uint8_t raw_smem[];
  BandSmem& sm = *reinterpret_cast<BandSmem*>(raw_smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = (warp >> 3) * 64, nw = warp & 7, hq = q.Q / band_groups(q.Q);
  const BandPair pair{q.MA, q.m - q.MA, q.QA, q.Q - q.QA};
  const int per = PAIR ? pair.tiles(kBandRows) : (hq + kBandRows - 1) / kBandRows, routed = *q.ntiles * (kBandCols / kBandTile), pieces = routed + 4 * per * (kBandCols / kBandTile);
  float* const send = reinterpret_cast<float*>(q.sb[(*q.mark + q.nth) % comm::kSlots]);
  const uint64_t drop = l2_policy(1), keep = l2_policy(2), plain = l2_policy(0);
#pragma unroll 1
  for (;;) {
    if (tid == 0) sm.id = (int)atomicAdd(q.ctr, 1u);
    __syncthreads();
    const int id = sm.id;
    if (id >= pieces) return;
    const int nn = id & 1, nq0 = (q.band * kBandCols + nn * kBandTile) / 16;
    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
    int rows;
    if (id >= routed) {
      const int j = (id - routed) >> 1;
      int first, at0;
      if constexpr (PAIR) {
        const BandPair::Tile tl = pair.tile(j, kBandRows);
        first = tl.row, at0 = tl.at, rows = tl.n;
      } else {
        const int k = j / per, i0 = j % per * kBandRows;
        first = k * q.Q + q.half * hq + i0, at0 = k * hq + i0;
        rows = min(min(kBandRows, hq - i0), q.m - first);
      }
      if (rows <= 0) continue;
      if (tid < kBandRows) sm.at[tid] = at0 + tid, sm.slot[tid] = kTopK;
      const uint8_t* const x = q.shq + (size_t)(q.row0 + first) * kInterP;
      const uint8_t* const xsc = q.shs + (size_t)(q.row0 + first) * kKB2P;
      const uint8_t* const w0 = a.w.sh_w2 + (size_t)(nq0 * 2) * (kInterP / 64) * 512;
      auto issue = [&](int st, int kt) {
        const int r = tid >> 2, c = tid & 3;
        cp_async16<true>(smem_addr(sm.u.sh[st].a) + r * 64 + 16 * (c ^ ((r >> 1) & 3)), x + (size_t)r * kInterP + kt * 64 + 16 * c, r < rows, nn ? drop : plain);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int n = r + 128 * i;
          cp_async16<true>(smem_addr(sm.u.sh[st].b) + n * 64 + 16 * (c ^ ((n >> 1) & 3)), w0 + (size_t)(n >> 3) * (kInterP / 64) * 512 + kt * 512 + (n & 7) * 64 + 16 * c, true, keep);
        }
        cp_async_commit();
      };
      const int sub = min(4, max(0, (rows - wm + 15) >> 4));
      const uint16_t* sfb_p = reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(nq0 / 2 + nw) * kKB2P);
      issue(0, 0);
#pragma unroll 1
      for (int kt = 0; kt < kInterP / 64; ++kt) {
        cp_async_wait<0>();
        __syncthreads();
        const int st = kt & 1;
        if (kt + 1 < kInterP / 64) issue(st ^ 1, kt + 1);
        if (sub <= 0) continue;
        const uint32_t sfb = __ldg(sfb_p + kt), sa = smem_addr(sm.u.sh[st].a), sb = smem_addr(sm.u.sh[st].b);
        uint32_t sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r = min(wm + mi * 16 + g + 8 * (lane & 1), rows - 1);
          sfa[mi] = __ldg(reinterpret_cast<const uint16_t*>(xsc + (size_t)r * kKB2P) + kt);
        }
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          uint32_t b[4][2];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = nw * 32 + i * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
            ldsm4(sb + r * 64 + 16 * (c ^ ((r >> 1) & 3)), b[2 * i][0], b[2 * i][1], b[2 * i + 1][0], b[2 * i + 1][1]);
          }
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi >= sub) break;
            const int r = wm + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
            uint32_t f0, f1, f2, f3;
            ldsm4(sa + r * 64 + 16 * (c ^ ((r >> 1) & 3)), f0, f1, f2, f3);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_e4m3_e4m3(acc[mi][ni], f0, f1, f2, f3, b[ni][0], b[ni][1], sfa[mi] >> (8 * kb), sfb >> (8 * kb));
          }
        }
      }
      __syncthreads();
    } else {
    const int4 te = q.tiles[id >> 1];
    const int e = te.x, base = te.y;
    rows = te.z;
    const uint8_t* const ha = a.hq + (size_t)base * kInterP;
    const uint8_t* const w0 = a.w.w2 + (size_t)e * kW2P + (size_t)nq0 * kP2P * 512;
    const uint64_t pol_a = nn ? drop : plain, pol_w = te.w ? plain : drop;
    // a step of 128 k (the last of 64): two copies of 16 bytes a thread of each kind
    auto issue = [&](auto stt, int ks) {
      constexpr int st = decltype(stt)::value;
      const uint32_t sa = smem_addr(sm.u.st[st].a), sw = smem_addr(sm.u.st[st].w);
      const bool full = ks < 4;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int u = tid + kBandThreads * k, r = u >> 3, c = u & 7;
        cp_async16<true>(sa + r * 128 + 32 * ((c >> 1) ^ (r & 3)) + 16 * (c & 1), ha + (size_t)r * kInterP + ks * 128 + 16 * c, r < rows && (full || c < 4), pol_a);
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int u = tid + kBandThreads * k, grp = u >> 6, c = u & 63;
        if (full || c < 32) cp_async16<true>(sw + grp * 1024 + 16 * c, w0 + (size_t)grp * kP2P * 512 + ks * 1024 + 16 * c, true, pol_w);
      }
      cp_async_commit();
    };
    constexpr std::integral_constant<int, 0> s0{};
    constexpr std::integral_constant<int, 1> s1{};
    issue(s0, 0);
    issue(s1, 1);
    if (tid < kBandRows) {
      if constexpr (PAIR) {
        sm.at[tid] = pair.at(tid < rows ? a.perm_tok[base + tid] : 0);
      } else {
        const int tok = tid < rows ? a.perm_tok[base + tid] : 0, r = tok - q.row0, k = r / q.Q;
        sm.at[tid] = k * hq + (r - k * q.Q) - q.half * hq;
      }
      sm.slot[tid] = tid < rows ? q.slot[base + tid] : 0;
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        uint32_t v = 0x7f7f7f7fu;
        if (tid < rows) {
          const uint16_t* const p = reinterpret_cast<const uint16_t*>(a.hs + (size_t)(base + tid) * kKB2P) + 2 * j;
          v = __ldg(p) | (j < 4 ? (uint32_t)__ldg(p + 1) << 16 : 0u);
        }
        sm.sfa[j][tid] = v;
      }
    } else {
#pragma unroll
      for (int i = tid - kBandRows; i < 16 * kP2P * 8; i += kBandThreads - kBandRows) {
        const int grp = i / (kP2P * 8), p = i / 8 % kP2P, gg = i & 7;
        const uint32_t* const rw = reinterpret_cast<const uint32_t*>(a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + grp) * kP2P + p) * 32) + gg;
        if constexpr (CS) {
          const uint32_t* const c = a.w.c2.code + ((size_t)e * kT2P + nq0 + grp) * kB2P;
          const uint32_t code = __ldg(c + p), flag = __ldg(c + kP2P);
          sm.sfb[grp][p][gg] = flag >> p & 1u ? __ldg(rw) : ((code >> gg) & 0x01010101u) + a.w.c2.base4;
        } else {
          sm.sfb[grp][p][gg] = __ldg(rw);
        }
      }
    }
    const int sub = min(4, max(0, (rows - wm + 15) >> 4));
    auto step = [&](auto stt, auto kst) {
      constexpr int st = decltype(stt)::value, ks = decltype(kst)::value;
      if (sub <= 0) return;
      const uint32_t A = smem_addr(sm.u.st[st].a);
      const uint8_t* const W = sm.u.st[st].w + 2 * nw * 1024 + lane * 16;
      uint32_t sfa[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) sfa[mi] = sm.sfa[ks][wm + mi * 16 + g + 8 * (lane & 1)];
#pragma unroll
      for (int unit = 0; unit < (ks < 4 ? 4 : 2); ++unit) {
        const int p2 = unit >> 1, blk = unit & 1;
        uint32_t b0[4], b1[4], sfb[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint4 w = *reinterpret_cast<const uint4*>(W + i * 1024 + p2 * 512);
          sfb[i] = sm.sfb[2 * nw + i][2 * ks + p2][g];
#pragma unroll
          for (int h = 0; h < 2; ++h) e2m1x8_split((&w.x)[2 * h + blk], b0[2 * i + h], b1[2 * i + h]);
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= sub) break;
          const int r = wm + mi * 16 + g, off = 32 * (unit ^ (r & 3)) + 8 * t;
          const uint32_t pa = A + r * 128 + off;
          const uint32_t a0 = lds1v<0>(pa), a1 = lds1v<8 * 128>(pa), a2 = lds1v<4>(pa), a3 = lds1v<8 * 128 + 4>(pa);
#pragma unroll
          for (int n = 0; n < 4; ++n)
            mma_e4m3_e2m1_sel(acc[mi][n], a0, a1, a2, a3, b0[n], b1[n], sfa[mi], (uint16_t)unit, sfb[n >> 1], (uint16_t)(2 * (n & 1) + blk));
        }
      }
    };
    cp_async_wait<1>();
    __syncthreads();
    step(s0, std::integral_constant<int, 0>{});
    cp_async_wait<0>();
    __syncthreads();
    issue(s0, 2);
    step(s1, std::integral_constant<int, 1>{});
    cp_async_wait<0>();
    __syncthreads();
    issue(s1, 3);
    step(s0, std::integral_constant<int, 2>{});
    cp_async_wait<0>();
    __syncthreads();
    issue(s0, 4);
    step(s1, std::integral_constant<int, 3>{});
    cp_async_wait<0>();
    __syncthreads();
    step(s0, std::integral_constant<int, 4>{});
    __syncthreads();
    }
    // the outputs, rounded to bf16, over the stages' room; then every warp adds eight of the rows, each when its turn has come
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int r = wm + mi * 16 + g, c = nw * 32 + 8 * n + 2 * t;
        *reinterpret_cast<uint32_t*>(&sm.u.out[r * kBandLdo + c]) = pack_bf16x2(acc[mi][n][0], acc[mi][n][1]);
        *reinterpret_cast<uint32_t*>(&sm.u.out[(r + 8) * kBandLdo + c]) = pack_bf16x2(acc[mi][n][2], acc[mi][n][3]);
      }
    __syncthreads();
    const int mine = warp + 16 * lane;  // lanes 0 to 7: a row each
    const bool has = lane < 8 && mine < rows;
    uint32_t* const tp = q.turn + (has ? sm.at[mine] : 0) * 2 + nn;
    const uint32_t place = has ? sm.slot[mine] : 0u;
    uint32_t left = __ballot_sync(0xffffffffu, has);
    int idle = 0;
    while (left) {
      const bool c = (left >> lane & 1u) && (place == 0u || ld_relaxed(tp) == place);
      const uint32_t come = __ballot_sync(0xffffffffu, c);
      if (!come) {
        if (++idle > 2) __nanosleep(idle > 8 ? 64 : 32);
        continue;
      }
      idle = 0;
      fence_gpu();
      __syncwarp();  // each lane's fence before the barrier: every lane sees what the picks before stored
      float4 x[8][2];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        x[i][0] = x[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (!(come >> i & 1u)) continue;
        const int r = warp + 16 * i, sl = sm.slot[r];
        const float* const p = q.room + (size_t)sm.at[r] * kBandCols + nn * kBandTile + 4 * lane;
        if (sl) x[i][0] = ldg_cg_f4(p, sl == kTopK ? drop : keep), x[i][1] = ldg_cg_f4(p + 128, sl == kTopK ? drop : keep);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (!(come >> i & 1u)) continue;
        const int r = warp + 16 * i;
        const bool last = sm.slot[r] == kTopK;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint2 v = *reinterpret_cast<const uint2*>(&sm.u.out[r * kBandLdo + 128 * k + 4 * lane]);
          float4 y = x[i][k];
          y.x += bf16_lo(v.x), y.y += bf16_hi(v.x), y.z += bf16_lo(v.y), y.w += bf16_hi(v.y);
          stg_f4((last ? send : q.room) + (size_t)sm.at[r] * kBandCols + nn * kBandTile + 128 * k + 4 * lane, y, last ? drop : keep);
        }
      }
      fence_gpu();
      __syncwarp();
      // a finished row's totals: their lines go (every lane has read them), or they would hold the L2 against the kernels after the bands
      if (lane < 8)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if ((come >> i & 1u) && sm.slot[warp + 16 * i] == kTopK) discard_l2(q.room + (size_t)sm.at[warp + 16 * i] * kBandCols + nn * kBandTile + 32 * lane);
      if (c) {
        fence_gpu();  // after the barrier: every lane's sums are out before any turn moves on
        st_relaxed(tp, place == kTopK ? 0u : place + 1u);
      }
      left &= ~come;
    }
    __syncthreads();  // the shared memory is free for the next piece
  }
}

// The sequence number of the collective the channel runs next, for the bands behind it.
__global__ void k_band_mark(comm::DevChannel ch, unsigned long long* mark) { *mark = comm::next_seq(ch); }

// The band's transfer starts right behind the experts, on their stream, while the comm stream may still add an earlier band up (ds41-fast's signal kernel). The
// stream has waited for the arrival of the band before, and with it for the end of the sums of the one before that: ring.h's rule for a post.
__global__ void k_band_bell(comm::DevChannel ch, const unsigned long long* mark, int nth, uint32_t nbytes) {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  comm::ring_bell(ch, *mark + nth, nbytes, comm::kOpReduceScatter);
}
__global__ void k_band_arrive(comm::DevChannel ch) { comm::poll_arrived(ch, comm::next_seq(ch)); }

// A band, whole in the send buffer, to the other ranks and theirs added to it: a reduce-scatter whose copy the experts have done already. k_band_bell has sent
// it and k_band_arrive has seen the others'. PAIR: rows from
// QA on go to out2.
template <bool PAIR = false>
__global__ void __launch_bounds__(256) k_band_rs(comm::DevChannel ch, int hq, int cols, __nv_bfloat16* out, size_t ld_out, __nv_bfloat16* out2, int QA) {
  const uint64_t s = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)hq * cols * 4, qoff = ch.rank * qbytes;
  const uint32_t pl = (uint32_t)(qbytes / 16);
  for (uint32_t j0 = t0; j0 < pl; j0 += 4 * stride) {
    uint4 v[4][comm::kRanks];
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int k = 0; k < comm::kRanks; ++k)
        if (j0 + u * stride < pl) v[u][k] = comm::ld_cv16(comm::src(ch, s, k) + qoff + (size_t)(j0 + u * stride) * 16);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t j = j0 + u * stride;
      if (j >= pl) break;
      float x[4] = {__uint_as_float(v[u][0].x), __uint_as_float(v[u][0].y), __uint_as_float(v[u][0].z), __uint_as_float(v[u][0].w)};
#pragma unroll
      for (int k = 1; k < comm::kRanks; ++k)
        x[0] += __uint_as_float(v[u][k].x), x[1] += __uint_as_float(v[u][k].y), x[2] += __uint_as_float(v[u][k].z), x[3] += __uint_as_float(v[u][k].w);
      const uint32_t el = j * 4, row = el / cols, col = el % cols;
      __nv_bfloat16* to = out + (size_t)row * ld_out;
      if constexpr (PAIR)
        if ((int)row >= QA) to = out2 + (size_t)((int)row - QA) * ld_out;
      *reinterpret_cast<uint2*>(to + col) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
    }
  }
  comm::finish_grid(ch, s);
}
