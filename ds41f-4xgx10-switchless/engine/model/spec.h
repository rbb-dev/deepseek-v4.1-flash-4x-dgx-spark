// DSpark in the decode loop (spec.cu, DESIGN.md decision 7): the draft module, its collectives over the
// ring, and the spec step graphs, whose rows the device chooses.
#pragma once
#include <map>
#include <memory>

#include "attn/pick_nodes.h"
#include "dspark/dspark.h"
#include "model/ahead.h"
#include "model/copy_dev.h"
#include "model/impl.h"
#include "model/pattern.h"
#include "model/spec_batch.h"

namespace model::detail {

constexpr int kSpecLayer0 = 37;   // main_hidden: the inputs of layers 37, 38, 39
constexpr int kSpecPfRows = 256;  // a prefill chunk's last rows that enter the draft's windows (every slot)
// the draft module's windows as sessions keep them (state.cu): 3 rings of 256 slots of KV and scales
constexpr size_t kSpecSlot = (size_t)kHead + kHead / 32;
constexpr size_t kSpecSnapBytes = (size_t)dspark::kBlocks * 128 * kSpecSlot;     // positions [pos - 128, pos)
constexpr size_t kSpecEndBytes = (size_t)dspark::kBlocks * attn::kRing * kSpecSlot;  // the whole rings

class RingComm;

struct Spec {
  std::unique_ptr<RingComm> comm;
  std::unique_ptr<dspark::Draft> draft;
  std::vector<void*> whole;      // the drafter's mHC projections and router rows (gathered at bind), FP8 head
  uint16_t* mh = nullptr;        // main_hidden [kMaxRows][15360] of a spec step's rows
#ifdef DSGB10_DEV
  uint16_t* mhd = nullptr;       // stack4 (DSGB10_MH_DUMP; development builds): pinned [kOutSlots][kMaxSessRows][15360], the steps' rows of mh
#endif
  std::unique_ptr<copy::Index> copy;  // copy drafting's histories and tables (copy.h; null unless DSGB10_COPY / _DUMP)
  ops::SpecState* next_h = nullptr;  // host [kMaxSess]: spec_set_next's
  int32_t* pass_h = nullptr;         // host: launch_drafts' entries, anchors, units
  ops::SpecState* ss = nullptr;  // device [kMaxSess]: [0] the one-session step's; a batch step's entry k's is [k]
  // a spec step per context bucket: spec_in, a switch over the row count (body R - 1: R rows), then the
  // sampling with the verdicts, accept, draft and spec_next
  std::map<std::pair<int, int>, cudaGraphExec_t> graphs;  // (context bucket, window level as a factor: Impl::sf)
  bool quiet = false;  // spec_graphs: one line for them all
  size_t nodes = 0;    // in the last graph's bodies
  // B3 (docs/batching.md): the batch spec step per context bucket, drafts across sessions: spec_in_batch
  // (the entries' rows laid out on the device), the same switch, the sampling with verdicts per entry,
  // then per entry an if node (on when the entry takes part) with its accept in its own slot, a switch
  // over the entries on whose body runs one draft pass over them all (phase 2a, passes of at most
  // dspark::kBatchEnts), one gate kernel over the entries, and the publication. The one-session graphs
  // above never run any of it.
  std::map<std::pair<int, int>, cudaGraphExec_t> bgraphs;  // (context bucket, window level as a factor)
  int bents = 0;         // entries a batch step takes at most: min(kMaxSess, Options::slots)
  size_t bnodes = 0;     // in the last batch graph's bodies (the switch's and the ifs')
  int* row0 = nullptr;   // device [kMaxSess]: entry k's first row of the step
  int* stab = nullptr;   // device [kMaxSess][dspark::kMaxAcc]: entry k's slot table (every entry its slot)
  int* bent = nullptr;   // device [kMaxSess]: the entries on, in order (spec_batch_passes)
  ops::Trust* trust = nullptr;  // device: how far the drafter's confidence can be trusted (spec_batch.h; DSGB10_TRUST: 1 in shared steps, 2 in those of one session, 3 both)
  bool trust_shared = false, trust_one = false;
  pattern::Numbers* numbers = nullptr;  // device: record drafts (pattern.h, DSGB10_PATTERN); null: off
  pattern::Guess* guess = nullptr;      // [kMaxSess]
  pattern::Learn* learned = nullptr;    // [kMaxUnits]
  static constexpr int kPickGraphs = 8;  // step graphs: one-session and batch, a window level each
  attn::PickTable* picks = nullptr;      // device [kPickGraphs]: each graph's search and listing nodes (attn/pick_nodes.h)
  attn::PickSlots pick_slots;
  ops::DraftDepth* depth = nullptr;  // device: the drafts an entry a batch pass makes (spec_batch.h; null: always kBatchDrafts)
  ops::DepthTimes dt;                // the time drafts 4 and 5, and 6 and 7, take
  ops::PassBodies pbod{};            // the draft passes' bodies
  int* pstab = nullptr;  // device [kMaxSess][ops::kDrafts]: the passes' slot tables, by the entries on
  unsigned* mism = nullptr;  // device: --bgraph-check's count of words a pass's drafts differ from draft()'s
  // prefill: main_hidden of the chunk's rows that enter the windows. Each rank computes the rows it owns
  // into its block of pf_mh ([4][C][15360] for C rows a rank at most), one all-gather shares them, then
  // accept() takes them kMaxAcc at a time.
  int pf_rows = 0, pf_groups = 0;  // capacities: 4 C rows, accept() calls
  uint16_t* pf_mh = nullptr;
  // device, G = pf_groups: [G][2] count, pos0; [G] first row in pf_mh; [G][kMaxAcc] slot table; [kMaxEnts] 0, 1, ..; [kMaxEnts] anchors
  int* pf_acc = nullptr;
  int* pf_acc_h = nullptr;  // pinned staging
  static size_t pf_acc_ints(int g) { return (size_t)(3 + dspark::kMaxAcc) * g + 2 * dspark::kMaxEnts; }
  // long copy steps (copy_run.h, DSGB10_COPY_ROWS above 8): the one-session graph holds an exact body for each bucket of xmask (bit i:
  // wide_bucket_rows(i) rows), its accept of the final rows is chunked, and its carries are repaired after a long step
  bool xlong = false;
  int xmask = 0;
  int* zero = nullptr;       // device [1]: 0, the entry list of a lone step's packed accept
  ahead::Text* text = nullptr;    // device [nunits]: a line's text written ahead (ahead.h); null: no long steps
  int32_t* text_tok = nullptr;    // device [nunits][ahead::kMost]
  std::vector<char> text_on;      // host: the lines that were given one
  float* csave = nullptr;    // device [3][2][kMaxRows][kHead]: the wide body's ratio-2 projections and scores, per source
  ~Spec();
};

}  // namespace model::detail
