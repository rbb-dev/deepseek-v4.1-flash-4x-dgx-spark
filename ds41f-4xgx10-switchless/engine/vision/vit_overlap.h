// Two images in flight: one image's compute runs while the other's gathers do.
//
// With two images in flight, one's compute fills the other's
// gathers.
//
// How it is ordered:
//   - each image in flight has a slot: a compute stream that runs every kernel of the image, in RankRun's order;
//   - every gather of every image runs on ONE comm stream, in one order the host computes from the images alone (never
//     from timing), so every rank issues the same collectives in the same order, as the ring needs: its collectives
//     share one sequence number and three buffer sets, and two of them outstanding at once (two streams) would take
//     the same number;
//   - a gather waits for its own image's compute (an event on the slot's stream), and the image's next compute waits
//     for that gather (an event on the comm stream). Nothing else is ordered between the two images.
// The order of the gathers: the slots take turns, slot 0
// first, each turn one step of its image (compute, then its
// gather); an image that is complete hands its slot to the
// next. With OverlapSetup::lead = L an image that enters
// beside another waits until that one has issued L gathers: A0
// .. A(L-1) B0 A(L) B1 ... Two gathers apart one image's
// attention runs while the comm stream sends the other's
// largest gather, and the GPU never holds two attentions at
// once.

#pragma once
#include <cuda_runtime.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "vision/vit_rank.h"

namespace vit {

// One image of the sequence: the RankRuns that compute it on this GPU, one on a rank of the ring (the four of the
// one-GPU test). Each config is a RankRun's as usual, except: `st` is ignored (the slot's compute stream is used), and
// `work` is null (the slot's work area for that run, OverlapSetup::work), with one exception: image 0 may name its work
// area, for a range that continues an image (b0 > 0) in the area holding its x; any later image naming one stops the run
// (checked before anything is queued). The images in flight together never share a work area (checked at each entry);
// an area an image leaves is the next image's in that slot, after the leaving image's on_image_done work.
struct OverlapImage {
  std::vector<RankRunConfig> runs;
};

// Queues one gather on `comm` (and only there): gp[0 .. nruns) are the runs' gather points, equal in what they gather
// and its size (checked). image: its index in the sequence; index: the gather's index within the image's range.
using OverlapGather = std::function<void(int image, int index, const GatherPoint* gp, int nruns, cudaStream_t comm)>;

constexpr int kOverlapLead = 2;
// The most row chunks one image may have in the driver: the
// waits of a chunked image name a gather at most one
// chunk-count back, and a slot's event ring holds this many
// gathers. The engine uses 1 or 2, the tests up to 8.
constexpr int kOverlapMaxChunks = 16;
constexpr int kOverlapGatherBlocks = 8;

struct OverlapSetup {
  cudaStream_t compute[2] = {};  // a slot's stream: non-blocking, distinct from each other and from comm
  cudaStream_t comm = nullptr;   // every gather; on return the whole run is joined into it
  // work[slot][run]: the slot's work area for each run, rank_work_bytes() of the largest image it may hold; null where
  // every image names its own
  std::vector<void*> work[2];
  int in_flight = 2;  // 2: overlapped; 1: one image at a time (the sequential order, the same streams and events)
  // Test only (a negative control): the slots take their turns in the order 1, 0 on this rank. On the ring, one rank
  // that does this while the others do not pairs its gathers with another image's (images of equal grids: else the
  // collectives differ in size and the ring stops); the spans must then differ.
  bool swap_turns = false;
  std::vector<std::pair<int, int>>* order = nullptr;  // out: (image, index) of every gather, in issue order
  // How many gathers the other image has issued before an
  // entering one starts (see above). The same on every rank. 0:
  // in step.
  int lead = kOverlapLead;
  // The turns' pattern: "" (the default) takes the slots' turns A, B, A, B (A = slot 0, B = slot 1, swap_turns: B, A); a pattern
  // such as "ABBABAAB" takes them in that order, cyclically, a turn of a slot that is empty or held passing. Part of the turn
  // order: every rank must use the same. Both letters must be in it (A and B only), with two images in flight.
  std::string pattern;
  // Test instrumentation: called on the host with begin = true after a step's wait for its image's previous gather and
  // before its kernels are queued, and with begin = false after them (and before the event the gather waits for), with
  // the slot's stream; index = the gather the step ends in (the image's gather count for its last step, the span).
  std::function<void(int slot, int image, int index, bool begin, cudaStream_t st)> step_hook;
  // Called on the host when an image takes its first turn, before its first kernel is queued, with its slot and the slot's
  // stream: what the caller queues there runs before the image's work and after the slot's previous image's (its pixels
  // into the slot's pixel slot, with RankRunConfig::pixels_staged). The slot's work area: work[slot].
  std::function<void(int image, int slot, cudaStream_t st)> on_image_enter;
  // Called on the host when an image's last step has been queued (its last gather landed before it), with its slot's stream:
  // what the caller queues there runs after the image's work and before the next image's in that slot, while the slot's work
  // area still holds the image (its rows written out of it: write_span_rows / write_span_rows_quarter). Also called for a
  // range that ends before the last block (b1 < the blocks): it has no aligner output then, and no rows to write; the caller
  // checks b1.
  std::function<void(int image, int slot, cudaStream_t st)> on_image_done;
  std::vector<int>* slot_of = nullptr;  // out: the slot each image ran in, by image (its work area: work[slot] where not named)
  // The launch window (vit_chunk.h): > 0: the host queues the step
  // of gather p only once gather p - launch_window has
  // landed (an event on comm, waited for on the host: the
  // worker's thread only, never the engine's main thread).
  // 0: off (in place). Nothing the ranks agree on: a wait on this rank's own gather.
  int launch_window = 0;
  int* max_outstanding = nullptr;
};

// Runs the images of the sequence, two in flight. Queues work only: it begins after what is already queued on `comm`
// and, on return, everything it queued is ordered before what is queued on `comm` next (the caller synchronizes or
// records an event there). Each image's span (its configs' `span`) is written once `comm` passes that point.
void run_overlapped(const std::vector<OverlapImage>& images, const OverlapGather& gather, const OverlapSetup& s);

// Loads every kernel of the encoder now; returns their number;
// ms: the call's host time.
//
// Correctness never depends on two kernels running at once:
// everything a gather waits for is already queued on every
// rank, at the same place of the same order.
int load_kernels(double* ms = nullptr);

}  // namespace vit
