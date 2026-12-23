//! Vision (docs/vision.md): the image encoder's client. The encoder (tools/vision/vision_encoder.py, the
//! checkpoint's own ViT + aligner) turns each image record of a request into its span's rows: bf16
//! [rows][5120] for `[IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]`. The prompt's
//! placeholder ids are expanded into that many image ids, and the rows go to the engine with the SUBMIT
//! (protocol FLAG_IMAGES). Text requests never come here.
//!
//! With `--vision engine` (`VisionKind::Engine`) the encoder runs in the engine: the media worker (tools/vision/media_worker.py,
//! `--media-addr`) answers each image's padded u8 pixels and grid instead of rows. An engine of protocol version 8 pulls them: the
//! front-end asks the workers to PLAN each image (its grid, rows, hash and size, the file checked), sends the SUBMIT with the spans
//! and grids only (FLAG_PIXELS | FLAG_PIXELS_PULL), and answers each of the engine's PULLs with that image's PIXELS from a worker
//! (`PulledImages`). An older engine gets every image's pixels in the SUBMIT (FLAG_PIXELS; the layout is engine/server/pixels.h's):
//! `encode_pixels` is that path's `encode`. The limits are DeepSeek's (api-docs.deepseek.com/guides/vision): 600 images a request,
//! 8,192 pixels a side (4,096 when a request has 15 or more images), 32 MiB an image and 64 MiB of images a request; the image rows a
//! request may take are the engine's own (its CAPS frame). An engine of version 7 and the encoder container keep their limits: 100
//! images a request, `--max-image-rows`.
//!
//! An image by URL is asked of its origin again each turn (docs/vision.md, "Images by URL are asked of their origin again each turn"):
//! the front-end keeps, for each URL image it has read, what the origin said and the plan made (`Origins`), and a worker's "unchanged"
//! answer, or an origin out of reach, gives that plan again with no download and no first look.
//!
//! Wire format (TCP, loopback): request u32 len + JSON {"images": [record, ...]}; reply u32 len + JSON
//! {"ok", "error", "images": [{"rows", "hash", "grid", "ms", "bytes"}]}, then u64 len + the rows.
//! The request also carries "max_rows", the cap on the rows of all its images together, so that an
//! encoder that knows it stops early; the reply's JSON is checked against the cap here before any of
//! the rows are read.

use serde_json::Value;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// `<｜deepseek_image｜>`: the placeholder the chat encoding writes, and the id of every span position.
pub const IMAGE_TOKEN_ID: u32 = 129264;
pub const IMAGE_DIM: usize = 5120;
/// The encoder's JSON reply for images is a few hundred bytes per image.
const MAX_HEADER: usize = 16 << 20;
/// DeepSeek's API limit (api-docs.deepseek.com/guides/vision): the images (video frames included) one request may carry.
pub const MAX_IMAGES: usize = 600;
/// The images a whole frame carries: an engine of protocol version 7 and the encoder container (the engine's `kMaxFrameImages`).
pub const MAX_FRAME_IMAGES: usize = 100;
/// The frames the video clips of one request may give (ours: DeepSeek takes no video).
pub const MAX_CLIP_FRAMES: usize = 100;
pub const MAX_IMAGE_ROWS: usize = 1100;
/// DeepSeek's limits on an image: its longest side, and the side of a request of `MANY_IMAGES` or more; its bytes; a request's bytes.
pub const MAX_SIDE: u64 = 8192;
pub const MAX_SIDE_MANY: u64 = 4096;
pub const MANY_IMAGES: usize = 15;
pub const MAX_IMAGE_BYTES: usize = 32 << 20;
pub const MAX_REQUEST_IMAGE_BYTES: usize = 64 << 20;

/// The longest side an image of a request of `n_images` images may have (DeepSeek's rule).
pub fn side_limit(n_images: usize) -> u64 {
    if n_images >= MANY_IMAGES {
        MAX_SIDE_MANY
    } else {
        MAX_SIDE
    }
}
/// The default cap on the rows (image tokens) of all the images of one request sent whole (--max-image-rows: an engine of protocol
/// version 7, or the encoder container). An engine of version 8 says its own (CAPS), and the front-end has no cap of its own there.
/// Memory follows rows, not the number of images: a row is 10 KiB here (bf16 x 5120) and again in the
/// engine, so 100 full-size images (994 rows each) are ~1 GB per copy. 40,000 rows is what 100 images
/// of ~380 rows, or 40 full-size ones, take.
pub const DEFAULT_MAX_IMAGE_ROWS: usize = 40_000;
/// What a whole frame has room for; --max-image-rows cannot be raised past it.
pub const MAX_TOTAL_IMAGE_ROWS: usize = MAX_FRAME_IMAGES * MAX_IMAGE_ROWS;

/// Where the images are encoded (--vision).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionKind {
    /// The rollback: the encoder container (--vision-addr) answers rows; the SUBMIT carries rows (FLAG_IMAGES).
    Container,
    /// The default: the engine encodes; the media worker (--media-addr) answers padded pixels and the SUBMIT carries them (FLAG_PIXELS).
    Engine,
}

impl VisionKind {
    pub fn parse(s: &str) -> Option<VisionKind> {
        match s {
            "container" => Some(VisionKind::Container),
            "engine" => Some(VisionKind::Engine),
            _ => None,
        }
    }
}

/// Mixed into the hash of every image the engine encodes. The engine's rows and the container's differ in the last bits, so a
/// session made under one is no candidate under the other: the hash is part of what a session must match (session.rs).
/// The container's hash is sent as the encoder made it.
pub const ENGINE_ENCODER_KIND: u64 = 0x7069_7865_6c73_0001;

/// A pixel part's limits: the engine's own (pixels.h: `kMaxRows`, `vit::kMaxPatches`, `kPatchK`) and the frame stage it reads a
/// request's frame into (--frame-stage-mib, 400 MiB by default).
pub const MAX_PIXEL_ROWS: usize = 1024;
pub const MAX_PATCHES: usize = 9216;
pub const PATCH_BYTES: usize = 588;
pub const MAX_PIXEL_PART: usize = 400 << 20;

/// The images (video frames included) a request may carry on its path: with the CAPS of an engine that pulls, the engine's own number
/// up to DeepSeek's 600; without (an engine of version 7, the encoder container), the whole frame's 100.
pub fn image_limit(caps: Option<crate::protocol::Caps>) -> usize {
    caps.map_or(MAX_FRAME_IMAGES, |c| (c.max_images as usize).min(MAX_IMAGES))
}

/// An image's span rows for a grid of `n_h` x `n_w` patches: the aligner merges 3 x 3 patches; IMAGE_START and IMAGE_END and one
/// IMAGE_NEW_LINE per grid row (pixels.h `rows_of`).
pub fn rows_of_grid(n_h: u64, n_w: u64) -> u64 {
    let (lh, lw) = (n_h.div_ceil(3), n_w.div_ceil(3));
    lh * (lw + 1) + 2
}

/// A multiple of 8 at or above `n`: the padding of the pixel part's arrays and images.
pub fn pad8(n: usize) -> usize {
    (n + 7) & !7
}

/// Whether an error of the image path is a size of ours the request may not have (answered 413): a whole request's pixel part over
/// the frame stage or the engine's largest lease, and the media worker's pixel limit of old. DeepSeek's own limits (32 MiB an image, 64 MiB of
/// images a request, the sides) are 400 invalid_request_error wherever they are found (DeepSeek names no other status for them).
pub fn is_too_large(e: &str) -> bool {
    // a request over the engine's largest lease is "Request Too Large" too (DeepSeek's 413; the engine says 413 for it)
    (e.contains("exceeds limit of") && e.contains("pixels")) || e.starts_with("at most ") && (e.contains("MiB of image pixels") || e.contains("MiB of image memory"))
}

/// The bytes of one image row held in memory (bf16 x IMAGE_DIM).
pub const IMAGE_ROW_BYTES: usize = IMAGE_DIM * 2;

/// The default for --max-image-rows-in-flight: two requests at the default whole-request cap (more wait for room).
pub const DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT: usize = 2 * DEFAULT_MAX_IMAGE_ROWS;

/// The most rows `n_images` images sent whole can take, before the encoder or worker has said what they do take: MAX_IMAGE_ROWS each,
/// and no more than the request cap (over it the request is refused anyway).
pub fn rows_estimate(n_images: usize, max_rows: usize) -> usize {
    (n_images * MAX_IMAGE_ROWS).min(max_rows.min(MAX_TOTAL_IMAGE_ROWS))
}

/// The image rows held by the requests in flight on the whole-frame paths (an engine of protocol version 7, the encoder container),
/// against --max-image-rows-in-flight (server.rs `start_images`). Those paths hold a request's rows or pixels whole in this process
/// and again in the engine's frame, so several at once multiply that. A request that does not fit WAITS for room, first come first
/// served (a fair semaphore of rows), never refused; one whose client leaves gives its place up (its wait is dropped). A pulled request
/// (version 8) is never counted here: it holds no rows or pixels whole, and the engine's admission decides when it runs.
#[derive(Debug)]
pub struct RowsInFlight {
    max: usize,
    rows: std::sync::Arc<tokio::sync::Semaphore>,
}

/// One whole request's share of the rows in flight; dropping it gives the rows back.
#[derive(Debug)]
pub struct RowsHeld {
    permit: std::sync::Mutex<tokio::sync::OwnedSemaphorePermit>,
}

impl RowsInFlight {
    pub fn new(max: usize) -> std::sync::Arc<RowsInFlight> {
        std::sync::Arc::new(RowsInFlight { max, rows: std::sync::Arc::new(tokio::sync::Semaphore::new(max)) })
    }

    pub fn max(&self) -> usize {
        self.max
    }

    pub fn in_flight(&self) -> usize {
        self.max - self.rows.available_permits()
    }

    /// `rows` (at most the whole bound) when they fit now, else None.
    pub fn try_reserve(&self, rows: usize) -> Option<RowsHeld> {
        let n = rows.min(self.max) as u32;
        self.rows.clone().try_acquire_many_owned(n).ok().map(|p| RowsHeld { permit: std::sync::Mutex::new(p) })
    }

    /// `rows` (at most the whole bound), waiting for room behind the requests that came first.
    pub async fn reserve(&self, rows: usize) -> RowsHeld {
        let n = rows.min(self.max) as u32;
        let p = self.rows.clone().acquire_many_owned(n).await.expect("the rows' semaphore is never closed");
        RowsHeld { permit: std::sync::Mutex::new(p) }
    }
}

impl RowsHeld {
    pub fn rows(&self) -> usize {
        self.permit.lock().unwrap().num_permits()
    }

    /// Hold `rows` from now on, when that is less than what is held (it never grows: growing could pass the limit).
    pub fn shrink_to(&self, rows: usize) {
        let mut p = self.permit.lock().unwrap();
        let held = p.num_permits();
        if rows < held {
            drop(p.split(held - rows));
        }
    }
}

/// What the image requests in flight hold in the front-end (their records, fetched bytes, pixel parts, PIXELS replies on their way),
/// counted: the governor reads the process's memory apart from it, so images never push another user's conversations out. There is
/// no image budget in the front-end (the memory lend): on an engine of protocol 9 each image
/// request's memory is lent by the engine's store, F of its lease; on an older one DeepSeek's limits bound each request (600 images,
/// 32 MiB an image, 64 MiB a request) and the engine's admission decides what runs.
#[derive(Debug, Default)]
pub struct ImageMemory {
    bytes: std::sync::atomic::AtomicUsize,
}

/// One request's share of the image memory (`ImageMemory::hold`): what it holds now. Its clones are the same share; when the last is
/// dropped the count goes back.
#[derive(Debug, Clone)]
pub struct ImageHeld(std::sync::Arc<HeldInner>);

#[derive(Debug)]
struct HeldInner {
    mem: std::sync::Arc<ImageMemory>,
    bytes: std::sync::atomic::AtomicUsize,
}

impl ImageMemory {
    pub fn new() -> std::sync::Arc<ImageMemory> {
        std::sync::Arc::new(ImageMemory::default())
    }

    /// The bytes the image requests in flight hold.
    pub fn image_bytes(&self) -> usize {
        self.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A request's share, holding nothing yet.
    pub fn hold(self: &std::sync::Arc<Self>) -> ImageHeld {
        ImageHeld(std::sync::Arc::new(HeldInner { mem: self.clone(), bytes: std::sync::atomic::AtomicUsize::new(0) }))
    }

    /// `bytes` held for a while (a PIXELS reply on its way to the engine): counted until the `Lent` is dropped.
    pub fn lend(self: &std::sync::Arc<Self>, bytes: usize) -> Lent {
        self.bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Lent { mem: self.clone(), bytes }
    }

    fn give_back(&self, bytes: usize) {
        self.bytes.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Bytes counted in the image memory while this is held (`ImageMemory::lend`).
#[derive(Debug)]
pub struct Lent {
    mem: std::sync::Arc<ImageMemory>,
    bytes: usize,
}

impl Drop for Lent {
    fn drop(&mut self) {
        self.mem.give_back(self.bytes);
    }
}

impl ImageHeld {
    /// This request holds `bytes` from now on (its inline images' text at its start; nothing waits: there is no budget).
    pub async fn admit(&self, bytes: usize) {
        self.set_bytes(bytes);
    }

    /// This request holds `bytes` from now on, in place of what it held.
    pub fn set_bytes(&self, bytes: usize) {
        let before = self.0.bytes.swap(bytes, std::sync::atomic::Ordering::Relaxed);
        self.0.mem.bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        self.0.mem.give_back(before);
    }

    /// `n` bytes more (a URL image's fetched bytes).
    pub fn add(&self, n: usize) {
        self.0.bytes.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        self.0.mem.bytes.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn bytes(&self) -> usize {
        self.0.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The image memory this share is of.
    pub fn memory(&self) -> &std::sync::Arc<ImageMemory> {
        &self.0.mem
    }
}

impl Drop for HeldInner {
    fn drop(&mut self) {
        self.mem.give_back(self.bytes.load(std::sync::atomic::Ordering::Relaxed));
    }
}

#[derive(Debug, Clone)]
pub struct Encoded {
    /// rows per image, in prompt order
    pub rows: Vec<u32>,
    pub hashes: Vec<u64>,
    /// The SUBMIT's image part, as `payload` completes it: room for the span table (u32 n and 16 bytes
    /// per image), then every image's rows, bf16 little-endian, in order. The rows are read from the
    /// encoder straight into their place here, so the front-end holds them once, not once as the reply
    /// and again as the SUBMIT's part.
    pub data: Vec<u8>,
    pub ms: f64,
    /// The part carries pixels (FLAG_PIXELS), not rows (FLAG_IMAGES).
    pub pixels: bool,
    /// The part is the spans and the grids only (FLAG_PIXELS_PULL): the engine pulls each image (`PulledImages`).
    pub pull: bool,
    /// The part ends with each image's key (FLAG_IMAGE_KEYS): the engine may keep and read back the images' rows (`pull_part`).
    pub keys: bool,
}

/// A loopback encoder RPC whose answer is its JSON header: video expansion (video.rs), which returns
/// frame records and no binary data. Image rows go through `encode`, which checks the header against
/// the row cap before it reads them.
pub(crate) async fn exchange(addr: &str, body: &Value, timeout: Duration, max_data: usize) -> Result<(Value, Vec<u8>), String> {
    let body = body.to_string().into_bytes();
    if body.len() > 256 << 20 {
        return Err("media request exceeds 256 MiB".into());
    }
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| format!("image encoder: {e}"))?;
        s.write_all(&body).await.map_err(|e| format!("image encoder: {e}"))?;
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > 128 << 20 {
            return Err("image encoder: JSON reply too large".into());
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
        let n = u64::from_le_bytes(n8) as usize;
        if n > max_data {
            return Err("image encoder: reply too large".to_string());
        }
        let mut data = vec![0u8; n];
        s.read_exact(&mut data).await.map_err(|e| format!("image encoder: {e}"))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
        Ok::<_, String>((h, data))
    };
    tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())?
}

/// Whether an error of `encode` is the request's fault (answered 400) rather than the encoder's (503).
pub fn is_request_error(e: &str) -> bool {
    e.starts_with("cannot read") || e.starts_with("at most ")
}

fn too_many_rows(max_rows: usize, total: usize) -> String {
    // video frames are images by now (video.rs): they count like any other
    format!("at most {max_rows} image tokens per request (--max-image-rows); the images and video frames of this request take {total}")
}

/// The rows and hash of each image from the encoder's reply header, checked against the request and the
/// cap on its rows in total. Nothing of the rows themselves has been read or allocated at this point.
fn spans(h: &Value, n_records: usize, max_rows: usize) -> Result<(Vec<u32>, Vec<u64>), String> {
    if h.get("ok").and_then(Value::as_bool) != Some(true) {
        let e = h.get("error").and_then(Value::as_str).unwrap_or("unknown error");
        // an encoder that knows the cap stops at the image that crosses it
        if h.get("code").and_then(Value::as_str) == Some("too_many_rows") && e.starts_with("at most ") {
            return Err(e.to_string());
        }
        return Err(format!("cannot read the image: {e}"));
    }
    let imgs = h.get("images").and_then(Value::as_array).ok_or("image encoder: no images in its reply")?;
    if imgs.len() != n_records {
        return Err("image encoder: wrong number of images".into());
    }
    let mut rows = Vec::new();
    let mut hashes = Vec::new();
    for i in imgs {
        let r = i.get("rows").and_then(Value::as_u64).ok_or("image encoder: rows")?;
        if !(3..=MAX_IMAGE_ROWS as u64).contains(&r) {
            return Err("image encoder: bad span".into());
        }
        rows.push(r as u32);
        hashes.push(i.get("hash").and_then(Value::as_u64).ok_or("image encoder: an image without its hash")?);
    }
    let total: usize = rows.iter().map(|&r| r as usize).sum();
    if total > max_rows {
        return Err(too_many_rows(max_rows, total));
    }
    Ok((rows, hashes))
}

/// The images' rows from the encoder. `max_rows` caps the rows of all the images together: over it the
/// request is refused (an error that `is_request_error`) before any row is read from the encoder.
pub async fn encode(addr: &str, records: &[Value], timeout: Duration, max_rows: usize) -> Result<Encoded, String> {
    if records.len() > MAX_FRAME_IMAGES {
        return Err(format!("at most {MAX_FRAME_IMAGES} images per request"));
    }
    let max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let t0 = Instant::now();
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        // serialised from the records where they are (no copy of them first), and freed once sent:
        // inline images are megabytes each, and the wait for the encoder is the long part
        let body = EncodeRequest { images: records, max_rows }.to_bytes()?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| format!("image encoder: {e}"))?;
        s.write_all(&body).await.map_err(|e| format!("image encoder: {e}"))?;
        drop(body);
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > MAX_HEADER {
            return Err("image encoder: JSON reply too large".to_string());
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
        // the spans, and the cap on their rows, before the rows: a refused request reads and allocates none
        let (rows, hashes) = spans(&h, records.len(), max_rows)?;
        let total: usize = rows.iter().map(|&r| r as usize).sum();
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
        if u64::from_le_bytes(n8) != (total * IMAGE_DIM * 2) as u64 {
            return Err("image encoder: the rows do not match the spans".to_string());
        }
        let table = span_table_len(rows.len());
        let mut data = vec![0u8; table + total * IMAGE_DIM * 2];
        s.read_exact(&mut data[table..]).await.map_err(|e| format!("image encoder: {e}"))?;
        Ok::<_, String>((rows, hashes, data))
    };
    let (rows, hashes, data) = tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())??;
    Ok(Encoded { rows, hashes, data, ms: t0.elapsed().as_secs_f64() * 1e3, pixels: false, pull: false, keys: false })
}

/// One image of the media worker's reply, from its frame's JSON `{"ok": true, "image": {rows, hash, grid, bytes, ...}}`: its span rows,
/// hash and grid (n_h, n_w patches), the rows checked against the grid and the engine's limits.
fn image_frame(h: &Value) -> Result<(u32, u64, (u16, u16), usize), String> {
    let i = h.get("image").ok_or("image encoder: no image in its frame")?;
    let r = i.get("rows").and_then(Value::as_u64).ok_or("image encoder: rows")?;
    if !(3..=MAX_IMAGE_ROWS as u64).contains(&r) {
        return Err("image encoder: bad span".into());
    }
    let g = i.get("grid").and_then(Value::as_array).ok_or("image encoder: no grid")?;
    let at = |k: usize| g.get(k).and_then(Value::as_u64).filter(|&v| (1..=u16::MAX as u64).contains(&v)).ok_or("image encoder: bad grid");
    let (n_h, n_w) = (at(0)?, at(1)?);
    if n_h * n_w > MAX_PATCHES as u64 {
        return Err(format!("cannot read the image: {} patches, over the {MAX_PATCHES} the encoder takes", n_h * n_w));
    }
    if rows_of_grid(n_h, n_w) != r {
        return Err("image encoder: the grid does not match its rows".into());
    }
    if r as usize > MAX_PIXEL_ROWS {
        return Err(format!("cannot read the image: it takes {r} rows, over the {MAX_PIXEL_ROWS} an image takes"));
    }
    let hash = i.get("hash").and_then(Value::as_u64).ok_or("image encoder: an image without its hash")?;
    Ok((r as u32, hash, (n_h as u16, n_w as u16), PATCH_BYTES * n_h as usize * n_w as usize))
}

/// The images' padded pixels from the media worker, as the SUBMIT's pixel part (`encode_pixels_counted` with the frame stage's
/// cap and no count).
pub async fn encode_pixels(addr: &str, records: &[Value], timeout: Duration, max_rows: usize) -> Result<Encoded, String> {
    encode_pixels_counted(addr, records, timeout, max_rows, MAX_PIXEL_PART, None).await
}

/// The images' padded pixels from the media worker, as the SUBMIT's pixel part (engine/server/pixels.h): `u32 n`, n spans (the
/// table `payload` writes), n grids of `u16 n_h, u16 n_w` padded to 8 bytes, then each image's `588 x n_h x n_w` bytes padded to
/// 8. The worker answers a run of frames, each `u32 len, JSON, u64 len, bytes`: one per image in order (`{"ok": true, "image":
/// {rows, hash, grid, ms, bytes}}` and its padded u8), then the end frame `{"ok": true, "images": n}`; an error frame
/// `{"ok": false, "error", "code"}` ends the reply at any image and what came before it is dropped. Each image is read straight
/// into its place in the part, and the part's bytes are counted as the frames arrive (`held`, the front-end's image count): a request
/// is refused after the frame that takes it over `max_bytes` (at most `MAX_PIXEL_PART`, the engine's frame stage), an error
/// `is_too_large`, as it is over `max_rows` (the rows of all the images together, as for `encode`). The hashes carry
/// `ENGINE_ENCODER_KIND`.
pub async fn encode_pixels_counted(addr: &str, records: &[Value], timeout: Duration, max_rows: usize, max_bytes: usize, held: Option<&ImageHeld>) -> Result<Encoded, String> {
    if records.len() > MAX_FRAME_IMAGES {
        return Err(format!("at most {MAX_FRAME_IMAGES} images per request"));
    }
    let max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let max_bytes = max_bytes.min(MAX_PIXEL_PART);
    let n = records.len();
    let t0 = Instant::now();
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        let body = EncodeRequest { images: records, max_rows }.to_bytes()?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| format!("image encoder: {e}"))?;
        s.write_all(&body).await.map_err(|e| format!("image encoder: {e}"))?;
        drop(body);
        let grid_at = span_table_len(n);
        let data_at = grid_at + pad8(4 * n);
        let mut data = vec![0u8; data_at];
        let (mut rows, mut hashes) = (Vec::with_capacity(n), Vec::with_capacity(n));
        loop {
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
            let header_len = u32::from_le_bytes(n4) as usize;
            if header_len > MAX_HEADER {
                return Err("image encoder: JSON reply too large".to_string());
            }
            let mut h = vec![0u8; header_len];
            s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
            let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
            if h.get("ok").and_then(Value::as_bool) != Some(true) {
                let e = h.get("error").and_then(Value::as_str).unwrap_or("unknown error");
                // a worker that knows the cap stops at the image that crosses it
                if h.get("code").and_then(Value::as_str) == Some("too_many_rows") && e.starts_with("at most ") {
                    return Err(e.to_string());
                }
                return Err(format!("cannot read the image: {e}"));
            }
            if let Some(total) = h.get("images").and_then(Value::as_u64) {
                if total as usize != n || rows.len() != n {
                    return Err("image encoder: wrong number of images".into());
                }
                break;
            }
            if rows.len() == n {
                return Err("image encoder: wrong number of images".into());
            }
            let (r, hash, (n_h, n_w), bytes) = image_frame(&h)?;
            rows.push(r);
            hashes.push(hash ^ ENGINE_ENCODER_KIND);
            let total_rows: usize = rows.iter().map(|&r| r as usize).sum();
            if total_rows > max_rows {
                return Err(too_many_rows(max_rows, total_rows));
            }
            let part = data.len() + pad8(bytes);
            if part > max_bytes {
                return Err(format!("at most {} MiB of image pixels per request; the images of this request take {} MiB", max_bytes >> 20, part >> 20));
            }
            let mut n8 = [0u8; 8];
            s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
            if u64::from_le_bytes(n8) != bytes as u64 {
                return Err("image encoder: the pixels do not match the grid".to_string());
            }
            let i = rows.len() - 1;
            data[grid_at + 4 * i..grid_at + 4 * i + 2].copy_from_slice(&n_h.to_le_bytes());
            data[grid_at + 4 * i + 2..grid_at + 4 * i + 4].copy_from_slice(&n_w.to_le_bytes());
            let at = data.len();
            data.reserve_exact(pad8(bytes));
            data.resize(at + pad8(bytes), 0);
            s.read_exact(&mut data[at..at + bytes]).await.map_err(|e| format!("image encoder: {e}"))?;
            if let Some(held) = held {
                held.set_bytes(data.len());
            }
        }
        Ok::<_, String>((rows, hashes, data))
    };
    let r = tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())?;
    if r.is_err() {
        // what came before an error is dropped, and so is what it counted
        if let Some(held) = held {
            held.set_bytes(0);
        }
    }
    let (rows, hashes, data) = r?;
    Ok(Encoded { rows, hashes, data, ms: t0.elapsed().as_secs_f64() * 1e3, pixels: true, pull: false, keys: false })
}

// ------------------------------------------------------------------ pulled images: an engine of protocol version 8

/// The media workers (--media-addr, comma separated: one on each Spark). Every PLAN and PIXELS call goes to the one with the fewest
/// calls in flight (the list's order among equals). A worker that does not answer (no connection, a broken one, no reply in time) is
/// skipped and the call goes to the next, and so is one whose answer says it could not connect to a URL's host (code "unreachable": a
/// name that did not resolve there, a refused or unroutable connection). Any other answer, an error included (the host's HTTP error, a
/// slow or cut download, a file that does not decode), is final: the call is never sent twice for it. When every worker failed to
/// reach the host, the last such answer is the call's (the client's URL: a 400).
///
/// A worker is down for `down_for` (10 s) when it could not be connected to, or answered nothing at all, to any call nor a ping (a hung
/// process): calls try it last meanwhile, so a Spark that is off costs one try, not one per call (each try of a
/// down Spark waits for its connect to fail, seconds behind a dropping firewall). Its first call after that time tries it in its turn
/// again: a probe; any answer of it ends its time down. A worker that answered other calls while one call ran out of time is busy, not
/// down: that call goes to the next worker, and the worker keeps its place (one user's slow images must not push every user's calls
/// off a healthy worker).
///
/// A worker that died during a call gets no more calls until it answers a ping. An image that ends two
/// workers is refused for `IMAGE_REFUSED_FOR` without a call.
///
/// Fairness between requests: each request's calls carry its key first (`Load`), and go to the up workers where that request has the
/// fewest calls in flight; while every worker is up a request has at most `CALLS_PER_WORKER` calls in flight on each worker (the
/// worker's share for one request: its downloads per request, and a decode slot), so none of its calls waits in a worker behind its
/// own. With workers down the request's `CALLS_PER_WORKER` x workers calls go to the up ones (no per-worker cap is enforced),
/// where the worker's own per-request lane shares bound them. The workers share their lanes between requests
/// (tools/vision/media_worker.py `FairLane`).
#[derive(Debug, Default)]
pub struct Workers {
    addrs: Vec<String>,
    busy: Vec<std::sync::atomic::AtomicUsize>,
    /// when each worker's time down ends (None: up)
    down_until: std::sync::Mutex<Vec<Option<Instant>>>,
    /// when each worker last answered a call (any answer of the protocol)
    answered: std::sync::Mutex<Vec<Option<Instant>>>,
    down_for: Duration,
    next_req: std::sync::atomic::AtomicU64,
    /// whose turn it is among equally idle workers: each call starts one further down the list
    turn: std::sync::atomic::AtomicUsize,
    /// a worker that answered nothing at all for this long while a call of it waits is taken for hung (`WORKER_HUNG_AFTER`)
    hung_after: Duration,
    /// workers that ended a call without an answer; no call goes to one until it answers a ping
    ended: std::sync::Arc<std::sync::Mutex<Vec<bool>>>,
    ping_every: Duration,
    refused: std::sync::Mutex<Refused>,
    refused_for: Duration,
    /// held by the one call that is tried again after a worker ended with it
    retry: tokio::sync::Mutex<()>,
    /// what the origins of the URL images read so far said, and the plans made from them (`Origins`): the next turn asks each origin again
    origins: std::sync::Mutex<Origins>,
    /// the hosts found out of reach a moment ago: until when they are not asked about stored images, and what was said then
    out: std::sync::Mutex<std::collections::HashMap<String, (Instant, String)>>,
    out_for: Duration,
}

/// Images that ended two workers, and until when each is refused (at most `MAX_REFUSED`).
#[derive(Debug, Default)]
struct Refused(std::collections::HashMap<[u8; 16], Instant>);

impl Refused {
    /// Whether `key` is refused at `now`; refusals that ran out are dropped.
    fn has(&mut self, key: &[u8; 16], now: Instant) -> bool {
        self.0.retain(|_, until| *until > now);
        self.0.contains_key(key)
    }

    /// Refuses `key` until `until`; at the bound the refusal that ends first is dropped.
    fn add(&mut self, key: [u8; 16], until: Instant, now: Instant) {
        self.0.retain(|_, u| *u > now);
        if self.0.len() >= MAX_REFUSED && !self.0.contains_key(&key) {
            if let Some(first) = self.0.iter().min_by_key(|(_, u)| **u).map(|(k, _)| *k) {
                self.0.remove(&first);
            }
        }
        self.0.insert(key, until);
    }
}

/// The most URL images whose origins are remembered, and the most bytes of text (URLs, validators, hashes) those take together.
pub const MAX_ORIGINS: usize = 4096;
pub const MAX_ORIGIN_BYTES: usize = 16 << 20;
/// What an entry costs beyond its text: its plan and the table's room.
const ORIGIN_OVERHEAD: usize = 256;
/// The longest ETag or Last-Modified kept (the media worker sends none longer).
const MAX_VALIDATOR: usize = 512;
/// How long a host that could not be reached (or answered 500, 502, 503 or 504) is not asked again about the images stored of it, and
/// the most hosts remembered so: an outage costs one attempt a host, not one for each of its images each turn.
pub const ORIGIN_OUT_FOR: Duration = Duration::from_secs(30);
const MAX_OUT_HOSTS: usize = 256;

/// What the front-end remembers of a URL image it has read, to ask its origin again each turn (RFC 9111's conditional request, which
/// the media worker sends: tools/vision/media_worker.py, "revalidate"): what the origin said (the validators it gave and the SHA-256 of
/// the content that was read) and the plan made from that content, without its bytes. A pixel call that needs the bytes has the worker
/// read the URL again, as it does for any image whose bytes the front-end does not hold.
#[derive(Clone, Debug)]
struct Origin {
    etag: Option<String>,
    last_modified: Option<String>,
    /// what the origin's Cache-Control and Vary let a shared cache do with the plan (RFC 9111 5.2.2, 4.1)
    keep: Keep,
    /// the plan rules of the worker that made the plan (media_worker.py PLAN_RULES), sent back so that a worker of other rules reads the image plainly
    rules: Option<u64>,
    /// the content's SHA-256, 64 lowercase hex digits, as the worker said it (not the engine's image key, which carries the detail too)
    sha: String,
    planned: Planned,
    /// the plan was made under a lease (protocol 9), so its pixel charge is the lease's: a plan is used only in the same mode
    leased: bool,
}

impl Origin {
    /// This origin as a call names it.
    fn revalidate(&self) -> Revalidate<'_> {
        Revalidate { sha: &self.sha, etag: self.etag.as_deref(), last_modified: self.last_modified.as_deref(), rules: self.rules }
    }
}

/// What an origin's Cache-Control and Vary let a shared cache do with what is made of its response, as the worker says it ("keep"):
/// `Plan` (use the stored plan when the origin cannot be reached), `NoStale` (no-cache, must-revalidate, proxy-revalidate, s-maxage: keep
/// it and ask each turn, but never use it without the origin's word: an origin out of reach is an error, RFC 9111 4.2.4), `Nothing`
/// (no-store, private, Vary: *: keep nothing of the response, 5.2.2.5, 5.2.2.7, 4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keep {
    Plan,
    NoStale,
    Nothing,
}

impl Keep {
    fn parse(word: &str) -> Option<Keep> {
        match word {
            "plan" => Some(Keep::Plan),
            "no_stale" => Some(Keep::NoStale),
            "none" => Some(Keep::Nothing),
            _ => None,
        }
    }
}

/// What a worker's reply says of a URL image's origin ("origin"): the validators the origin gave, the content's SHA-256, what its
/// Cache-Control lets a shared cache keep (None: the reply says nothing of it: a 304 that left it out, the stored word stands) and the
/// worker's plan rules.
struct Seen {
    etag: Option<String>,
    last_modified: Option<String>,
    sha: String,
    keep: Option<Keep>,
    rules: Option<u64>,
}

/// The reply's "origin", cleaned: the hash must be 64 lowercase hex digits, a validator visible ASCII of at most `MAX_VALIDATOR`
/// characters (it goes back to the worker in a request header). None: the worker said nothing usable (one that does not revalidate).
fn seen_of(h: &Value) -> Option<Seen> {
    let o = h.get("origin")?;
    let sha = o.get("sha")?.as_str().filter(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))?;
    let text = |k: &str| {
        o.get(k).and_then(Value::as_str).filter(|s| !s.is_empty() && s.len() <= MAX_VALIDATOR && s.bytes().all(|b| (0x20..0x7f).contains(&b))).map(str::to_string)
    };
    let keep = o.get("keep").and_then(Value::as_str).and_then(Keep::parse);
    Some(Seen { etag: text("etag"), last_modified: text("last_modified"), sha: sha.to_string(), keep, rules: o.get("rules").and_then(Value::as_u64) })
}

/// A plan without the bytes it carries: what is kept of an image (a stored plan holds none).
fn bare(p: &Planned) -> Planned {
    Planned { rows: p.rows, hash: p.hash, grid: p.grid, bytes: p.bytes, width: p.width, height: p.height, url_bytes: None, url_sha: None, raw_len: None, pixel_charge: p.pixel_charge, sha: p.sha }
}

/// A URL image's key among the remembered origins: its http(s) URL and whether it is read at detail low (low and original of one URL are
/// two images). None for any other record: data URLs and uploaded bytes are never revalidated.
fn origin_key(record: &Value) -> Option<(String, bool)> {
    let url = record.get("url").and_then(Value::as_str).filter(|u| u.starts_with("http://") || u.starts_with("https://"))?;
    Some((url.to_string(), record.get("detail").and_then(Value::as_str) == Some("low")))
}

/// The remembered origins, at most `max_entries` of them and `max_bytes` of text: past either the least recently used goes first, and
/// reading an entry counts as using it.
#[derive(Debug)]
struct Origins {
    map: std::collections::HashMap<(String, bool), (Origin, u64)>,
    clock: u64,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl Default for Origins {
    fn default() -> Origins {
        Origins::with_caps(MAX_ORIGINS, MAX_ORIGIN_BYTES)
    }
}

impl Origins {
    fn with_caps(max_entries: usize, max_bytes: usize) -> Origins {
        Origins { map: std::collections::HashMap::new(), clock: 0, bytes: 0, max_entries, max_bytes }
    }

    /// What an entry takes: the text it holds and its overhead.
    fn cost(key: &(String, bool), o: &Origin) -> usize {
        key.0.len() + o.sha.len() + o.etag.as_ref().map_or(0, String::len) + o.last_modified.as_ref().map_or(0, String::len) + ORIGIN_OVERHEAD
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }

    fn get(&mut self, key: &(String, bool)) -> Option<Origin> {
        self.clock += 1;
        let now = self.clock;
        self.map.get_mut(key).map(|e| {
            e.1 = now;
            e.0.clone()
        })
    }

    fn put(&mut self, key: (String, bool), o: Origin) {
        self.forget(&key);
        self.clock += 1;
        self.bytes += Origins::cost(&key, &o);
        self.map.insert(key, (o, self.clock));
        while self.map.len() > self.max_entries || self.bytes > self.max_bytes {
            let oldest = self.map.iter().min_by_key(|e| (e.1).1).map(|e| e.0.clone());
            match oldest {
                Some(k) => self.forget(&k),
                None => break,
            }
        }
    }

    fn forget(&mut self, key: &(String, bool)) {
        if let Some(e) = self.map.remove(key) {
            self.bytes -= Origins::cost(key, &e.0);
        }
    }

    /// Forgets the entry of `key` only while it holds the content `sha`.
    fn forget_if(&mut self, key: &(String, bool), sha: &str) {
        if matches!(self.map.get(key), Some(e) if e.0.sha == sha) {
            self.forget(key);
        }
    }

    /// A new ETag, Last-Modified and kept word for the entry of `key`, only while it still holds the content `sha` that was asked about:
    /// a turn that read the origin before another turn replaced the entry must not put its older answer over the newer. An entry that
    /// was forgotten is not brought back.
    fn refresh(&mut self, key: &(String, bool), sha: &str, etag: Option<String>, last_modified: Option<String>, keep: Keep) {
        let Some(mut o) = self.map.get(key).filter(|e| e.0.sha == sha).map(|e| e.0.clone()) else { return };
        o.etag = etag;
        o.last_modified = last_modified;
        o.keep = keep;
        self.put(key.clone(), o);
    }
}

/// What identifies an image to the refused list: its record's text, or its bytes when fetched from a URL.
/// `Clips` is the JSON of the video clips of one call (video.rs): the call as a whole is what is refused.
#[derive(Clone, Copy, Debug)]
pub enum Content<'a> {
    Text(&'a str),
    Bytes(&'a [u8]),
    Clips(&'a [u8]),
}

impl Content<'_> {
    /// The first 128 bits of its SHA-256, hashed 1 MiB at a time.
    async fn key(&self) -> [u8; 16] {
        use sha2::{Digest, Sha256};
        let (kind, bytes): (u8, &[u8]) = match self {
            Content::Text(t) => (0, t.as_bytes()),
            Content::Bytes(b) => (1, b),
            Content::Clips(b) => (2, b),
        };
        let mut h = Sha256::new();
        h.update([kind]);
        for piece in bytes.chunks(RAW_PIECE) {
            h.update(piece);
            if bytes.len() > RAW_PIECE {
                tokio::task::yield_now().await;
            }
        }
        h.finalize()[..16].try_into().unwrap()
    }
}

/// An image in a call: its 1-based place in the request, named in errors, and what identifies it.
#[derive(Clone, Copy, Debug)]
pub struct ImageRef<'a> {
    pub n: usize,
    pub content: Content<'a>,
}

fn content_of(record: &Value) -> Option<Content<'_>> {
    inline_text(record).or_else(|| record.get("url").and_then(Value::as_str)).map(Content::Text)
}

/// One request's share of the workers: its key, which its calls name first, and its calls in flight on each worker.
#[derive(Debug)]
pub struct Load {
    id: u64,
    on: Vec<std::sync::atomic::AtomicUsize>,
}

impl Load {
    /// The key its calls name first.
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// The most calls one request has in flight on one worker: the worker's share for one request (media_worker.py
/// --fetches-per-request 2, and its decode slots less one).
pub const CALLS_PER_WORKER: usize = 2;

/// What one worker made of a call.
enum Reply {
    Answer(Value, Vec<u8>),
    Final(String),
    /// no connection (refused, unroutable, the connect timed out)
    NoConnect(String),
    /// connected, then no reply in time (or the worker hung)
    NoAnswer(String),
    /// connected, then the connection ended before an answer
    Ended(String),
}

/// How long a connect to a worker may take: a Spark that is off answers no SYN (seconds behind a dropping firewall).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// How long to wait for an answer after sending the call failed (a refusing worker answers, then closes).
const ANSWER_AFTER_CUT: Duration = Duration::from_secs(1);

/// How long an image that ended two media workers is refused.
pub const IMAGE_REFUSED_FOR: Duration = Duration::from_secs(600);

/// The most images in the refused list; the one that ends first goes when it is full.
const MAX_REFUSED: usize = 1024;

/// How often a worker that ended a call is pinged, until it answers.
pub const ENDED_PING_EVERY: Duration = Duration::from_millis(500);

/// How long a call waits when every worker has ended; a dead worker is restarted in seconds.
const ENDED_WAIT: Duration = Duration::from_secs(10);

/// A call in flight to worker `i`, counted while it lasts.
struct Busy<'a>(&'a std::sync::atomic::AtomicUsize);
impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Workers {
    /// From --media-addr: one address or several, comma separated.
    pub fn new(list: Option<&str>) -> Workers {
        let addrs: Vec<String> = list.map_or(Vec::new(), |l| l.split(',').map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect());
        let busy = addrs.iter().map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
        let down_until = std::sync::Mutex::new(vec![None; addrs.len()]);
        let answered = std::sync::Mutex::new(vec![None; addrs.len()]);
        let ended = std::sync::Arc::new(std::sync::Mutex::new(vec![false; addrs.len()]));
        Workers {
            addrs,
            busy,
            down_until,
            answered,
            down_for: WORKER_DOWN_FOR,
            next_req: std::sync::atomic::AtomicU64::new(1),
            turn: Default::default(),
            hung_after: WORKER_HUNG_AFTER,
            ended,
            ping_every: ENDED_PING_EVERY,
            refused: Default::default(),
            refused_for: IMAGE_REFUSED_FOR,
            retry: Default::default(),
            origins: Default::default(),
            out: Default::default(),
            out_for: ORIGIN_OUT_FOR,
        }
    }

    /// A new request's share: its own key, no calls in flight.
    pub fn load(&self) -> Load {
        let id = self.next_req.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Load { id, on: self.addrs.iter().map(|_| std::sync::atomic::AtomicUsize::new(0)).collect() }
    }

    /// The same workers with another time down after a call they did not answer (a test's short one).
    pub fn with_down_for(mut self, d: Duration) -> Workers {
        self.down_for = d;
        self
    }

    pub fn with_refused_for(mut self, d: Duration) -> Workers {
        self.refused_for = d;
        self
    }

    /// The same workers with another time for which a host found out of reach is not asked again (a test's short one, or none).
    pub fn with_out_for(mut self, d: Duration) -> Workers {
        self.out_for = d;
        self
    }

    pub fn with_ping_every(mut self, d: Duration) -> Workers {
        self.ping_every = d;
        self
    }

    /// The same workers with another silence after which a worker with calls in flight is taken for hung (a test's short one).
    pub fn with_hung_after(mut self, d: Duration) -> Workers {
        self.hung_after = d;
        self
    }

    /// Resolves when worker `i` is hung: it has answered nothing at all (to any call) for `hung_after`, counted from `started` at the
    /// earliest, AND it does not answer a ping (its own lane, answered at once by a live worker whatever its lanes hold). A worker
    /// that answers other calls, or the ping, is alive: its call (a long download, a clip) is waited for, never sent again.
    async fn hung(&self, i: usize, started: Instant) {
        let every = (self.hung_after / 4).clamp(Duration::from_millis(50), Duration::from_secs(1));
        loop {
            tokio::time::sleep(every).await;
            let last = self.answered.lock().unwrap().get(i).copied().flatten().map_or(started, |t| t.max(started));
            if last.elapsed() >= self.hung_after {
                if !self.ping(i).await {
                    return;
                }
                if let Some(t) = self.answered.lock().unwrap().get_mut(i) {
                    *t = Some(Instant::now()); // alive: the next look is `hung_after` from now
                }
            }
        }
    }

    /// Whether worker `i` answers a ping in time (its liveness, apart from its calls).
    async fn ping(&self, i: usize) -> bool {
        ping_at(&self.addrs[i], self.ping_wait()).await
    }

    fn ping_wait(&self) -> Duration {
        self.hung_after.clamp(Duration::from_millis(200), Duration::from_secs(2))
    }

    fn is_ended(&self, i: usize) -> bool {
        self.ended.lock().unwrap().get(i).copied().unwrap_or(false)
    }

    fn end(&self, i: usize) {
        match self.ended.lock().unwrap().get_mut(i) {
            Some(e) if !*e => *e = true,
            _ => return,
        }
        let (addr, ended, every, wait) = (self.addrs[i].clone(), self.ended.clone(), self.ping_every, self.ping_wait());
        let Ok(rt) = tokio::runtime::Handle::try_current() else {
            self.ended.lock().unwrap()[i] = false;
            return;
        };
        rt.spawn(async move {
            loop {
                tokio::time::sleep(every).await;
                if ping_at(&addr, wait).await {
                    if let Some(e) = ended.lock().unwrap().get_mut(i) {
                        *e = false;
                    }
                    return;
                }
            }
        });
    }

    /// Waits up to `ENDED_WAIT` or `most` until one worker answers a ping; whether one is back.
    async fn one_is_back(&self, most: Duration) -> bool {
        let t0 = Instant::now();
        while self.ended.lock().unwrap().iter().all(|e| *e) {
            if t0.elapsed() >= ENDED_WAIT.min(most) {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        true
    }

    /// The error for `image` when it ended two workers recently; an empty list costs no hashing.
    async fn refusal(&self, image: &ImageRef<'_>) -> Option<String> {
        if self.refused.lock().unwrap().0.is_empty() {
            return None;
        }
        let key = image.content.key().await;
        let refused = self.refused.lock().unwrap().has(&key, Instant::now());
        refused.then(|| self.refused_error(image))
    }

    /// Refuses `image` for `refused_for` and returns the request's error.
    async fn refuse(&self, image: &ImageRef<'_>) -> String {
        let key = image.content.key().await;
        let now = Instant::now();
        self.refused.lock().unwrap().add(key, now + self.refused_for, now);
        match image.content {
            Content::Clips(_) => eprintln!("media worker: a call with video clips ended two workers; it is refused for {} s", self.refused_for.as_secs()),
            _ => eprintln!("media worker: image {} ended two workers; it is refused for {} s", image.n, self.refused_for.as_secs()),
        }
        self.refused_error(image)
    }

    fn refused_error(&self, image: &ImageRef<'_>) -> String {
        let s = self.refused_for.as_secs();
        let time = if s >= 60 { format!("{} minute{}", s / 60, if s / 60 == 1 { "" } else { "s" }) } else { format!("{s} s") };
        match image.content {
            Content::Clips(_) => format!("cannot read the video clips of this request: they ended two media workers while they were read, so they are refused for {time}"),
            _ => format!("cannot read image {}: it ended two media workers while they read it, so it is refused for {time}", image.n),
        }
    }

    /// How long a worker that gave no answer is tried last.
    pub fn down_for(&self) -> Duration {
        self.down_for
    }

    /// Whether each worker is down now (tried last), in the list's order.
    pub fn down(&self) -> Vec<bool> {
        let now = Instant::now();
        let ended = self.ended.lock().unwrap().clone();
        self.down_until.lock().unwrap().iter().enumerate().map(|(i, d)| d.is_some_and(|t| t > now) || ended.get(i).copied().unwrap_or(false)).collect()
    }

    pub fn len(&self) -> usize {
        self.addrs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.addrs.is_empty()
    }

    /// The calls in flight to each worker, in the list's order.
    pub fn in_flight(&self) -> Vec<usize> {
        self.busy.iter().map(|b| b.load(std::sync::atomic::Ordering::Relaxed)).collect()
    }

    /// The workers in the order a call of `load`'s request tries them: up before down, then the fewest calls
    /// of this request in flight, then the fewest in flight, then in turn (so a reader that pulls one image
    /// at a time spreads its calls). Workers that ended a call and answered no ping since are left out.
    fn order(&self, load: &Load) -> Vec<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let now = Instant::now();
        let n = self.addrs.len().max(1);
        let first = self.turn.fetch_add(1, Relaxed) % n;
        let ended = self.ended.lock().unwrap().clone();
        let down = self.down_until.lock().unwrap();
        let mut o: Vec<usize> = (0..self.addrs.len()).filter(|&i| !ended.get(i).copied().unwrap_or(false)).collect();
        o.sort_by_key(|&i| (down.get(i).copied().flatten().is_some_and(|t| t > now), load.on.get(i).map_or(0, |c| c.load(Relaxed)), self.busy[i].load(Relaxed), (i + n - first) % n));
        o
    }

    /// Whether worker `i` answered any call since `since`.
    fn answered_since(&self, i: usize, since: Instant) -> bool {
        self.answered.lock().unwrap().get(i).copied().flatten().is_some_and(|t| t >= since)
    }

    /// Worker `i` gave no answer (`down`: it is tried last for `down_for`) or answered (up again).
    fn mark(&self, i: usize, down: bool) {
        if let Some(d) = self.down_until.lock().unwrap().get_mut(i) {
            *d = down.then(|| Instant::now() + self.down_for);
        }
    }

    /// One call of `load`'s request (`body` as its JSON, its request's key first, then the `raw` part after it, when there is one: an
    /// image's bytes) on the first worker of `order` that answers: the answer's JSON and bytes (at most `max_data`). A call on a worker
    /// that answers nothing at all for `hung_after` and then no ping goes to the next, not after its whole time; on a live worker
    /// it waits its whole time. Err: an answer that is no reply of the protocol, or no worker answered.
    pub async fn call<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_data: usize) -> Result<(Value, Vec<u8>), String> {
        self.call_with(load, body, raw, timeout, MAX_HEADER, max_data).await
    }

    /// `call` with the most JSON its answer may carry (`max_header`): a clip's answer carries its frames in its JSON (video.rs
    /// `MAX_CLIP_REPLY`); PLAN and PIXELS answers a few hundred bytes (`MAX_HEADER`).
    pub async fn call_with<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_header: usize, max_data: usize) -> Result<(Value, Vec<u8>), String> {
        self.call_image(load, body, raw, timeout, max_header, max_data, None).await
    }

    /// As `call`, for a call that carries an image; an image that ended two workers is refused.
    pub async fn call_for<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_data: usize, image: Option<ImageRef<'_>>) -> Result<(Value, Vec<u8>), String> {
        self.call_image(load, body, raw, timeout, MAX_HEADER, max_data, image).await
    }

    /// As `call`, naming the call's image when it has one. A call a worker ended goes to one other worker at
    /// most; when that one ends too the request gets an error that names the image.
    #[allow(clippy::too_many_arguments)]
    pub async fn call_image<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_header: usize, max_data: usize, image: Option<ImageRef<'_>>) -> Result<(Value, Vec<u8>), String> {
        self.call_image_once(load, body, raw, timeout, max_header, max_data, image, false).await
    }

    /// As `call_for`, for a call that asks the origin of a URL image again (a stored plan stands behind it): a worker's answer that the
    /// origin could not be connected to is final, not a reason to ask the other workers, so that an outage costs one attempt an image a turn
    /// whatever the number of workers.
    pub async fn call_for_stored<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_data: usize, image: Option<ImageRef<'_>>) -> Result<(Value, Vec<u8>), String> {
        self.call_image_once(load, body, raw, timeout, MAX_HEADER, max_data, image, true).await
    }

    /// `call_image`; `unreachable_is_final`: a worker's code "unreachable" is the answer, the other workers are not asked.
    #[allow(clippy::too_many_arguments)]
    async fn call_image_once<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_header: usize, max_data: usize, image: Option<ImageRef<'_>>, unreachable_is_final: bool) -> Result<(Value, Vec<u8>), String> {
        if self.addrs.is_empty() {
            return Err("no media worker (--media-addr)".into());
        }
        if let Some(refusal) = match &image {
            Some(img) => self.refusal(img).await,
            None => None,
        } {
            return Err(refusal);
        }
        let body = serde_json::to_vec(body).map_err(|e| e.to_string())?;
        let mut last = String::new();
        let mut unreachable: Option<(Value, Vec<u8>)> = None;
        let mut ended = 0usize;
        // at most CALLS_PER_WORKER calls of a request on each worker: a call waits here, in the front-end, for a slot of an up
        // worker; with workers down the up ones keep their cap (down ones are tried only when no worker is up)
        let mut t0 = Instant::now();
        let mut _retry = None;
        'again: loop {
            let order = loop {
                if !self.one_is_back(timeout).await {
                    return Err(format!("no media worker answered: {}", if last.is_empty() { "every worker ended a call and has not answered a ping yet" } else { last.as_str() }));
                }
                let down = self.down();
                let all = self.order(load);
                let up_any = all.iter().any(|&i| !down[i]);
                let room: Vec<usize> = all.into_iter().filter(|&i| load.on[i].load(std::sync::atomic::Ordering::Relaxed) < CALLS_PER_WORKER && (!down[i] || !up_any)).collect();
                if !room.is_empty() {
                    break room;
                }
                if t0.elapsed() >= timeout {
                    return Err("no media worker had room for this request's call in its time".into());
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            };
            let mut tried = false;
            // a worker that was taken for up and turned out to be down: the call may still go to a live one
            let mut lost = false;
            for i in order {
                if self.is_ended(i) {
                    continue;
                }
                tried = true;
                self.busy[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let busy = Busy(&self.busy[i]);
                load.on[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mine = Busy(&load.on[i]);
                let started = Instant::now();
                let reply = tokio::select! {
                    r = call_one(&self.addrs[i], &body, raw, timeout, max_header, max_data) => r,
                    _ = self.hung(i, started) => {
                        self.mark(i, true);
                        Reply::NoAnswer(format!("it answered nothing for {} s and then no ping", self.hung_after.as_secs_f64()))
                    }
                };
                match &reply {
                    Reply::NoConnect(_) => self.mark(i, true),
                    Reply::Ended(_) => self.end(i),
                    Reply::NoAnswer(_) => {
                        if !self.answered_since(i, started) {
                            self.mark(i, true);
                        }
                    }
                    _ => {
                        if let Some(t) = self.answered.lock().unwrap().get_mut(i) {
                            *t = Some(Instant::now());
                        }
                        self.mark(i, false);
                    }
                }
                match reply {
                    Reply::Answer(h, d) if h.get("code").and_then(Value::as_str) == Some("unreachable") => {
                        if unreachable_is_final {
                            eprintln!("media worker {}: it could not connect to the URL's host", self.addrs[i]);
                            return Ok((h, d));
                        }
                        eprintln!("media worker {}: it could not connect to the URL's host; the call goes to the next", self.addrs[i]);
                        unreachable = Some((h, d));
                    }
                    Reply::Answer(h, d) => return Ok((h, d)),
                    Reply::Final(e) => return Err(e),
                    Reply::Ended(e) => {
                        eprintln!("media worker {}: it ended the call without an answer ({e}); it gets no call until it answers a ping", self.addrs[i]);
                        ended += 1;
                        if ended >= 2 {
                            return Err(match &image {
                                Some(img) => self.refuse(img).await,
                                None => format!("no media worker answered: {e}"),
                            });
                        }
                        last = e;
                        drop((busy, mine));
                        if !self.one_is_back(timeout).await {
                            return Err(format!("no media worker answered: {last}"));
                        }
                        _retry = Some(tokio::time::timeout(timeout, self.retry.lock()).await.map_err(|_| format!("no media worker answered: {last}"))?);
                        if let Some(img) = &image {
                            if let Some(refusal) = self.refusal(img).await {
                                return Err(refusal);
                            }
                        }
                        t0 = Instant::now();
                        continue 'again;
                    }
                    Reply::NoConnect(e) | Reply::NoAnswer(e) => {
                        let down = self.down().get(i).copied().unwrap_or(false);
                        eprintln!("media worker {}: no answer ({e}); the call goes to the next{}", self.addrs[i], if down { format!(", and it is tried last for {} s", self.down_for.as_secs_f64()) } else { " (it answers others: busy, not down)".into() });
                        last = e;
                        lost |= down;
                    }
                }
            }
            if !tried && t0.elapsed() < timeout {
                continue;
            }
            // the workers that had room were all found down while live ones are only at their cap: wait there for room
            if lost && t0.elapsed() < timeout && unreachable.is_none() {
                let down = self.down();
                if self.order(load).into_iter().any(|i| !down[i]) {
                    continue;
                }
            }
            return match unreachable {
                Some(a) => Ok(a),
                None => Err(format!("no media worker answered: {last}")),
            };
        }
    }
}

/// The host (authority, without user information, lower case, port kept) a URL is read from; None for a text that is no URL.
fn host_of(url: &str) -> Option<String> {
    let rest = url.split_once("://")?.1;
    let end = rest.find(|c| matches!(c, '/' | '?' | '#')).unwrap_or(rest.len());
    let authority = &rest[..end];
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    (!host.is_empty()).then(|| host.to_ascii_lowercase())
}

impl Workers {
    /// What is remembered of the URL image `record` read in the same mode (`leased`: under a lease): None for any other record, or an
    /// image not read before.
    fn origin_of(&self, record: &Value, leased: bool) -> Option<Origin> {
        let key = origin_key(record)?;
        let found = self.origins.lock().unwrap().get(&key);
        found.filter(|o| o.leased == leased)
    }

    /// Forgets what is remembered of the URL image `record` (the URL at the detail it names).
    pub fn forget_origin(&self, record: &Value) {
        if let Some(key) = origin_key(record) {
            self.origins.lock().unwrap().forget(&key);
        }
    }

    /// The same while it is still the file `sha`, the one the caller's plan was made from: an entry a later turn stored for another file stays.
    pub fn forget_origin_if(&self, record: &Value, sha: &str) {
        if let Some(key) = origin_key(record) {
            self.origins.lock().unwrap().forget_if(&key, sha);
        }
    }

    /// The stored plan with the hash of the file it was made from: what an answer that says "unchanged", or an origin out of reach, gives.
    fn stored_plan(o: &Origin) -> Planned {
        Planned { url_sha: Some(o.sha.clone()), ..o.planned.clone() }
    }

    /// The host of the URL image `record` has been found out of reach (or answering 500, 502, 503, 504) `error`, for the time `out_for`.
    fn mark_out(&self, record: &Value, error: &str) {
        let Some(host) = record.get("url").and_then(Value::as_str).and_then(host_of) else { return };
        let now = Instant::now();
        let mut out = self.out.lock().unwrap();
        out.retain(|_, v| v.0 > now);
        if out.len() >= MAX_OUT_HOSTS && !out.contains_key(&host) {
            let first = out.iter().min_by_key(|e| (e.1).0).map(|e| e.0.clone());
            if let Some(first) = first {
                out.remove(&first);
            }
        }
        out.insert(host, (now + self.out_for, error.chars().take(300).collect()));
    }

    /// The host of the URL image `record` was reached: it is out of reach no more.
    fn clear_out(&self, record: &Value) {
        if let Some(host) = record.get("url").and_then(Value::as_str).and_then(host_of) {
            self.out.lock().unwrap().remove(&host);
        }
    }

    /// The answer for a stored URL image whose host was found out of reach a moment ago, without a call: its stored plan, or, when its
    /// origin forbids stale, the error said then. None: the host is not known to be out of reach, ask.
    fn short_circuit(&self, record: &Value, stored: Option<&Origin>) -> Option<Result<Planned, String>> {
        let o = stored?;
        let host = record.get("url").and_then(Value::as_str).and_then(host_of)?;
        let (until, error) = self.out.lock().unwrap().get(&host).cloned()?;
        if until <= Instant::now() {
            return None;
        }
        Some(if o.keep == Keep::NoStale { Err(format!("cannot read the image: {error}")) } else { Ok(Workers::stored_plan(o)) })
    }

    /// A worker's reply `h` to a call about the URL image `record`, read against what was remembered of it (`stored`, from `origin_of`,
    /// which the call named). Some(plan): the stored plan stands, because the origin said "unchanged" (a 304, or the same content again;
    /// its current validators are kept, and what it now says of caching: a no-store drops the entry once this turn is served), or could
    /// not give the file (not connected to; silent, cut or out of time; a 500, 502, 503 or 504: RFC 9111 4.3.3, 4.2.4), unless it forbids
    /// stale. None: the reply is read as it is (new content, or any error); an error the origin itself answered (404, 410, any other 4xx)
    /// drops what was stored, so that a later outage does not bring back what the origin last said it no longer has.
    fn settle_origin(&self, record: &Value, stored: Option<&Origin>, h: &Value) -> Result<Option<Planned>, String> {
        let Some(key) = origin_key(record) else { return Ok(None) };
        let ok = h.get("ok").and_then(Value::as_bool) == Some(true);
        if ok && h.get("unchanged").and_then(Value::as_bool) == Some(true) {
            let Some(o) = stored else {
                return Err("image encoder: a media worker said an image is unchanged that it was not asked about".into());
            };
            let (mut etag, mut last_modified, mut keep) = (o.etag.clone(), o.last_modified.clone(), o.keep);
            if let Some(s) = seen_of(h) {
                if s.sha == o.sha {
                    etag = s.etag;
                    last_modified = s.last_modified;
                    keep = s.keep.unwrap_or(keep);
                }
            }
            {
                let mut origins = self.origins.lock().unwrap();
                if keep == Keep::Nothing {
                    origins.forget(&key);
                } else {
                    origins.refresh(&key, &o.sha, etag, last_modified, keep);
                }
            }
            self.clear_out(record);
            return Ok(Some(Workers::stored_plan(o)));
        }
        if !ok {
            let code = h.get("code").and_then(Value::as_str);
            let said = h.get("error").and_then(Value::as_str).unwrap_or("no reason given");
            if matches!(code, Some("unreachable" | "disconnected")) {
                self.mark_out(record, said);
                if let Some(o) = stored {
                    if o.keep == Keep::NoStale {
                        return Ok(None); // the origin forbids stale: the error as it was before any plan was stored
                    }
                    eprintln!("media worker: the origin of an image could not be asked ({said}); the plan stored for it is used");
                    return Ok(Some(Workers::stored_plan(o)));
                }
            } else if stored.is_some() && code.is_none() {
                self.origins.lock().unwrap().forget(&key);
            }
        }
        Ok(None)
    }

    /// Remembers what a read of the URL image `record` came to: what its origin said (`seen`) and the plan made, in the mode `leased`;
    /// or forgets the image when the worker said nothing usable of its origin, or the origin said to keep nothing of it (no-store,
    /// private, Vary: *). A read is a host that was reached.
    fn remember_origin(&self, record: &Value, seen: Option<&Seen>, planned: &Planned, leased: bool) {
        let Some(key) = origin_key(record) else { return };
        self.clear_out(record);
        let mut origins = self.origins.lock().unwrap();
        match seen {
            Some(s) if s.keep != Some(Keep::Nothing) => origins.put(
                key,
                Origin {
                    etag: s.etag.clone(),
                    last_modified: s.last_modified.clone(),
                    keep: s.keep.unwrap_or(Keep::Plan),
                    rules: s.rules,
                    sha: s.sha.clone(),
                    planned: bare(planned),
                    leased,
                },
            ),
            _ => origins.forget(&key),
        }
    }
}

/// What follows a call's JSON: nothing, bytes as they are (a URL image's, fetched at PLAN), or an inline record's base64 decoded as it
/// is written (record `i` of `recs`, `n` bytes; 1 MiB of text at a time, decoded off the runtime's threads when the text is larger:
/// no copy of the image is made, and no runtime thread is held for long).
#[derive(Clone, Copy, Debug)]
pub enum RawPart<'a> {
    None,
    Bytes(&'a [u8]),
    Inline { recs: &'a std::sync::Arc<Vec<Value>>, i: usize, n: usize },
}

/// The base64 text an inline record's bytes are decoded from 1 MiB at a time.
const RAW_PIECE: usize = 1 << 20;

impl RawPart<'_> {
    /// The bytes it writes.
    pub fn len(&self) -> usize {
        match self {
            RawPart::None => 0,
            RawPart::Bytes(b) => b.len(),
            RawPart::Inline { n, .. } => *n,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    async fn write_to(&self, s: &mut TcpStream) -> std::io::Result<()> {
        match self {
            RawPart::None => Ok(()),
            RawPart::Bytes(b) => s.write_all(b).await,
            RawPart::Inline { recs, i, .. } => {
                let (i, len) = (*i, inline_text(&recs[*i]).map_or(0, str::len));
                let (mut at, mut quad) = (0usize, Quad::default());
                while at < len {
                    let end = (at + RAW_PIECE).min(len);
                    let (out, q) = if len <= RAW_PIECE {
                        decode_piece(&recs[i], at, end, quad)?
                    } else {
                        let r = std::sync::Arc::clone(*recs);
                        tokio::task::spawn_blocking(move || decode_piece(&r[i], at, end, quad))
                            .await
                            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))??
                    };
                    quad = q;
                    s.write_all(&out).await?;
                    at = end;
                }
                if quad.n != 0 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not base64"));
                }
                Ok(())
            }
        }
    }
}

/// The base64 text of an inline record (a data URL's after the comma, or a "data" string), whatever its form.
fn inline_text(record: &Value) -> Option<&str> {
    match record.get("url").and_then(Value::as_str) {
        Some(u) if u.starts_with("data:") => u.split_once(',').filter(|(h, _)| h.contains(";base64")).map(|(_, b)| b),
        Some(_) => None,
        None => record.get("data").and_then(Value::as_str),
    }
}

/// The byte count of `t` when the worker would read it the same as its bytes raw: the standard alphabet, white space (line breaks)
/// anywhere and skipped (as Python's base64 does), a multiple of 4 characters without it, "=" only as the last one or two. None:
/// anything else (URL-safe letters, no padding), which goes as its record as before (the worker refuses it).
pub fn canonical_base64_len(t: &str) -> Option<usize> {
    let (mut chars, mut pad) = (0usize, 0usize);
    for &c in t.as_bytes() {
        match c {
            b' ' | b'\t' | b'\r' | b'\n' => {}
            b'=' => {
                pad += 1;
                if pad > 2 {
                    return None;
                }
            }
            _ if pad > 0 => return None,
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' => chars += 1,
            _ => return None,
        }
    }
    let all = chars + pad;
    if all == 0 || all % 4 != 0 {
        return None;
    }
    Some(all / 4 * 3 - pad)
}

/// The characters of a base64 quad cut at a piece's end, carried to the next piece.
#[derive(Clone, Copy, Debug, Default)]
struct Quad {
    q: [u8; 4],
    n: usize,
}

/// The bytes of characters `at..end` of an inline record's base64 (white space skipped), the quad cut at `end` carried on.
fn decode_piece(record: &Value, at: usize, end: usize, quad: Quad) -> std::io::Result<(Vec<u8>, Quad)> {
    let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not base64");
    let t = inline_text(record).ok_or_else(bad)?.as_bytes();
    let mut out = Vec::with_capacity((end - at) / 4 * 3 + 3);
    let q = decode_base64_into(t.get(at..end).ok_or_else(bad)?, quad, &mut out).ok_or_else(bad)?;
    Ok((out, q))
}

/// Decodes base64 `chunk` onto `out`, white space skipped, starting with the carried `quad`; returns the quad cut at its end. None: a
/// character that is not base64.
fn decode_base64_into(chunk: &[u8], mut quad: Quad, out: &mut Vec<u8>) -> Option<Quad> {
    let v = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    for &c in chunk {
        if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        quad.q[quad.n] = c;
        quad.n += 1;
        if quad.n < 4 {
            continue;
        }
        quad.n = 0;
        let q = quad.q;
        let pad = q.iter().filter(|&&c| c == b'=').count();
        let n = (v(q[0])? << 18) | (v(q[1])? << 12) | (if pad >= 2 { 0 } else { v(q[2])? << 6 }) | (if pad >= 1 { 0 } else { v(q[3])? });
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Some(quad)
}

/// An inline record's raw byte count (`canonical_base64_len`; None: it goes as its record), checked off the runtime's threads when its
/// text is larger than a piece (tens of MB scanned on a runtime thread would hold it).
async fn raw_len(recs: &std::sync::Arc<Vec<Value>>, i: usize) -> Option<usize> {
    let t = inline_text(&recs[i])?;
    if t.len() <= RAW_PIECE {
        return canonical_base64_len(t);
    }
    let r = std::sync::Arc::clone(recs);
    tokio::task::spawn_blocking(move || inline_text(&r[i]).and_then(canonical_base64_len)).await.ok().flatten()
}

/// The record a call names for an image whose bytes go raw: `{"raw": n}` with the image's detail, if it has one.
fn raw_record(n: usize, record: &Value) -> Value {
    let mut r = serde_json::json!({"raw": n});
    if let Some(d) = record.get("detail") {
        r["detail"] = d.clone();
    }
    r
}

/// One call on one worker: its JSON, its raw part, then the answer's JSON and bytes (read at once: a URL image's room was taken before
/// its call was sent), all within `timeout`. A connection that ends before the answer is `Ended`; a refusal
/// the worker answered is still read when it closed before it read what was sent.
async fn call_one(addr: &str, body: &[u8], raw: RawPart<'_>, timeout: Duration, max_header: usize, max_data: usize) -> Reply {
    let t0 = Instant::now();
    let mut s = match tokio::time::timeout(CONNECT_TIMEOUT.min(timeout), TcpStream::connect(addr)).await {
        Err(_) => return Reply::NoConnect("the connect timed out".into()),
        Ok(Err(e)) => return Reply::NoConnect(format!("not reachable: {e}")),
        Ok(Ok(s)) => s,
    };
    let timeout = timeout.saturating_sub(t0.elapsed());
    let fut = async {
        let sent: Result<(), String> = async {
            s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| e.to_string())?;
            s.write_all(body).await.map_err(|e| e.to_string())?;
            raw.write_to(&mut s).await.map_err(|e| e.to_string())
        }
        .await;
        match sent {
            Ok(()) => read_reply(&mut s, max_header, max_data).await,
            // a refusing worker may close before it read all that was sent; the answer is still to be read
            Err(e) => match tokio::time::timeout(ANSWER_AFTER_CUT, read_reply(&mut s, max_header, max_data)).await {
                Ok(Ok(answer)) => Ok(answer),
                _ => Err(e),
            },
        }
    };
    match tokio::time::timeout(timeout, fut).await {
        Err(_) => Reply::NoAnswer("no reply in time".into()),
        Ok(Err(e)) => Reply::Ended(e),
        Ok(Ok(Err(e))) => Reply::Final(e),
        Ok(Ok(Ok((h, d)))) => Reply::Answer(h, d),
    }
}

/// A worker's answer: the JSON (at most `max_header` bytes) and the bytes (at most `max_data`).
/// The outer Err: the connection ended or failed; the inner Err: an answer that breaks the protocol.
async fn read_reply(s: &mut TcpStream, max_header: usize, max_data: usize) -> Result<Result<(Value, Vec<u8>), String>, String> {
    let mut n4 = [0u8; 4];
    s.read_exact(&mut n4).await.map_err(|e| e.to_string())?;
    let header_len = u32::from_le_bytes(n4) as usize;
    if header_len > max_header {
        return Ok(Err("image encoder: JSON reply too large".to_string()));
    }
    let mut h = vec![0u8; header_len];
    s.read_exact(&mut h).await.map_err(|e| e.to_string())?;
    let mut n8 = [0u8; 8];
    s.read_exact(&mut n8).await.map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(n8) as usize;
    if n > max_data {
        return Ok(Err("image encoder: reply too large".to_string()));
    }
    let mut data = vec![0u8; n];
    s.read_exact(&mut data).await.map_err(|e| e.to_string())?;
    Ok(serde_json::from_slice::<Value>(&h).map(|h| (h, data)).map_err(|e| format!("image encoder: {e}")))
}

/// Whether the worker at `addr` answers a ping within `wait`.
async fn ping_at(addr: &str, wait: Duration) -> bool {
    matches!(call_one(addr, br#"{"ping":1}"#, RawPart::None, wait, MAX_HEADER, 0).await, Reply::Answer(h, _) if h.get("ok").and_then(Value::as_bool) == Some(true))
}

/// One image as a worker planned it: its span rows, the hash of its bytes (as the worker made it), its grid in patches, its size in
/// bytes and pixels, and for an http(s) image the bytes the worker fetched (PIXELS is given them: nothing is fetched twice, so the
/// image the engine encodes is the image that was planned). A URL image whose origin said "unchanged" (or could not be reached) has the
/// plan made when it was read, with no bytes: its PIXELS call, if the engine asks for one, has the worker read the URL again.
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub rows: u32,
    pub hash: u64,
    pub grid: (u16, u16),
    pub bytes: usize,
    pub width: u64,
    pub height: u64,
    pub url_bytes: Option<Vec<u8>>,
    /// The SHA-256 of the file a stored plan was made from (hex, the plain content hash, not the engine's image key), for a URL image whose
    /// plan came from the store: with no bytes held, its PIXELS call names this and `bytes` as the file it wants. None otherwise.
    pub url_sha: Option<String>,
    /// an inline image's raw byte count, its base64 checked once at PLAN (PIXELS sends it raw the same way); None: not inline raw
    pub raw_len: Option<usize>,
    /// protocol 9: its pixel call's charge (charge.rs, from its header); 0 with no lease
    pub pixel_charge: u64,
    /// The SHA-256 of the image's bytes (an image at detail low: of the bytes and the detail's mark), as the worker made it, and whether it is at
    /// detail low: the image's key for the engine's stored results (protocol 10). None means a worker that did not say.
    pub sha: Option<([u8; 32], bool)>,
}

/// How long a worker that gave no answer is tried last (`Workers`).
pub const WORKER_DOWN_FOR: Duration = Duration::from_secs(10);
/// How long a worker may answer nothing at all, to any call, while a call of it waits, before it is pinged: one
/// that answers the ping is alive (its call waits on), one that does not is hung (the call goes to the next worker, the worker down).
pub const WORKER_HUNG_AFTER: Duration = Duration::from_secs(10);

/// A call names itself first (its JSON's first key): the worker picks the call's lane from its body's first bytes.
#[derive(serde::Serialize)]
struct PlanCall<'a> {
    /// the request's key (`Load`): first, so the worker reads it before the body
    req: u64,
    plan: &'a Value,
    max_side: u64,
    /// the time this call is given (then another worker is asked): the worker drops the call after it
    timeout_ms: u64,
    /// protocol 9: the request's lease and this call's charge (charge.rs; the worker checks it against its own rule)
    #[serde(skip_serializing_if = "Option::is_none")]
    lease: Option<LeaseField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    charge: Option<u64>,
    /// a URL image read before: what its origin said then; the worker asks the origin again with it (`Origin`)
    #[serde(skip_serializing_if = "Option::is_none")]
    revalidate: Option<Revalidate<'a>>,
}

/// What the front-end remembers of a URL image's origin, as a PLAN or fetch-only call names it ("revalidate"): the worker sends
/// If-None-Match from the ETag and If-Modified-Since from the Last-Modified, and answers "unchanged" when the origin says 304 or sends
/// bytes with this SHA-256.
#[derive(serde::Serialize)]
struct Revalidate<'a> {
    sha: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    etag: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_modified: Option<&'a str>,
    /// the plan rules of the worker that made the plan: a worker of other rules (or one that did not say) reads the image plainly
    #[serde(skip_serializing_if = "Option::is_none")]
    rules: Option<u64>,
}

#[derive(serde::Serialize)]
struct PixelsCall<'a> {
    req: u64,
    pixels: &'a Value,
    max_side: u64,
    timeout_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    lease: Option<LeaseField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    charge: Option<u64>,
    /// a URL image whose bytes the front-end does not hold (its stored plan was used): the file the plan was made from
    #[serde(skip_serializing_if = "Option::is_none")]
    want: Option<Want<'a>>,
}

/// The file a PIXELS call for a URL image wants: the content's SHA-256 and size the plan was made from. The worker reads the URL on a
/// download slot (not in the PIXELS lane), within the planned size, and answers code "changed" before decoding anything if the file is
/// another.
#[derive(serde::Serialize)]
struct Want<'a> {
    sha: &'a str,
    bytes: usize,
}

/// A fetch-only call (protocol 9's URL path): the URL's bytes, no decode.
#[derive(serde::Serialize)]
struct FetchCall<'a> {
    req: u64,
    fetch: &'a Value,
    timeout_ms: u64,
    lease: LeaseField,
    charge: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    revalidate: Option<Revalidate<'a>>,
}

/// A call's lease, as the worker reads it: the request's lease id and its W (the most its calls may hold on one worker).
#[derive(serde::Serialize, Clone, Copy)]
pub(crate) struct LeaseField {
    pub(crate) id: u64,
    pub(crate) w: u64,
}

/// The first bytes of an image's file read for its header (a JPEG's markers may come after tens of KiB of metadata).
const HEAD_BYTES: usize = 256 << 10;
/// A test's view of the inline images read past their head: each one's base64 length and whether it was decoded whole. Tests read
/// it only through `deep_reads_of`, by their own image's length, so tests running beside them cannot change what they see.
#[cfg(test)]
static DEEP_READS: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());

/// The deep reads of the inline image whose base64 is `b64_len` characters long: whether each was a whole decode.
#[cfg(test)]
pub(crate) fn deep_reads_of(b64_len: usize) -> Vec<bool> {
    DEEP_READS.lock().unwrap().iter().filter(|&&(n, _)| n == b64_len).map(|&(_, whole)| whole).collect()
}

fn unsupported_header() -> String {
    "cannot read the image: You have uploaded an unsupported image. Please make sure your image is valid and has one of the following formats: webp, png, jpeg, and gif.".into()
}

/// A worker's over_lease answer: the charge it asked for (a charge bug when the front-end's rule and the worker's differ).
fn over_lease(h: &Value) -> Option<u64> {
    (h.get("code").and_then(Value::as_str) == Some("over_lease")).then(|| h.get("charge").and_then(Value::as_u64).unwrap_or(u64::MAX))
}

/// The log line for an over_lease first look: "a charge bug" only if the worker's charge exceeds the claim.
fn first_look_over_lease_line(claim: u64, asked: u64) -> String {
    if asked > claim {
        format!("media worker: a first look over its lease (claimed {claim}, the worker's charge {asked}): a charge bug; asked again")
    } else {
        format!("media worker: a first look found its lease full (claimed {claim}, the worker's charge {asked}); asked again")
    }
}

/// The error for an over_lease pixel call (image `k`, 1-based), worded as `first_look_over_lease_line`.
fn pixel_over_lease_error(k: u32, claim: u64, asked: u64) -> String {
    if asked > claim {
        format!("image {k}: the media worker's charge ({asked} bytes) is over the request's lease (a charge bug)")
    } else {
        format!("image {k}: the request's lease had no room for the media worker's call ({asked} bytes)")
    }
}

/// The PLAN of one image, as a request of its own.
#[cfg(test)]
async fn plan_one(workers: &Workers, record: &Value, side: u64, timeout: Duration) -> Result<Planned, String> {
    let recs = std::sync::Arc::new(vec![record.clone()]);
    plan_for(workers, &workers.load(), &recs, 0, side, timeout, None, None).await
}

/// The PLAN of one image of `load`'s request: its header checked as an image frame's (rows, grid, hash), and its size.
/// An inline image (canonical base64) goes as its bytes raw after the call's JSON (`{"raw": n}`): the worker parses a few bytes of JSON,
/// never tens of MB of base64 under its interpreter's lock; anything else goes as its record.
#[allow(clippy::too_many_arguments)]
async fn plan_for(workers: &Workers, load: &Load, recs: &std::sync::Arc<Vec<Value>>, i: usize, side: u64, timeout: Duration, grow: Option<&ImageHeld>, lease: Option<&crate::lease::Lease>) -> Result<Planned, String> {
    if let Some(l) = lease {
        return plan_leased(workers, load, recs, i, side, timeout, l, grow).await;
    }
    let record = &recs[i];
    let raw_n = raw_len(recs, i).await;
    let owned;
    let (named, raw) = match raw_n {
        Some(n) => {
            owned = raw_record(n, record);
            (&owned, RawPart::Inline { recs, i, n })
        }
        None => (record, RawPart::None),
    };
    // a URL image read before is asked of its origin again, with what the origin said then (unless its host was found out of reach a
    // moment ago: then its stored plan answers, or the error said then)
    let stored = workers.origin_of(record, false);
    if let Some(answer) = workers.short_circuit(record, stored.as_ref()) {
        return answer;
    }
    let call = PlanCall { req: load.id, plan: named, max_side: side, timeout_ms: timeout.as_millis() as u64, lease: None, charge: None, revalidate: stored.as_ref().map(Origin::revalidate) };
    let image = content_of(record).map(|content| ImageRef { n: i + 1, content });
    let called = if stored.is_some() {
        workers.call_for_stored(load, &call, raw, timeout, MAX_IMAGE_BYTES, image).await
    } else {
        workers.call_for(load, &call, raw, timeout, MAX_IMAGE_BYTES, image).await
    };
    let (h, data) = called?;
    if let Some(g) = grow {
        g.add(data.len()); // a URL image's bytes, counted as they came (the request keeps them for its pixels)
    }
    if let Some(p) = workers.settle_origin(record, stored.as_ref(), &h)? {
        return Ok(p);
    }
    if h.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(format!("cannot read the image: {}", h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
    }
    let (rows, hash, grid, _) = image_frame(&h)?;
    let seen = seen_of(&h);
    let i = &h["image"];
    let num = |k: &str| i.get(k).and_then(Value::as_u64).ok_or_else(|| format!("image encoder: no {k} in its plan"));
    let (bytes, width, height) = (num("bytes")? as usize, num("width")?, num("height")?);
    if !data.is_empty() && data.len() != bytes {
        return Err("image encoder: the fetched bytes do not match the plan".into());
    }
    let planned = Planned { rows, hash, grid, bytes, width, height, url_bytes: (!data.is_empty()).then_some(data), url_sha: None, raw_len: raw_n, pixel_charge: 0, sha: sha_of(i) };
    workers.remember_origin(record, seen.as_ref(), &planned, false);
    Ok(planned)
}

/// `plan_for` under the request's lease: an inline image's first look is charged by its header (charge.rs)
/// and W is grown to cover the two largest calls on a worker; a URL image is fetched first, then checked as
/// raw bytes. A worker's over_lease answer grows W to its charge and the call goes once more.
#[allow(clippy::too_many_arguments)]
async fn plan_leased(workers: &Workers, load: &Load, recs: &std::sync::Arc<Vec<Value>>, i: usize, side: u64, timeout: Duration, l: &crate::lease::Lease, grow: Option<&ImageHeld>) -> Result<Planned, String> {
    use crate::charge::{charge_of, fields_of};
    let record = &recs[i];
    let lease = |l: &crate::lease::Lease| Some(LeaseField { id: l.req_id, w: l.w() });
    let mut fetched: Option<Vec<u8>> = None;
    let mut seen: Option<Seen> = None;
    let (fields, raw_n) = if is_url_record(record) {
        // a URL image read before is asked of its origin again, with what the origin said then (unless its host was found out of reach a
        // moment ago: then its stored plan answers, or the error said then, and nothing is reserved for a download)
        let stored = workers.origin_of(record, true);
        if let Some(answer) = workers.short_circuit(record, stored.as_ref()) {
            return answer;
        }
        l.add_f(MAX_IMAGE_BYTES as i64).await?;
        l.need_w(2 * crate::charge::FETCH).await?;
        let call = FetchCall {
            req: load.id,
            fetch: record,
            timeout_ms: timeout.as_millis() as u64,
            lease: LeaseField { id: l.req_id, w: l.w() },
            charge: crate::charge::FETCH,
            revalidate: stored.as_ref().map(Origin::revalidate),
        };
        let image = content_of(record).map(|content| ImageRef { n: i + 1, content });
        let called = if stored.is_some() {
            workers.call_for_stored(load, &call, RawPart::None, timeout, MAX_IMAGE_BYTES, image).await
        } else {
            workers.call_for(load, &call, RawPart::None, timeout, MAX_IMAGE_BYTES, image).await
        };
        let (h, data) = called?;
        l.add_f(data.len() as i64 - MAX_IMAGE_BYTES as i64).await?;
        if let Some(g) = grow {
            g.add(data.len()); // a URL image's bytes, counted as they came
        }
        if let Some(p) = workers.settle_origin(record, stored.as_ref(), &h)? {
            return Ok(p); // unchanged, or its origin out of reach: the plan made before, no new first look
        }
        if h.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!("cannot read the image: {}", h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
        }
        seen = seen_of(&h);
        // the whole download is walked for its header: a JPEG's frame header may follow a large EXIF or ICC segment
        let f = fields_of(&data, data.len() as u64).ok_or_else(unsupported_header)?;
        let n = data.len();
        fetched = Some(data);
        (f, Some(n))
    } else {
        let raw_n = raw_len(recs, i).await;
        let text = inline_text(record).ok_or_else(unsupported_header)?;
        let (size, head) = b64_size_and_head(text, HEAD_BYTES).ok_or_else(unsupported_header)?;
        let fields = match fields_of(&head, size as u64) {
            Some(f) => f,
            // no header in the first bytes (a JPEG's frame header after a large EXIF or ICC segment): the whole image is decoded,
            // at most DeepSeek's 32 MiB an image, off the runtime's threads, before it is refused
            // a JPEG whose frame header follows a large EXIF or ICC segment: its markers walked through the base64, nothing decoded
            // but their headers and nothing held (off the runtime's threads: up to 32 MiB of text scanned); any other format the
            // quick read does not know (BMP, HEIC, TIFF) is refused at once
            None if head.starts_with(&[0xff, 0xd8]) && size <= MAX_IMAGE_BYTES => {
                let recs = recs.clone();
                tokio::task::spawn_blocking(move || {
                    let text = inline_text(&recs[i])?;
                    #[cfg(test)]
                    DEEP_READS.lock().unwrap().push((text.len(), false));
                    fields_of(&jpeg_frame_b64(text)?, size as u64)
                })
                .await
                .ok()
                .flatten()
                .ok_or_else(unsupported_header)?
            }
            None => return Err(unsupported_header()),
        };
        (fields, raw_n)
    };
    // the sides the header claims are checked before anything is charged for them (a GIF header of 65,535 x 65,535 would ask
    // ~17 GB for its first look, past the largest lease); the worker checks the decoded image again
    if fields.width > side || fields.height > side {
        return Err(side_error(side, i, fields.width, fields.height));
    }
    let c = charge_of(&fields);
    let mut claim = c.look;
    // W covers the largest looks that can run at once on a worker (CALLS_PER_WORKER), as they are known
    let at_once = CALLS_PER_WORKER.min(recs.len()).max(1);
    for attempt in 0..2 {
        l.need_looks(i, claim, at_once).await?;
        let _slot = l.look_slot(claim).await;
        let owned;
        let (named, raw) = match (&fetched, raw_n) {
            (Some(b), _) => {
                owned = raw_record(b.len(), record);
                (&owned, RawPart::Bytes(b.as_slice()))
            }
            (None, Some(n)) => {
                owned = raw_record(n, record);
                (&owned, RawPart::Inline { recs, i, n })
            }
            (None, None) => (record, RawPart::None),
        };
        let call = PlanCall { req: load.id, plan: named, max_side: side, timeout_ms: timeout.as_millis() as u64, lease: lease(l), charge: Some(claim), revalidate: None };
        let image = match &fetched {
            Some(b) => Some(Content::Bytes(b.as_slice())),
            None => content_of(record),
        }
        .map(|content| ImageRef { n: i + 1, content });
        let (h, _) = workers.call_for(load, &call, raw, timeout, MAX_IMAGE_BYTES, image).await?;
        if let Some(asked) = over_lease(&h) {
            eprintln!("{}", first_look_over_lease_line(claim, asked));
            if attempt == 0 {
                claim = claim.max(asked);
                continue;
            }
        }
        if h.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!("cannot read the image: {}", h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
        }
        let (rows, hash, grid, _) = image_frame(&h)?;
        let im = &h["image"];
        let num = |k: &str| im.get(k).and_then(Value::as_u64).ok_or_else(|| format!("image encoder: no {k} in its plan"));
        let (bytes, width, height) = (num("bytes")? as usize, num("width")?, num("height")?);
        let url_raw = fetched.is_some();
        let planned = Planned { rows, hash, grid, bytes, width, height, url_bytes: fetched, url_sha: None, raw_len: if url_raw { None } else { raw_n }, pixel_charge: c.pixel, sha: sha_of(im) };
        workers.remember_origin(record, seen.as_ref(), &planned, true);
        return Ok(planned);
    }
    Err("cannot read the image: its charge does not fit its lease (a charge bug)".into())
}

/// DeepSeek's sides limit broken by image `i` (0-based).
fn side_error(side: u64, i: usize, width: u64, height: u64) -> String {
    format!("at most {side} pixels a side{}; image {} is {width} x {height}", if side == MAX_SIDE_MANY { " for a request of 15 or more images" } else { "" }, i + 1)
}

/// The PLAN of every image of a request (records in prompt order), spread over the workers, at most `CALLS_PER_WORKER` x workers calls
/// in flight from this request (each call to the up worker where the request has the fewest: `CALLS_PER_WORKER` a worker while all
/// are up). DeepSeek's limits are checked as the answers come: 8,192 pixels a side (4,096 at 15 or more images; the worker
/// is told which and refuses first), 32 MiB an image, 64 MiB of images a request; then the rows of all the images against `max_rows`,
/// the engine's own cap (CAPS). `held` counts what the request holds for its life: its inline records' text (`record_bytes`) and its
/// URL images' bytes, reserved as admitted until each is fetched (`url_reserve`), then as fetched. The first answer that refuses the
/// request ends it: the calls still in flight are dropped.
pub async fn plan_images(workers: &std::sync::Arc<Workers>, records: &std::sync::Arc<Vec<Value>>, timeout: Duration, max_rows: u64, held: Option<&ImageHeld>) -> Result<Vec<Planned>, String> {
    plan_images_under(workers, records, timeout, max_rows, held, None).await
}

/// `plan_images`, each call under the request's lease when it has one (protocol 9).
pub async fn plan_images_under(workers: &std::sync::Arc<Workers>, records: &std::sync::Arc<Vec<Value>>, timeout: Duration, max_rows: u64, held: Option<&ImageHeld>, lease: Option<&std::sync::Arc<crate::lease::Lease>>) -> Result<Vec<Planned>, String> {
    let n = records.len();
    if n > MAX_IMAGES {
        return Err(format!("at most {MAX_IMAGES} images per request"));
    }
    let side = side_limit(n);
    if let Some(l) = lease {
        l.reaches(workers); // told the lease ended when it drops, whatever becomes of the request
    }
    let sem = std::sync::Arc::new(tokio::sync::Semaphore::new((CALLS_PER_WORKER * workers.len()).max(1)));
    let load = std::sync::Arc::new(workers.load());
    // what the request holds: its inline records' text (as admitted), set before any call; its URL images' bytes are added as each
    // reply's bytes come (`grow`, in the calls), and kept for the request's life (PIXELS sends them back)
    if let Some(h) = held {
        h.set_bytes(records.iter().map(record_bytes).sum());
    }
    let mut set = tokio::task::JoinSet::new();
    for i in 0..n {
        let (w, r, sem, load, grow, lease) = (workers.clone(), records.clone(), sem.clone(), load.clone(), held.cloned(), lease.cloned());
        set.spawn(async move {
            let _p = sem.acquire_owned().await;
            (i, plan_for(&w, &load, &r, i, side, timeout, grow.as_ref(), lease.as_deref()).await)
        });
    }
    let mut out: Vec<Option<Planned>> = vec![None; n];
    let mut total = 0usize;
    while let Some(j) = set.join_next().await {
        let (i, p) = j.map_err(|e| format!("image plan: {e}"))?;
        let p = p?;
        if p.width > side || p.height > side {
            return Err(side_error(side, i, p.width, p.height));
        }
        if p.bytes > MAX_IMAGE_BYTES {
            return Err(format!("at most {} MiB an image; image {} is {} bytes", MAX_IMAGE_BYTES >> 20, i + 1, p.bytes));
        }
        total += p.bytes;
        if total > MAX_REQUEST_IMAGE_BYTES {
            return Err(format!("at most {} MiB of images per request; the images of this request take more than that", MAX_REQUEST_IMAGE_BYTES >> 20));
        }
        out[i] = Some(p);
    }
    let out: Vec<Planned> = out.into_iter().map(|p| p.ok_or("image plan: an image without its plan")).collect::<Result<_, _>>()?;
    let rows: u64 = out.iter().map(|p| p.rows as u64).sum();
    if rows > max_rows {
        return Err(format!("at most {max_rows} image tokens per request (the engine's limit); the images and video frames of this request take {rows}"));
    }
    Ok(out)
}

/// A plan's full SHA-256 (64 hex digits, "sha") and its detail ("low"), as the worker made them
fn sha_of(image: &Value) -> Option<([u8; 32], bool)> {
    let hex = image.get("sha")?.as_str()?;
    if hex.len() != 64 || !hex.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (k, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).ok()?;
    }
    Some((out, image.get("low").and_then(Value::as_bool).unwrap_or(false)))
}

/// The SUBMIT's image part of a pulled request (FLAG_PIXELS | FLAG_PIXELS_PULL): room for the span table (`payload` writes it), then
/// the grids (u16 n_h, u16 n_w each) padded to 8 bytes; no pixels. The hashes carry `ENGINE_ENCODER_KIND`, as `encode_pixels`'s do.
/// `keys` (the connection speaks `VERSION_KEYS`) and every image has its SHA-256: each image's key follows the grids (FLAG_IMAGE_KEYS), 40 bytes:
/// the SHA-256, the detail (u32, 1 at low), a zero u32. The engine keeps the encoder's rows of an image under it, and reads them back for the same image.
pub fn pull_part(planned: &[Planned], keys: bool) -> Encoded {
    let n = planned.len();
    let keyed = keys && !planned.is_empty() && planned.iter().all(|p| p.sha.is_some());
    let grid_at = span_table_len(n);
    let mut data = vec![0u8; grid_at + pad8(4 * n) + if keyed { 40 * n } else { 0 }];
    if keyed {
        let at = grid_at + pad8(4 * n);
        for (i, p) in planned.iter().enumerate() {
            let (sha, low) = p.sha.unwrap_or_default();
            data[at + 40 * i..at + 40 * i + 32].copy_from_slice(&sha);
            data[at + 40 * i + 32..at + 40 * i + 36].copy_from_slice(&(low as u32).to_le_bytes());
        }
    }
    for (i, p) in planned.iter().enumerate() {
        data[grid_at + 4 * i..grid_at + 4 * i + 2].copy_from_slice(&p.grid.0.to_le_bytes());
        data[grid_at + 4 * i + 2..grid_at + 4 * i + 4].copy_from_slice(&p.grid.1.to_le_bytes());
    }
    Encoded {
        rows: planned.iter().map(|p| p.rows).collect(),
        hashes: planned.iter().map(|p| p.hash ^ ENGINE_ENCODER_KIND).collect(),
        data,
        ms: 0.0,
        pixels: true,
        pull: true,
        keys: keyed,
    }
}

/// Standard base64 with padding: a URL image's fetched bytes as a PIXELS call's record (`{"data": ...}`).
pub fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(T[(v >> 18) as usize & 63] as char);
        s.push(T[(v >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(v >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[v as usize & 63] as char } else { '=' });
    }
    s
}

/// A pulled request's images, held for the request's life (its follow-ups' too): the records the client sent, each image's plan, the
/// workers. The engine's PULL for image k makes one PIXELS call (`pixels`) on the least busy worker, with the record, or with the bytes
/// PLAN fetched for an http(s) image; the answer's grid and hash must be the plan's (else the request is cancelled with the reason).
pub struct PulledImages {
    workers: std::sync::Arc<Workers>,
    /// the request's share of the workers (its PIXELS calls' key)
    load: Load,
    /// the records and each image's plan (with a URL image's fetched bytes), held to the request's end (protocol 9:
    /// the engine may read the images again until its DONE; the lease holds F, E and the work areas till then)
    held: std::sync::Arc<HeldImages>,
    side: u64,
    timeout: Duration,
    /// where a PIXELS reply is counted while it is held (None: not counted)
    mem: Option<std::sync::Arc<ImageMemory>>,
    /// protocol 9: the lease the pixel calls name (each charged by its image's header): the request's, then a Loop Repair follow-up's
    lease: std::sync::Mutex<Option<std::sync::Arc<crate::lease::Lease>>>,
}

struct HeldImages {
    records: std::sync::Arc<Vec<Value>>,
    planned: Vec<Planned>,
}

impl PulledImages {
    pub fn new(workers: std::sync::Arc<Workers>, records: std::sync::Arc<Vec<Value>>, planned: Vec<Planned>, timeout: Duration) -> PulledImages {
        let side = side_limit(planned.len());
        let load = workers.load();
        PulledImages { workers, load, held: std::sync::Arc::new(HeldImages { records, planned }), side, timeout, mem: None, lease: std::sync::Mutex::new(None) }
    }

    /// Each PIXELS reply counted in `mem` from its arrival until it is written to the engine's socket.
    pub fn with_memory(mut self, mem: std::sync::Arc<ImageMemory>) -> PulledImages {
        self.mem = Some(mem);
        self
    }

    /// Every pixel call under the request's lease (protocol 9).
    pub fn with_lease(self, lease: std::sync::Arc<crate::lease::Lease>) -> PulledImages {
        *self.lease.lock().unwrap() = Some(lease);
        self
    }

    fn lease(&self) -> Option<std::sync::Arc<crate::lease::Lease>> {
        self.lease.lock().unwrap().clone()
    }

    /// Loop Repair's follow-up runs under its own lease: its pixel calls name it.
    pub fn follow_up_runs_under(&self, lease: std::sync::Arc<crate::lease::Lease>) {
        *self.lease.lock().unwrap() = Some(lease);
    }

    /// The URL images' fetched bytes, and the most the pixel calls of the request take at once on one worker: the engine's pull
    /// window is the pixel bytes of two of the largest images, so the two largest pixel charges together (the lease's final F and W parts).
    pub fn planned_sizes(&self) -> (u64, u64) {
        let h = &self.held;
        let mut c: Vec<u64> = h.planned.iter().map(|p| p.pixel_charge).collect();
        c.sort_unstable_by(|a, b| b.cmp(a));
        (h.planned.iter().map(|p| p.url_bytes.as_ref().map_or(0, Vec::len) as u64).sum(), c.iter().take(2).fold(0u64, |a, &x| a.saturating_add(x)))
    }

    /// Image k's 588 x n_h x n_w bytes from a worker, checked against its plan. A URL image's bytes (fetched at PLAN) go raw after the
    /// call's JSON, as `{"raw": n}` with the image's detail: no base64 copy. A URL image whose stored plan was used has no bytes here:
    /// the call names its URL and the file it wants (`Want`), the worker reads the URL outside its PIXELS lane and checks the file
    /// against the plan before decoding it, and a file that is another is an image that changed while the request ran.
    pub async fn pixels(&self, k: u32) -> Result<crate::engine::PixelBytes, String> {
        let held = self.held.clone();
        let p = held.planned.get(k as usize).ok_or_else(|| format!("the engine asked for image {} of {}", k + 1, held.planned.len()))?;
        let record = &held.records[k as usize];
        let owned;
        let (named, raw) = match (&p.url_bytes, p.raw_len) {
            (Some(b), _) => {
                owned = raw_record(b.len(), record);
                (&owned, RawPart::Bytes(b.as_slice()))
            }
            (None, Some(n)) => {
                owned = raw_record(n, record);
                (&owned, RawPart::Inline { recs: &held.records, i: k as usize, n })
            }
            (None, None) => (record, RawPart::None),
        };
        // a URL image whose stored plan was used: no bytes are held, so the call names the file the plan was made from, which the worker
        // reads from the URL (outside its PIXELS lane) and checks before it decodes anything
        let want = if p.url_bytes.is_none() && is_url_record(record) { p.url_sha.as_deref().map(|sha| Want { sha, bytes: p.bytes }) } else { None };
        let (lease, charge) = match self.lease() {
            Some(l) => {
                l.reaches(&self.workers);
                (Some(LeaseField { id: l.req_id, w: l.w() }), Some(p.pixel_charge))
            }
            None => (None, None),
        };
        let call = PixelsCall { req: self.load.id, pixels: named, max_side: self.side, timeout_ms: self.timeout.as_millis() as u64, lease, charge, want };
        let image = match &p.url_bytes {
            Some(b) => Some(Content::Bytes(b.as_slice())),
            None => content_of(record),
        }
        .map(|content| ImageRef { n: k as usize + 1, content });
        let (h, data) = self.workers.call_for(&self.load, &call, raw, self.timeout, PATCH_BYTES * MAX_PATCHES, image).await?;
        if h.get("code").and_then(Value::as_str) == Some("changed") {
            // the file at the URL is not the one that was planned: the image changed while the request ran (the request's fault, not the
            // worker's), and what is stored of it is no longer true
            match p.url_sha.as_deref() {
                Some(sha) => self.workers.forget_origin_if(record, sha),
                None => self.workers.forget_origin(record),
            }
            return Err(format!("cannot read image {}: the image at its URL changed while the request ran", k + 1));
        }
        if let Some(asked) = over_lease(&h) {
            // after the SUBMIT the lease never grows: a charge bug ends the request at once
            return Err(pixel_over_lease_error(k + 1, p.pixel_charge, asked));
        }
        let held_mem = self.mem.as_ref().map(|m| m.lend(data.len()));
        if h.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!("cannot read image {}: {}", k + 1, h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
        }
        let (rows, hash, grid, bytes) = image_frame(&h)?;
        if (rows, hash, grid) != (p.rows, p.hash, p.grid) {
            return Err(format!("image {}: the media worker's pixels are not of the image it planned (grid or hash differ)", k + 1));
        }
        if data.len() != bytes {
            return Err(format!("image {}: the media worker's pixels do not match the grid", k + 1));
        }
        Ok(crate::engine::PixelBytes { bytes: data, held: held_mem })
    }
}


/// How often the media workers get the front-end's open leases.
pub const LEASES_EVERY: Duration = Duration::from_secs(30);

/// Every worker of `workers` sent the leases open here, `{"leases": [ids]}` (a control call each, answered at once; best effort, off
/// the caller's path): a worker drops a lease record the list left out twice running, with no call of it in flight.
pub fn send_open_leases(workers: &std::sync::Arc<Workers>, ids: &[u64]) {
    let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
    let body = serde_json::json!({ "leases": ids }).to_string().into_bytes();
    for addr in workers.addrs.clone() {
        let body = body.clone();
        rt.spawn(async move {
            let _ = call_one(&addr, &body, RawPart::None, Duration::from_secs(2), MAX_HEADER, 0).await;
        });
    }
}

/// Every worker of `workers` told that lease `id` ended (a control call each, answered at once; best effort, off the caller's path).
pub fn end_lease_on(workers: &std::sync::Arc<Workers>, id: u64) {
    let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
    let body = format!(r#"{{"lease":{id},"end":true}}"#).into_bytes();
    for addr in workers.addrs.clone() {
        let body = body.clone();
        rt.spawn(async move {
            let _ = call_one(&addr, &body, RawPart::None, Duration::from_secs(2), MAX_HEADER, 0).await;
        });
    }
}

impl crate::engine::PixelSource for PulledImages {
    fn pixels(&self, k: u32) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<crate::engine::PixelBytes, String>> + Send + '_>> {
        Box::pin(PulledImages::pixels(self, k))
    }
}

/// The bytes a record holds for its request's life: an inline image's text (a data URL or base64 data); a URL record's are its
/// fetched bytes, counted with its plan.
pub fn record_bytes(record: &Value) -> usize {
    let inline = |v: Option<&Value>| v.and_then(Value::as_str).map_or(0, str::len);
    match record.get("url").and_then(Value::as_str) {
        Some(u) if u.starts_with("data:") => u.len(),
        _ => inline(record.get("data")),
    }
}

/// Whether a record's bytes come from an http(s) URL (fetched by its PLAN, held with the request).
fn is_url_record(record: &Value) -> bool {
    record.get("url").and_then(Value::as_str).is_some_and(|u| u.starts_with("http://") || u.starts_with("https://"))
}

/// What a request's images take from the images' budget when it is admitted: what it holds, its inline records' text. Nothing for its
/// URL images: their bytes take room as they come (`ImageHeld::grow`).
pub fn admission_bytes(records: &[Value]) -> usize {
    records.iter().map(record_bytes).sum()
}

/// An inline record's payload: its data URL's base64 text (after the comma), or its "data" text.
fn inline_payload(record: &Value) -> Option<&str> {
    match record.get("url").and_then(Value::as_str) {
        Some(u) if u.starts_with("data:") => u.split_once(',').filter(|(h, _)| h.contains(";base64")).map(|(_, b)| b),
        _ => record.get("data").and_then(Value::as_str),
    }
}

fn b64_value(c: u8) -> Option<u32> {
    Some(match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' | b'-' => 62,
        b'/' | b'_' => 63,
        _ => return None,
    } as u32)
}

/// A base64 text's bytes one at a time (white space skipped, up to its padding), holding nothing but the bits of the character in hand.
struct B64Bytes<'a> {
    t: &'a [u8],
    i: usize,
    acc: u32,
    nbits: u32,
}

impl<'a> B64Bytes<'a> {
    fn new(t: &'a str) -> Self {
        B64Bytes { t: t.as_bytes(), i: 0, acc: 0, nbits: 0 }
    }

    /// Skips `n` bytes: the whole groups of four characters before the next white space or padding at once (found by one scan
    /// forward, never repeated: the walk is linear in the text), the rest one by one.
    fn skip_bytes(&mut self, mut n: usize) -> Option<()> {
        while n > 0 {
            if self.nbits == 0 && n >= 3 {
                let want = (n / 3) * 4;
                let run = self.t.get(self.i..)?.iter().take(want).take_while(|&&c| b64_value(c).is_some()).count();
                let groups = run / 4;
                if groups > 0 {
                    self.i += groups * 4;
                    n -= groups * 3;
                    continue;
                }
            }
            self.next()?;
            n -= 1;
        }
        Some(())
    }
}

impl Iterator for B64Bytes<'_> {
    type Item = u8;
    fn next(&mut self) -> Option<u8> {
        while self.nbits < 8 {
            let c = *self.t.get(self.i)?;
            self.i += 1;
            if c.is_ascii_whitespace() {
                continue;
            }
            self.acc = (self.acc << 6 | b64_value(c)?) & 0xffff;
            self.nbits += 6;
        }
        self.nbits -= 8;
        Some((self.acc >> self.nbits) as u8)
    }
}

/// A JPEG's start of frame found by walking its markers through its base64 text (the walk of `header_size`), returned as the 12 bytes
/// of a JPEG that holds only that header (SOI, the SOF marker, its length, precision, height, width and components), so `fields_of`
/// reads it as it reads a head. None: no JPEG, or no frame header before the scan or the end.
fn jpeg_frame_b64(text: &str) -> Option<[u8; 12]> {
    let mut b = B64Bytes::new(text);
    if (b.next()?, b.next()?) != (0xff, 0xd8) {
        return None;
    }
    loop {
        if b.next()? != 0xff {
            return None;
        }
        let mut m = b.next()?;
        while m == 0xff {
            m = b.next()?;
        }
        match m {
            0x01 | 0xd0..=0xd8 => continue,
            0xd9 | 0xda => return None,
            0xc0..=0xcf if !matches!(m, 0xc4 | 0xc8 | 0xcc) => {
                let mut f = [0xff, 0xd8, 0xff, m, 0, 0, 0, 0, 0, 0, 0, 0];
                for x in &mut f[4..] {
                    *x = b.next()?;
                }
                return Some(f);
            }
            _ => {
                let len = u16::from_be_bytes([b.next()?, b.next()?]) as usize;
                b.skip_bytes(len.checked_sub(2)?)?;
            }
        }
    }
}

/// The bytes a base64 text decodes to (its alphabet's characters up to the padding, white space skipped), and its first `head` bytes
/// decoded (fewer when the text is shorter). None: a character that is no base64 (the worker then reads it and answers).
fn b64_size_and_head(text: &str, head: usize) -> Option<(usize, Vec<u8>)> {
    let (mut chars, mut acc, mut nbits) = (0usize, 0u32, 0u32);
    let mut out = Vec::with_capacity(head.min(text.len()));
    let mut pad = 0usize;
    for &c in text.as_bytes() {
        if c == b'=' {
            pad += 1;
            if pad > 2 {
                return None;
            }
            continue;
        }
        if pad > 0 && !c.is_ascii_whitespace() {
            return None; // "=" only at the end: a payload with data after it is no base64 (its size would be under-counted)
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        let v = b64_value(c)?;
        chars += 1;
        if out.len() < head {
            acc = acc << 6 | v;
            nbits += 6;
            if nbits >= 8 {
                nbits -= 8;
                out.push((acc >> nbits) as u8);
                acc &= (1 << nbits) - 1;
            }
        }
    }
    Some((chars * 6 / 8, out))
}

/// An image's size in pixels from its file's first bytes, for the four formats DeepSeek takes (told from the content: PNG's IHDR,
/// GIF's screen, WebP's VP8 / VP8L / VP8X header, JPEG's first frame header). None: no such header in these bytes.
pub fn header_size(b: &[u8]) -> Option<(u64, u64)> {
    let be16 = |i: usize| b.get(i..i + 2).map(|x| u16::from_be_bytes([x[0], x[1]]) as u64);
    let le16 = |i: usize| b.get(i..i + 2).map(|x| u16::from_le_bytes([x[0], x[1]]) as u64);
    let le24 = |i: usize| b.get(i..i + 3).map(|x| x[0] as u64 | (x[1] as u64) << 8 | (x[2] as u64) << 16);
    if b.starts_with(b"\x89PNG\r\n\x1a\n") && b.get(12..16) == Some(&b"IHDR"[..]) {
        let w = u32::from_be_bytes(b.get(16..20)?.try_into().ok()?) as u64;
        let h = u32::from_be_bytes(b.get(20..24)?.try_into().ok()?) as u64;
        return Some((w, h));
    }
    if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        return Some((le16(6)?, le16(8)?));
    }
    if b.starts_with(b"RIFF") && b.get(8..12) == Some(&b"WEBP"[..]) {
        return match b.get(12..16)? {
            b"VP8 " if b.get(23..26) == Some(&[0x9du8, 0x01, 0x2a][..]) => Some((le16(26)? & 0x3fff, le16(28)? & 0x3fff)),
            b"VP8L" if b.get(20) == Some(&0x2fu8) => {
                let v = u32::from_le_bytes(b.get(21..25)?.try_into().ok()?);
                Some(((v & 0x3fff) as u64 + 1, ((v >> 14) & 0x3fff) as u64 + 1))
            }
            b"VP8X" => Some((le24(24)? + 1, le24(27)? + 1)),
            _ => None,
        };
    }
    if b.starts_with(&[0xff, 0xd8]) {
        let mut i = 2;
        loop {
            if *b.get(i)? != 0xff {
                return None;
            }
            while *b.get(i)? == 0xff {
                i += 1;
            }
            let m = *b.get(i)?;
            i += 1;
            match m {
                0x01 | 0xd0..=0xd8 => continue,
                0xd9 | 0xda => return None,
                0xc0..=0xcf if !matches!(m, 0xc4 | 0xc8 | 0xcc) => return Some((be16(i + 5)?, be16(i + 3)?)),
                _ => i += be16(i)? as usize,
            }
        }
    }
    None
}

/// How much of an inline image is decoded to find its size: its header (a JPEG's frame header may follow a large EXIF or ICC
/// segment). An image whose size is not in it is checked by the worker.
const HEADER_BYTES: usize = 1 << 20;

/// DeepSeek's limits on what a request's inline images show before any of them is read: 32 MiB an image, 64 MiB of images a request,
/// 8,192 pixels a side (4,096 at 15 or more images) from each header. Checked before a stream opens, so a refusal is the protocol's
/// 400, not an error event in a 200. URL images are checked by their PLAN.
pub fn check_inline(records: &[Value]) -> Result<(), String> {
    let side = side_limit(records.len());
    let mut total = 0usize;
    for (i, r) in records.iter().enumerate() {
        let Some((bytes, head)) = inline_payload(r).and_then(|t| b64_size_and_head(t, HEADER_BYTES)) else { continue };
        if bytes > MAX_IMAGE_BYTES {
            return Err(format!("at most {} MiB an image; image {} is {} bytes", MAX_IMAGE_BYTES >> 20, i + 1, bytes));
        }
        total += bytes;
        if total > MAX_REQUEST_IMAGE_BYTES {
            return Err(format!("at most {} MiB of images per request; the images of this request take more than that", MAX_REQUEST_IMAGE_BYTES >> 20));
        }
        if let Some((w, h)) = header_size(&head) {
            if w > side || h > side {
                return Err(format!("at most {side} pixels a side{}; image {} is {} x {}", if side == MAX_SIDE_MANY { " for a request of 15 or more images" } else { "" }, i + 1, w, h));
            }
        }
    }
    Ok(())
}

/// The prompt's ids with each placeholder expanded into its image's span, and the spans' starts.
pub fn expand(ids: &[u32], rows: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let n = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    if n != rows.len() {
        return Err(format!("the prompt has {n} image placeholders for {} images", rows.len()));
    }
    let extra: usize = rows.iter().map(|&r| r as usize - 1).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut starts = Vec::with_capacity(rows.len());
    let mut k = 0;
    for &t in ids {
        if t == IMAGE_TOKEN_ID {
            starts.push(out.len() as u32);
            out.extend(std::iter::repeat(IMAGE_TOKEN_ID).take(rows[k] as usize));
            k += 1;
        } else {
            out.push(t);
        }
    }
    Ok((out, starts))
}

/// The bytes of the SUBMIT's span table for n images: u32 n, then {u32 start, u32 rows, u64 hash} each.
fn span_table_len(n: usize) -> usize {
    4 + 16 * n
}

/// The prompt with each image's placeholder written once per row of its image, each a special range of its own (so that the prompt
/// encodes to the expanded ids), and where each image's run starts in the result (byte offsets). The images are the special ranges
/// that spell the placeholder; the same spelling typed in a message is plain text and is left as it is.
pub fn expand_text(prompt: &crate::tokenizer::Rendered, rows: &[u32]) -> Result<(crate::tokenizer::Rendered, Vec<usize>), String> {
    let ph = crate::encoding::IMAGE_PLACEHOLDER;
    let text = &prompt.text;
    let n = prompt.ranges.iter().filter(|r| text.get((*r).clone()) == Some(ph)).count();
    if n != rows.len() {
        return Err(format!("the prompt has {n} image placeholders for {} images", rows.len()));
    }
    let mut out = crate::tokenizer::Rendered { text: String::with_capacity(text.len()), ranges: Vec::with_capacity(prompt.ranges.len()) };
    let mut ats = Vec::with_capacity(n);
    let mut last = 0;
    for r in &prompt.ranges {
        out.push_plain(&text[last..r.start]);
        if &text[r.clone()] == ph {
            ats.push(out.text.len());
            for _ in 0..rows[ats.len() - 1] {
                out.push_special(ph);
            }
        } else {
            out.push_special(&text[r.clone()]);
        }
        last = r.end;
    }
    out.push_plain(&text[last..]);
    Ok((out, ats))
}

/// The starts of the image spans in expanded ids: each run of `rows[k]` image ids, in order. An error when
/// the ids hold other image ids than those spans (the engine refuses such a prompt).
pub fn span_starts(ids: &[u32], rows: &[u32]) -> Result<Vec<u32>, String> {
    let mut starts = Vec::with_capacity(rows.len());
    let mut i = 0;
    while i < ids.len() {
        if ids[i] != IMAGE_TOKEN_ID {
            i += 1;
            continue;
        }
        let Some(&r) = rows.get(starts.len()) else { return Err("the prompt has more image ids than images".into()) };
        let end = i + r as usize;
        if end > ids.len() || ids[i..end].iter().any(|&t| t != IMAGE_TOKEN_ID) {
            return Err("an image's ids are cut short".into());
        }
        starts.push(i as u32);
        i = end;
    }
    if starts.len() != rows.len() {
        return Err(format!("the prompt has {} image spans for {} images", starts.len(), rows.len()));
    }
    Ok(starts)
}

/// The SUBMIT's image part (after prompt[]): u32 n, {u32 start, u32 rows, u64 hash} per image, the rows.
/// The rows are already in place in `e.data`; this writes the table in front of them and hands the
/// buffer over, without copying the rows.
pub fn payload(starts: &[u32], e: Encoded) -> Vec<u8> {
    assert_eq!(starts.len(), e.rows.len(), "one span per image");
    let mut v = e.data;
    let table = &mut v[..span_table_len(starts.len())];
    table[..4].copy_from_slice(&(starts.len() as u32).to_le_bytes());
    for i in 0..starts.len() {
        let at = 4 + 16 * i;
        table[at..at + 4].copy_from_slice(&starts[i].to_le_bytes());
        table[at + 4..at + 8].copy_from_slice(&e.rows[i].to_le_bytes());
        table[at + 8..at + 16].copy_from_slice(&e.hashes[i].to_le_bytes());
    }
    v
}

/// The encoder's request, serialised from the image records in place.
#[derive(serde::Serialize)]
struct EncodeRequest<'a> {
    images: &'a [Value],
    max_rows: usize,
}

impl EncodeRequest<'_> {
    /// The request's JSON in a buffer of exactly its size: measured first, so that megabytes of inline
    /// images are not also held in the slack of a buffer grown by doubling.
    fn to_bytes(&self) -> Result<Vec<u8>, String> {
        struct Count(usize);
        impl std::io::Write for Count {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0 += b.len();
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut n = Count(0);
        serde_json::to_writer(&mut n, self).map_err(|e| e.to_string())?;
        let mut v = Vec::with_capacity(n.0);
        serde_json::to_writer(&mut v, self).map_err(|e| e.to_string())?;
        Ok(v)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_over_lease_answer_is_a_charge_bug_only_for_a_real_mismatch() {
        let (claim, more) = (35_670_622u64, 35_670_623u64);
        assert!(first_look_over_lease_line(claim, more).contains("a charge bug"), "a worker's charge over the claim is a charge bug");
        assert!(pixel_over_lease_error(2, claim, more).contains("a charge bug"), "the same for a pixel call");
        for asked in [claim, claim - 1] {
            let line = first_look_over_lease_line(claim, asked);
            assert!(!line.contains("charge bug"), "a worker that asks the claim itself is no charge bug: {line}");
            assert!(line.contains(&claim.to_string()) && line.contains("asked again"), "the line still names the claim and the retry: {line}");
            let e = pixel_over_lease_error(2, claim, asked);
            assert!(!e.contains("charge bug") && e.starts_with("image 2:"), "{e}");
        }
    }

    /// A request over the engine's largest lease is too large (413, DeepSeek's "Request Too Large"), a request error all the same.
    #[test]
    fn a_request_over_the_largest_lease_is_too_large() {
        let e = "at most 1434 MiB of image memory per request (the engine's largest lease); this request's images need 1500 MiB";
        assert!(is_too_large(e) && is_request_error(e), "{e}");
    }

    #[test]
    fn expands_placeholders() {
        let (ids, st) = expand(&[0, 5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID], &[3, 4]).unwrap();
        assert_eq!(ids.len(), 3 + 3 + 4);
        assert_eq!(st, vec![2, 6]);
        assert!(ids[2..5].iter().all(|&t| t == IMAGE_TOKEN_ID) && ids[5] == 6);
        assert!(expand(&[IMAGE_TOKEN_ID], &[3, 3]).is_err());
    }

    /// A stand-in for tools/vision/vision_encoder.py: answers one request with `reply`, then the rows
    /// of its images (zeros) when `send_rows`; otherwise it sends nothing more and keeps the connection
    /// open. Returns its address and, when it is done, the request it was sent.
    pub(crate) async fn fake_encoder(reply: Value, send_rows: bool) -> (String, tokio::task::JoinHandle<Value>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.unwrap();
            let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
            s.read_exact(&mut body).await.unwrap();
            let hdr = reply.to_string().into_bytes();
            s.write_all(&(hdr.len() as u32).to_le_bytes()).await.unwrap();
            s.write_all(&hdr).await.unwrap();
            if send_rows {
                let rows: u64 = reply["images"].as_array().map_or(0, |a| a.iter().map(|i| i["rows"].as_u64().unwrap()).sum());
                let n = rows as usize * IMAGE_DIM * 2;
                s.write_all(&(n as u64).to_le_bytes()).await.unwrap();
                let _ = s.write_all(&row_bytes(n)).await;
            } else {
                // the client must answer from the header alone: nothing else ever comes
                let _ = s.read(&mut [0u8; 1]).await;
            }
            serde_json::from_slice(&body).unwrap()
        });
        (addr, h)
    }

    /// What the stand-in encoder sends as rows: a pattern, so that a test sees where each byte lands.
    fn row_bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    #[tokio::test]
    async fn rows_land_in_the_submit_part_without_a_copy() {
        let rows = [3u32, 5, 4];
        let (addr, _enc) = fake_encoder(reply_with_rows(&rows), true).await;
        let e = encode(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        let n = 12 * IMAGE_DIM * 2;
        assert_eq!(e.data.len(), 4 + 16 * 3 + n, "room for the span table, then the rows");
        let (at, hashes) = (e.data.as_ptr(), e.hashes.clone());
        let part = payload(&[7, 20, 40], e);
        assert_eq!(part.as_ptr(), at, "the same buffer: the rows are not copied");
        // the layout the engine reads (docs/protocol.md): u32 n, {u32 start, u32 rows, u64 hash} each, the rows
        let mut want = 3u32.to_le_bytes().to_vec();
        for (i, (start, r)) in [7u32, 20, 40].iter().zip(rows).enumerate() {
            want.extend_from_slice(&start.to_le_bytes());
            want.extend_from_slice(&r.to_le_bytes());
            want.extend_from_slice(&hashes[i].to_le_bytes());
        }
        want.extend_from_slice(&row_bytes(n));
        assert!(part == want, "span table and rows as before");
        // and the request the encoder gets is the same JSON as before, plus the cap
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        let recs = vec![json!({"url": "data:image/png;base64,QUJD", "detail": "high"})];
        encode(&addr, &recs, T, 123).await.unwrap();
        assert_eq!(enc.await.unwrap(), json!({"images": recs, "max_rows": 123}));
        let bytes = EncodeRequest { images: &recs, max_rows: 123 }.to_bytes().unwrap();
        assert_eq!(bytes, json!({"images": recs, "max_rows": 123}).to_string().into_bytes());
        assert_eq!(bytes.capacity(), bytes.len(), "sized once");
    }

    pub(crate) fn reply_with_rows(rows: &[u32]) -> Value {
        json!({"ok": true, "images": rows.iter().enumerate().map(|(i, r)| json!({"rows": r, "hash": i})).collect::<Vec<_>>()})
    }

    fn records(n: usize) -> Vec<Value> {
        vec![json!({"url": "data:image/png;base64,AAAA"}); n]
    }

    const T: Duration = Duration::from_secs(20);

    #[tokio::test]
    async fn hundred_small_images_pass() {
        // 100 images of 383 rows (768 x 768) are 38,300 rows: under the default cap
        let rows = vec![383u32; 100];
        assert!(rows.iter().sum::<u32>() as usize <= DEFAULT_MAX_IMAGE_ROWS);
        let (h, _) = spans(&reply_with_rows(&rows), 100, DEFAULT_MAX_IMAGE_ROWS).unwrap();
        assert_eq!(h, rows);
        // and end to end with the stand-in encoder (short spans, so the test moves 3 MB rather than 392)
        let (addr, enc) = fake_encoder(reply_with_rows(&[3; 100]), true).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((e.rows.len(), e.data.len()), (100, 4 + 16 * 100 + 300 * IMAGE_DIM * 2));
        let sent = enc.await.unwrap();
        assert_eq!(sent["max_rows"], DEFAULT_MAX_IMAGE_ROWS, "the encoder is told the cap");
        assert_eq!(sent["images"].as_array().unwrap().len(), 100);
    }

    #[tokio::test]
    async fn rows_over_the_cap_are_refused_before_any_row_is_read() {
        // 41 full-size images (994 rows each) are 40,754 rows: over the default cap of 40,000
        let (addr, _enc) = fake_encoder(reply_with_rows(&[994; 41]), false).await;
        let t0 = Instant::now();
        let e = encode(&addr, &records(41), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 40000 image tokens per request (--max-image-rows); the images and video frames of this request take 40754");
        assert!(is_request_error(&e), "answered 400, not 503");
        assert!(t0.elapsed() < Duration::from_secs(5), "refused from the reply's header, without waiting for rows");
        // 40 of them are exactly 39,760: allowed
        assert!(spans(&reply_with_rows(&[994; 40]), 40, DEFAULT_MAX_IMAGE_ROWS).is_ok());
    }

    #[test]
    fn an_image_without_its_hash_is_refused() {
        // with no hash every image would compare as one (hash 0) in the front-end's and the engine's reuse checks
        let no_hash = json!({"ok": true, "images": [{"rows": 3}]});
        assert_eq!(spans(&no_hash, 1, DEFAULT_MAX_IMAGE_ROWS).unwrap_err(), "image encoder: an image without its hash");
        let frame = json!({"image": {"rows": rows_of_grid(1, 1), "grid": [1, 1]}});
        assert_eq!(image_frame(&frame).unwrap_err(), "image encoder: an image without its hash");
        let with_hash = json!({"image": {"rows": rows_of_grid(1, 1), "grid": [1, 1], "hash": 7}});
        assert_eq!(image_frame(&with_hash).unwrap().1, 7);
    }

    #[tokio::test]
    async fn the_cap_is_a_setting() {
        // exactly at the cap passes, one row over does not
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 12).is_ok());
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 11).unwrap_err().starts_with("at most 11 image tokens"));
        // raised, 100 full-size images fit; the engine's frame limit is the ceiling whatever is asked
        assert!(spans(&reply_with_rows(&[994; 100]), 100, MAX_TOTAL_IMAGE_ROWS).is_ok());
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        encode(&addr, &records(1), T, usize::MAX).await.unwrap();
        assert_eq!(enc.await.unwrap()["max_rows"], MAX_TOTAL_IMAGE_ROWS);
        assert!(MAX_TOTAL_IMAGE_ROWS * IMAGE_DIM * 2 + (8 << 20) <= crate::protocol::MAX_FRAME);
    }

    #[tokio::test]
    async fn errors_are_sorted_into_the_requests_and_the_encoders() {
        // an encoder that knows the cap stops early and says so: the request's fault
        let stop = json!({"ok": false, "code": "too_many_rows", "error": "at most 40000 image tokens per request; the first 41 of 100 images already take 40754"});
        let (addr, _enc) = fake_encoder(stop, false).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("at most 40000 image tokens") && is_request_error(&e), "{e}");
        // an unreadable image: the request's fault, as before
        let (addr, _enc) = fake_encoder(json!({"ok": false, "error": "cannot identify image file"}), false).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "cannot read the image: cannot identify image file");
        assert!(is_request_error(&e));
        // more than 100 images never reaches the encoder
        let e = encode("127.0.0.1:1", &records(101), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 100 images per request");
        // a broken or absent encoder is not the request's fault
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3, 3]), true).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(!is_request_error(&e), "{e}");
        let (addr, _enc) = fake_encoder(reply_with_rows(&[2000]), true).await;
        assert!(!is_request_error(&encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err()));
        // no encoder at the address: a refused connection here; a system that answers a closed port by taking the connection and
        // ending it gives the encoder's read or write error instead. Either way the encoder's fault, named as the encoder's.
        let gone = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().to_string();
        let e = encode(&gone, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!((e.starts_with("the image encoder is not reachable") || e.starts_with("image encoder: ")) && !is_request_error(&e), "{e}");
        // an encoder that takes the connection and drops it at once: the same, on every system
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dropper = l.local_addr().unwrap().to_string();
        let _accepts = tokio::spawn(async move {
            while let Ok((c, _)) = l.accept().await {
                drop(c);
            }
        });
        let e = encode(&dropper, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("image encoder: ") && !is_request_error(&e), "{e}");
    }

    #[test]
    fn expands_text_and_finds_spans() {
        let ph = crate::encoding::IMAGE_PLACEHOLDER;
        let mut p = crate::tokenizer::Rendered::plain("a");
        p.push_special(ph);
        p.push_plain(&format!("b{ph}c")); // typed in a message: text, not an image
        p.push_special(ph);
        let (t, at) = expand_text(&p, &[3, 4]).unwrap();
        assert_eq!(t.text, format!("a{}b{ph}c{}", ph.repeat(3), ph.repeat(4)));
        let b = 1 + 3 * ph.len() + 1 + ph.len() + 1;
        assert_eq!(at, vec![1, b]);
        let n = ph.len();
        let want: Vec<_> = (0..3).map(|k| 1 + k * n..1 + (k + 1) * n).chain((0..4).map(|k| b + k * n..b + (k + 1) * n)).collect();
        assert_eq!(t.ranges, want, "one range a row; the typed spelling is none");
        assert!(expand_text(&p, &[3, 3, 3]).is_err(), "the typed spelling is no image");
        assert!(expand_text(&crate::tokenizer::Rendered::plain(ph), &[3]).is_err());
        let ids = [0, 5, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7];
        assert_eq!(span_starts(&ids, &[3, 4]).unwrap(), vec![2, 6]);
        assert!(span_starts(&ids, &[3, 3]).is_err());
        assert!(span_starts(&ids, &[3]).is_err());
        assert!(span_starts(&ids, &[4, 4]).is_err());
    }

    // ------------------------------------------------------------------ pixels (--vision engine)

    /// What a stand-in media worker answers for an image: its padded pixels are `fill` bytes, 588 x n_h x n_w of them.
    #[derive(Clone, Copy)]
    pub(crate) struct Img {
        pub n_h: u16,
        pub n_w: u16,
        pub fill: u8,
        pub hash: u64,
    }

    /// The frames the media worker answers for `imgs`: one per image, `({"ok": true, "image": {rows, hash, grid, ms, bytes}}, its
    /// padded pixels)`, then the end frame `({"ok": true, "images": n}, no bytes)`.
    pub(crate) fn media_frames(imgs: &[Img]) -> Vec<(Value, Vec<u8>)> {
        let mut v: Vec<(Value, Vec<u8>)> = imgs
            .iter()
            .map(|i| {
                let (lh, lw) = ((i.n_h as u64).div_ceil(3), (i.n_w as u64).div_ceil(3));
                let bytes = 588 * i.n_h as usize * i.n_w as usize;
                (json!({"ok": true, "image": {"rows": rows_of_grid(i.n_h as u64, i.n_w as u64), "hash": i.hash, "grid": [i.n_h, i.n_w, lh, lw], "ms": 1.0, "bytes": bytes}}), vec![i.fill; bytes])
            })
            .collect();
        v.push((json!({"ok": true, "images": imgs.len()}), Vec::new()));
        v
    }

    /// A stand-in for tools/vision/media_worker.py: answers one request with `frames`, each as `u32 len, JSON, u64 len, bytes`. After
    /// the frame at index `pause.0` it waits for `pause.1` to be notified (a test looks at the reader meanwhile). After the last frame
    /// it keeps the connection open until the reader goes. Returns its address and the request it was sent.
    pub(crate) async fn fake_media_frames(frames: Vec<(Value, Vec<u8>)>, pause: Option<(usize, std::sync::Arc<tokio::sync::Notify>)>) -> (String, tokio::task::JoinHandle<Value>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.unwrap();
            let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
            s.read_exact(&mut body).await.unwrap();
            for (i, (j, data)) in frames.into_iter().enumerate() {
                let hdr = j.to_string().into_bytes();
                if s.write_all(&(hdr.len() as u32).to_le_bytes()).await.is_err() || s.write_all(&hdr).await.is_err() {
                    break;
                }
                if s.write_all(&(data.len() as u64).to_le_bytes()).await.is_err() || s.write_all(&data).await.is_err() {
                    break;
                }
                if let Some((at, n)) = &pause {
                    if *at == i {
                        n.notified().await;
                    }
                }
            }
            let _ = s.read(&mut [0u8; 1]).await;
            serde_json::from_slice(&body).unwrap()
        });
        (addr, h)
    }

    /// The pixel part as engine/server/tests/pixels_test.cpp's `frame()` lays it out after the prompt, for images in `spans`
    /// order: u32 n, {start, rows, hash} each, the grids (u16 n_h, u16 n_w) padded to 8, each image's bytes padded to 8.
    fn pixel_part(starts: &[u32], imgs: &[Img], salt: u64) -> Vec<u8> {
        let mut p = (imgs.len() as u32).to_le_bytes().to_vec();
        for (s, i) in starts.iter().zip(imgs) {
            p.extend((*s).to_le_bytes());
            p.extend((rows_of_grid(i.n_h as u64, i.n_w as u64) as u32).to_le_bytes());
            p.extend((i.hash ^ salt).to_le_bytes());
        }
        let mut g = Vec::new();
        for i in imgs {
            g.extend(i.n_h.to_le_bytes());
            g.extend(i.n_w.to_le_bytes());
        }
        g.resize(pad8(g.len()), 0);
        p.extend(g);
        for i in imgs {
            let mut px = vec![i.fill; 588 * i.n_h as usize * i.n_w as usize];
            px.resize(pad8(px.len()), 0);
            p.extend(px);
        }
        p
    }

    /// The images of pixels_test's `three` (grids 3 x 3, 39 x 39, 5 x 7; starts 10, 20, 400; hash 0x1111 x i; fill i).
    pub(crate) fn three() -> Vec<Img> {
        vec![Img { n_h: 3, n_w: 3, fill: 1, hash: 0x1111 }, Img { n_h: 39, n_w: 39, fill: 2, hash: 0x2222 }, Img { n_h: 5, n_w: 7, fill: 3, hash: 0x3333 }]
    }

    #[test]
    fn the_grid_rule_is_the_engines() {
        // pixels_test: rows_of({3,3}) == 4, {39,39} == 184, {5,7} == 10, {93,93} == 31 x 32 + 2
        assert_eq!([rows_of_grid(3, 3), rows_of_grid(39, 39), rows_of_grid(5, 7), rows_of_grid(93, 93)], [4, 184, 10, 31 * 32 + 2]);
        // 588 x 35 = 20,580 pads by 4; 588 x 9 pads by 4; 588 x 2 by none (pixels_test)
        assert_eq!([pad8(588 * 35) - 588 * 35, pad8(588 * 9) - 588 * 9, pad8(588 * 2) - 588 * 2], [4, 4, 0]);
    }

    #[tokio::test]
    async fn a_pixel_part_is_the_frame_pixels_test_reads() {
        let imgs = three();
        let (addr, enc) = fake_media_frames(media_frames(&imgs), None).await;
        let recs = vec![json!({"type": "image", "url": "data:image/png;base64,AAAA"}); 3];
        let e = encode_pixels(&addr, &recs, T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert!(e.pixels, "the part says it carries pixels");
        assert_eq!(e.rows, vec![4, 184, 10]);
        let part = payload(&[10, 20, 400], e);
        assert!(part == pixel_part(&[10, 20, 400], &imgs, ENGINE_ENCODER_KIND), "the part equals pixels_test's well-formed layout, byte for byte");
        // the offsets pixels_test checks: grids at 4 + 16 n, the first image at the padded grids' end, the last ends the part
        let data_at = 4 + 16 * 3 + 16;
        assert_eq!(part[data_at], 1);
        assert_eq!(part[data_at + pad8(588 * 9)], 2);
        assert_eq!(part[data_at + pad8(588 * 9) + pad8(588 * 39 * 39)], 3);
        assert_eq!(data_at + pad8(588 * 9) + pad8(588 * 39 * 39) + pad8(588 * 35), part.len());
        // and the worker is asked what the container is asked: the records and the rows cap
        assert_eq!(enc.await.unwrap(), json!({"images": recs, "max_rows": DEFAULT_MAX_IMAGE_ROWS}));
    }

    #[tokio::test]
    async fn the_encoders_kind_is_in_the_hash() {
        let imgs = vec![Img { n_h: 3, n_w: 3, fill: 9, hash: 0xabcd }];
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), None).await;
        let e = encode_pixels(&addr, &[json!({"url": "x"})], T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!(e.hashes, vec![0xabcd ^ ENGINE_ENCODER_KIND]);
        assert_ne!(e.hashes[0], 0xabcd, "the same image under the container's encoder has another hash");
        // the container's hash is sent as the encoder made it
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((e.hashes[0], e.pixels), (0, false));
    }

    #[tokio::test]
    async fn a_grid_that_is_not_its_rows_is_the_workers_fault() {
        let imgs = three();
        let mut frames = media_frames(&imgs);
        frames[1].0["image"]["grid"] = json!([39, 40, 13, 14]);
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "image encoder: the grid does not match its rows");
        assert!(!is_request_error(&e) && !is_too_large(&e), "a 503, not the request's fault");
        // pixels that are not the grid's bytes
        let mut frames = media_frames(&imgs);
        frames[2].1.truncate(10);
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.contains("do not match the grid") && !is_request_error(&e), "{e}");
        // an end frame that counts other than the images sent
        let mut frames = media_frames(&imgs);
        frames[3].0 = json!({"ok": true, "images": 2});
        let (addr, _enc) = fake_media_frames(frames, None).await;
        assert_eq!(encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err(), "image encoder: wrong number of images");
    }

    #[tokio::test]
    async fn an_image_over_the_engines_rows_is_refused_before_its_pixels() {
        // 96 x 96 patches make 1,058 rows: under the span cap of 1,100 and over the 1,024 the engine takes
        let imgs = vec![Img { n_h: 96, n_w: 96, fill: 0, hash: 1 }];
        assert_eq!(rows_of_grid(96, 96), 1058);
        let mut frames = media_frames(&imgs);
        frames[0].1.clear(); // no pixels follow: the frame's JSON alone is refused
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: it takes 1058 rows") && is_request_error(&e) && !is_too_large(&e), "{e}");
    }

    /// An error frame after two image frames: the reply ends there, what came before is dropped (nothing returned, nothing counted),
    /// and the error is the one a worker that answered the error alone would have given.
    #[tokio::test]
    async fn an_error_frame_after_two_images_drops_both() {
        let imgs = three();
        let said = "cannot identify image file";
        let mut frames = media_frames(&imgs[..2]);
        frames.truncate(2);
        frames.push((json!({"ok": false, "error": said}), Vec::new()));
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let b = ImageMemory::new();
        let held = b.hold();
        let e = encode_pixels_counted(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS, MAX_PIXEL_PART, Some(&held)).await.unwrap_err();
        assert_eq!(e, format!("cannot read the image: {said}"));
        assert!(is_request_error(&e) && !is_too_large(&e));
        assert_eq!(b.image_bytes(), 0, "what the two images counted is given back");
        // the worker's own cap: it stops at the image that crosses it, whatever came before
        let mut frames = media_frames(&imgs[..2]);
        frames.truncate(2);
        frames.push((json!({"ok": false, "code": "too_many_rows", "error": "at most 40000 image tokens per request; the first 3 of 3 images already take 40754"}), Vec::new()));
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("at most 40000 image tokens") && is_request_error(&e), "{e}");
    }

    /// A 32 MiB JPEG of APP segments of 64 KiB, its frame header at the end: its bytes and the offset of each segment's end.
    fn deep_jpeg_32m() -> (Vec<u8>, Vec<usize>) {
        let mut j = vec![0xff, 0xd8];
        let mut ends = Vec::new();
        while j.len() < (32 << 20) - (1 << 17) {
            j.extend_from_slice(&[0xff, 0xe2, 0xff, 0xff]);
            j.extend(std::iter::repeat_n(7u8, 0xfffd));
            ends.push(j.len());
        }
        j.extend_from_slice(&[0xff, 0xc0, 0, 17, 8, 0x02, 0xee, 0x03, 0xe8, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        (j, ends)
    }

    /// The walk on its own thread, at most `limit`: its time, or None when it did not end in it (the thread is left to finish).
    fn walk_within(t: String, limit: Duration) -> Option<Duration> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let f = jpeg_frame_b64(&t);
            let _ = tx.send((t0.elapsed(), f));
        });
        let (took, f) = rx.recv_timeout(limit).ok()?;
        assert_eq!(f.map(|f| header_size(&f)), Some(Some((1000, 750))), "the frame header found");
        Some(took)
    }

    /// The walk is linear in the text whatever white space it holds: a 32 MiB JPEG with one line break near the end of every
    /// 64 KiB segment (crafted: a walk that rescans each segment up to its break is quadratic, seconds a segment), and the same
    /// image as MIME writes it, a break every 76 characters. The 5 s limit tells linear from quadratic in any build (the quadratic
    /// walk takes seconds a segment); a release build also holds each walk under 1 s (debug builds and parallel tests vary).
    #[test]
    fn a_jpeg_walk_through_base64_is_linear_whatever_its_white_space() {
        let (j, ends) = deep_jpeg_32m();
        let t = base64(&j);
        let mut crafted = String::with_capacity(t.len() + ends.len());
        let mut from = 0;
        for &e in &ends {
            let at = ((e - 40) / 3) * 4 + 2; // inside a group, 40 bytes before the segment's end
            crafted.push_str(&t[from..at]);
            crafted.push('\n');
            from = at;
        }
        crafted.push_str(&t[from..]);
        let took = walk_within(crafted, Duration::from_secs(5)).expect("a break inside each segment: the walk did not end in 5 s");
        assert!(cfg!(debug_assertions) || took < Duration::from_secs(1), "a break inside each segment: {took:?}");
        let mime: String = t.as_bytes().chunks(76).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\r\n");
        let took = walk_within(mime, Duration::from_secs(5)).expect("MIME lines: the walk did not end in 5 s");
        assert!(cfg!(debug_assertions) || took < Duration::from_secs(1), "MIME lines: {took:?}");
    }

    /// The JPEG walk through base64 finds what the walk over bytes finds, with line breaks anywhere, and nothing for a BMP.
    #[test]
    fn a_jpeg_frame_is_found_through_its_base64() {
        let mut j = vec![0xff, 0xd8];
        for _ in 0..5 {
            j.extend_from_slice(&[0xff, 0xe2, 0xff, 0xff]);
            j.extend(std::iter::repeat_n(7u8, 0xfffd));
        }
        j.extend_from_slice(&[0xff, 0xc2, 0, 17, 8, 0x02, 0xee, 0x03, 0xe8, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        j.extend(std::iter::repeat_n(0u8, 999));
        let t = base64(&j);
        let f = jpeg_frame_b64(&t).expect("found");
        assert_eq!(header_size(&f), Some((1000, 750)));
        assert_eq!(crate::charge::fields_of(&f, j.len() as u64), crate::charge::fields_of(&j, j.len() as u64), "the same fields as from the bytes");
        let broken: String = t.as_bytes().chunks(76).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\r\n");
        assert_eq!(jpeg_frame_b64(&broken), Some(f), "line breaks anywhere");
        let mut bmp = b"BM".to_vec();
        bmp.resize(4096, 0);
        assert_eq!(jpeg_frame_b64(&base64(&bmp)), None);
        assert_eq!(jpeg_frame_b64(&base64(&j[..j.len() / 2])), None, "cut before its frame header");
    }

    /// The pixels are counted as the frames arrive; a request is refused after the frame that crosses it.
    #[tokio::test]
    async fn the_image_memory_is_counted_as_frames_arrive() {
        let imgs = vec![Img { n_h: 39, n_w: 39, fill: 1, hash: 1 }; 3]; // 894,348 bytes each
        let one = pad8(588 * 39 * 39);
        let head = 4 + 16 * 3 + pad8(12);
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), Some((1, gate.clone()))).await;
        let b = ImageMemory::new();
        let held = std::sync::Arc::new(b.hold());
        let (h2, a2) = (held.clone(), addr.clone());
        let task = tokio::spawn(async move { encode_pixels_counted(&a2, &records(3), T, DEFAULT_MAX_IMAGE_ROWS, 400 << 20, Some(&*h2)).await });
        let t0 = Instant::now();
        while b.image_bytes() != head + 2 * one {
            assert!(t0.elapsed() < Duration::from_secs(10), "after two frames the part counts two images, saw {}", b.image_bytes());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!task.is_finished(), "the third frame has not been sent");
        gate.notify_one();
        let e = task.await.unwrap().unwrap();
        assert_eq!(e.data.len(), head + 3 * one);
        assert_eq!(b.image_bytes(), head + 3 * one);
        // a limit of 2 MiB: the first two images (1.7 MiB with the table) pass, the frame that crosses it is refused
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), None).await;
        let e = encode_pixels_counted(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS, 2 << 20, None).await.unwrap_err();
        assert!(e.starts_with("at most 2 MiB of image pixels per request") && is_too_large(&e), "{e}");
        // and one of 1 MiB is crossed by the second frame, not the first
        let (addr, _enc) = fake_media_frames(media_frames(&imgs[..1]), None).await;
        assert!(encode_pixels_counted(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS, 1 << 20, None).await.is_ok());
        let (addr, _enc) = fake_media_frames(media_frames(&imgs[..2]), None).await;
        assert!(encode_pixels_counted(&addr, &records(2), T, DEFAULT_MAX_IMAGE_ROWS, 1 << 20, None).await.unwrap_err().contains("MiB of image pixels"));
        drop(held);
    }

    #[tokio::test]
    async fn a_part_over_the_frame_stage_is_refused_at_the_frame_that_crosses_it() {
        // 93 x 93 patches: 994 rows, 5,085,616 bytes padded; 82 fit the 400 MiB the engine stages a frame in, the 83rd does not
        let part = |n: usize| 4 + 16 * n + pad8(4 * n) + n * pad8(588 * 93 * 93);
        assert!(part(82) <= MAX_PIXEL_PART && part(83) > MAX_PIXEL_PART);
        // the same rule at a cap small enough to send: 4 of them are under 24 MiB, the 5th crosses it
        let imgs = vec![Img { n_h: 93, n_w: 93, fill: 0, hash: 1 }; 10];
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), None).await;
        let e = encode_pixels_counted(&addr, &records(10), T, MAX_TOTAL_IMAGE_ROWS, 24 << 20, None).await.unwrap_err();
        assert!(e.starts_with("at most 24 MiB of image pixels per request") && is_too_large(&e), "{e}");
        // a cap above the stage is the stage
        let (addr, _enc) = fake_media_frames(media_frames(&imgs[..1]), None).await;
        assert!(encode_pixels_counted(&addr, &records(1), T, MAX_TOTAL_IMAGE_ROWS, usize::MAX, None).await.is_ok());
    }

    #[tokio::test]
    async fn the_workers_pixel_limit_is_too_large_not_a_bad_request() {
        let said = "Image size (41000000 pixels) exceeds limit of 40000000 pixels, could be decompression bomb DOS attack.";
        let (addr, _enc) = fake_media_frames(vec![(json!({"ok": false, "error": said}), Vec::new())], None).await;
        let e = encode_pixels(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, format!("cannot read the image: {said}"));
        assert!(is_too_large(&e) && is_request_error(&e));
        assert!(!is_too_large("cannot read the image: cannot identify image file"));
        assert_eq!(encode_pixels("127.0.0.1:1", &records(101), T, 1).await.unwrap_err(), "at most 100 images per request");
    }

    #[test]
    fn the_image_memory_counts_what_each_request_holds() {
        let b = ImageMemory::new();
        let held = b.hold();
        assert_eq!(b.image_bytes(), 0, "a request holds nothing until its images are read");
        held.set_bytes(5_000_000);
        let other = b.hold();
        other.set_bytes(40);
        assert_eq!(b.image_bytes(), 5_000_040);
        held.set_bytes(3_000_000);
        assert_eq!(b.image_bytes(), 3_000_040, "a request holds what it holds now");
        drop(held);
        assert_eq!(b.image_bytes(), 40);
        drop(other);
        assert_eq!(b.image_bytes(), 0);
    }

    // ---------------------------------------------------------------- PLAN and PIXELS (an engine of protocol version 8)

    /// An image the stand-in PLAN/PIXELS worker knows by its record: `{"url": "data:image/png;base64,P<w>x<h>x<bytes>x<tag>"}` (an
    /// http(s) URL of the same form is "fetched": its bytes come back with the plan). Its grid is the reference's for a small image
    /// (39 x 39 patches, 184 rows) unless the tag says otherwise; tag 400 is a broken file.
    fn pimg(w: u64, h: u64, bytes: u64, tag: u64) -> Value {
        json!({"url": format!("data:image/png;base64,P{w}x{h}x{bytes}x{tag}")})
    }
    fn purl(w: u64, h: u64, bytes: u64, tag: u64) -> Value {
        json!({"url": format!("https://example.invalid/P{w}x{h}x{bytes}x{tag}")})
    }
    fn parse_pimg(rec: &Value) -> Option<(u64, u64, u64, u64, bool)> {
        let u = rec.get("url").and_then(Value::as_str)?;
        let http = u.starts_with("https://");
        let t = u.rsplit_once('P')?.1;
        let v: Vec<u64> = t.split('x').map(|x| x.parse().unwrap()).collect();
        Some((v[0], v[1], v[2], v[3], http))
    }

    /// A stand-in worker for PLAN and PIXELS calls, any number of connections; every call it was sent is kept. `dead`: it closes every
    /// connection without an answer (a worker that does not answer). PIXELS of `{"data": ...}` (a URL image's bytes sent back) answers
    /// the grid and hash of the image the bytes say (their text is the record's own).
    pub(crate) async fn fake_worker(dead: bool) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        fake_worker_reach(dead, true).await
    }

    /// `fake_worker`; `reach` false: a worker that cannot reach any http(s) host (its PLAN of a URL image answers code "unreachable").
    pub(crate) async fn fake_worker_reach(dead: bool, reach: bool) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        fake_worker_full(dead, reach, std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)), true).await
    }

    /// `fake_worker_reach` with a ping switch (no ping is answered while `pings` is false) and, when `ends`,
    /// images that end the worker: tag 666 on its PLAN and PIXELS call, tag 667 on its PIXELS call only.
    pub(crate) async fn fake_worker_full(dead: bool, reach: bool, pings: std::sync::Arc<std::sync::atomic::AtomicBool>, ends: bool) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let sent = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sent2 = sent.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = l.accept().await else { return };
                let (sent, pings) = (sent2.clone(), pings.clone());
                tokio::spawn(async move {
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    s.read_exact(&mut body).await.unwrap();
                    let mut req: Value = serde_json::from_slice(&body).unwrap();
                    // a PLAN or PIXELS call's raw part: {"raw": n} in its record, n bytes after the JSON (kept as "_raw", base64, in what was
                    // sent)
                    if let Some(n) = req.get("pixels").or_else(|| req.get("plan")).and_then(|r| r.get("raw")).and_then(Value::as_u64) {
                        let mut raw = vec![0u8; n as usize];
                        s.read_exact(&mut raw).await.unwrap();
                        req["_raw"] = json!(base64(&raw));
                    }
                    sent.lock().unwrap().push(req.clone());
                    if dead {
                        return;
                    }
                    let tag = req.get("plan").or_else(|| req.get("pixels")).and_then(parse_pimg).map(|p| p.3);
                    if ends && (tag == Some(666) || (tag == Some(667) && req.get("pixels").is_some())) {
                        return;
                    }
                    if req.get("ping").is_some() {
                        if !pings.load(std::sync::atomic::Ordering::SeqCst) {
                            return;
                        }
                        // a ping: answered at once, whatever the worker's calls do
                        let h = json!({"ok": true}).to_string().into_bytes();
                        let mut out = (h.len() as u32).to_le_bytes().to_vec();
                        out.extend(h);
                        out.extend(0u64.to_le_bytes());
                        let _ = s.write_all(&out).await;
                        return;
                    }
                    if req.get("plan").and_then(parse_pimg).is_some_and(|p| p.3 == 900) {
                        tokio::time::sleep(Duration::from_secs(3)).await; // tag 900: a slow image (its worker busy, not dead)
                    }
                    let url_call = req.get("plan").and_then(|r| r.get("url")).and_then(Value::as_str).is_some_and(|u| u.starts_with("https://"));
                    let (hdr, data) = if !reach && url_call {
                        (json!({"ok": false, "code": "unreachable", "error": "image url's host could not be reached: [Errno -2] Name or service not known"}), Vec::new())
                    } else {
                        answer_of(&req)
                    };
                    let h = hdr.to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend((data.len() as u64).to_le_bytes());
                    out.extend(data);
                    let _ = s.write_all(&out).await;
                });
            }
        });
        (addr, sent)
    }

    async fn fake_hung_counting() -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let sent = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sent2 = sent.clone();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((mut s, _)) = l.accept().await {
                let mut n4 = [0u8; 4];
                if s.read_exact(&mut n4).await.is_ok() {
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    if s.read_exact(&mut body).await.is_ok() {
                        if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                            sent2.lock().unwrap().push(v);
                        }
                    }
                }
                held.push(s);
            }
        });
        (addr, sent)
    }

    /// A worker that takes every call and never answers (a hung process): the connections stay open.
    async fn fake_hung() -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((s, _)) = l.accept().await {
                held.push(s);
            }
        });
        addr
    }

    /// A stand-in worker that answers the first ping and then nothing at all (its calls and later pings get no answer): a worker that
    /// hangs after it was seen alive.
    async fn fake_hangs_after_one_ping() -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let pings = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((mut s, _)) = l.accept().await {
                let mut n4 = [0u8; 4];
                if s.read_exact(&mut n4).await.is_err() {
                    continue;
                }
                let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                if s.read_exact(&mut body).await.is_err() {
                    continue;
                }
                let ping = serde_json::from_slice::<Value>(&body).ok().is_some_and(|v| v.get("ping").is_some());
                if ping && pings.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    let h = json!({"ok": true}).to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend(0u64.to_le_bytes());
                    let _ = s.write_all(&out).await;
                }
                held.push(s);
            }
        });
        addr
    }

    /// A worker that answered a ping and then stops answering pings is hung: down, whatever it answered before.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_fails_a_ping_after_a_good_one_is_down() {
        let h = fake_hangs_after_one_ping().await;
        let w = std::sync::Arc::new(Workers::new(Some(&h)).with_hung_after(Duration::from_millis(300)));
        assert!(plan_one(&w, &pimg(544, 544, 1000, 1), 8192, Duration::from_secs(5)).await.is_err());
        assert_eq!(w.down(), vec![true], "a worker whose ping failed is down, though an earlier ping was answered");
    }

    /// A stand-in PLAN/PIXELS worker that answers each call after `ms` milliseconds; it counts the most calls it had in flight at once.
    async fn fake_worker_slow(ms: u64) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let (now, most) = (std::sync::Arc::new(AtomicUsize::new(0)), std::sync::Arc::new(AtomicUsize::new(0)));
        let most2 = most.clone();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = l.accept().await {
                let (now, most) = (now.clone(), most2.clone());
                tokio::spawn(async move {
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    s.read_exact(&mut body).await.unwrap();
                    let mut req: Value = serde_json::from_slice(&body).unwrap();
                    if let Some(n) = req.get("pixels").or_else(|| req.get("plan")).and_then(|r| r.get("raw")).and_then(Value::as_u64) {
                        let mut raw = vec![0u8; n as usize];
                        s.read_exact(&mut raw).await.unwrap();
                        req["_raw"] = json!(base64(&raw));
                    }
                    let n = now.fetch_add(1, SeqCst) + 1;
                    most.fetch_max(n, SeqCst);
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                    now.fetch_sub(1, SeqCst);
                    let (hdr, data) = answer_of(&req);
                    let h = hdr.to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend((data.len() as u64).to_le_bytes());
                    out.extend(data);
                    let _ = s.write_all(&out).await;
                });
            }
        });
        (addr, most)
    }

    fn answer_of(req: &Value) -> (Value, Vec<u8>) {
        let (rec, plan) = match (req.get("plan"), req.get("pixels")) {
            (Some(r), _) => (r.clone(), true),
            (_, Some(r)) => (r.clone(), false),
            _ => return (json!({"ok": false, "error": "no call"}), Vec::new()),
        };
        // a URL image's bytes sent back (base64 in the record, or raw after the JSON): their text is the URL's own; an inline image's
        // bytes sent raw: its data URL again
        let rec = match rec.get("data").and_then(Value::as_str).or_else(|| req.get("_raw").and_then(Value::as_str)) {
            Some(d) => match String::from_utf8(b64d(d)).ok().filter(|t| parse_pimg(&json!({"url": t})).is_some()) {
                Some(t) => json!({"url": t}),
                None => json!({"url": format!("data:image/png;base64,{d}")}),
            },
            None => rec,
        };
        let Some((w, h, bytes, tag, http)) = parse_pimg(&rec) else { return (json!({"ok": false, "error": "cannot identify image file"}), Vec::new()) };
        if tag == 400 {
            return (json!({"ok": false, "error": "image file is truncated"}), Vec::new());
        }
        let side = req["max_side"].as_u64().unwrap_or(8192);
        if w > side || h > side {
            return (json!({"ok": false, "error": format!("the image is {w} x {h} pixels; at most {side} pixels a side")}), Vec::new());
        }
        // 401: PIXELS answers another grid than PLAN; 1024: the largest span (42 x 216 patches: 14 x 73 + 2 = 1,024 rows)
        let (nh, nw) = if tag == 401 && !plan { (36u64, 39u64) } else if tag == 1024 { (42, 216) } else { (39u64, 39u64) };
        let rows = rows_of_grid(nh, nw);
        let hash = 0x5000 + tag + if tag == 402 && !plan { 1 } else { 0 }; // 402: PIXELS answers another hash
        if plan {
            let data = if http { rec["url"].as_str().unwrap().as_bytes().to_vec() } else { Vec::new() };
            // the bytes a plan reports are the file's (`bytes` in the record); a fetched URL's are what came, here the URL's own text
            let b = if http { data.len() as u64 } else { bytes };
            (json!({"ok": true, "image": {"rows": rows, "hash": hash, "sha": format!("{hash:064x}"), "grid": [nh, nw, nh.div_ceil(3), nw.div_ceil(3)], "bytes": b, "width": w, "height": h, "ms": 1.0}}), data)
        } else {
            let px = vec![tag as u8; PATCH_BYTES * (nh * nw) as usize];
            (json!({"ok": true, "image": {"rows": rows, "hash": hash, "grid": [nh, nw, nh.div_ceil(3), nw.div_ceil(3)], "bytes": bytes, "ms": 1.0}}), px)
        }
    }

    fn b64d(s: &str) -> Vec<u8> {
        let v = |c: u8| match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            _ => 63,
        } as u32;
        let b: Vec<u8> = s.bytes().filter(|&c| c != b'=').collect();
        let mut out = Vec::new();
        for c in b.chunks(4) {
            let n = c.iter().enumerate().fold(0u32, |a, (i, &x)| a | v(x) << (18 - 6 * i));
            out.push((n >> 16) as u8);
            if c.len() > 2 {
                out.push((n >> 8) as u8);
            }
            if c.len() > 3 {
                out.push(n as u8);
            }
        }
        out
    }

    fn workers(addrs: &[&str]) -> std::sync::Arc<Workers> {
        std::sync::Arc::new(Workers::new(Some(&addrs.join(","))))
    }

    const PT: Duration = Duration::from_secs(10);

    #[test]
    fn base64_is_the_standard_one() {
        for (b, s) in [(&b""[..], ""), (b"f", "Zg=="), (b"fo", "Zm8="), (b"foo", "Zm9v"), (b"foobar", "Zm9vYmFy")] {
            assert_eq!(base64(b), s);
            assert_eq!(b64d(s), b);
        }
    }

    /// DeepSeek's limits at PLAN: 600 images taken and 601 refused; 8,192 pixels a side taken and 8,193 refused; 4,096 for a request of
    /// 15 images (the worker is told, and the front-end checks the answer too); 32 MiB an image and 64 MiB a request; no row cap of ours
    /// (600 images of 1,024 rows pass under the engine's 614,400), the engine's own cap refused over.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn deepseeks_limits_at_plan() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = |v: Vec<Value>| std::sync::Arc::new(v);
        let ok = plan_images(&w, &recs(vec![pimg(544, 544, 1000, 1); 600]), PT, 614_400, None).await.unwrap();
        assert_eq!(ok.len(), 600, "600 images: DeepSeek's limit");
        assert!(plan_images(&w, &recs(vec![pimg(544, 544, 1000, 1); 601]), PT, 614_400, None).await.unwrap_err().starts_with("at most 600 images"));
        assert_eq!(MAX_IMAGES, 600);
        // the sides, alone (the 8,192 rule)
        assert!(plan_images(&w, &recs(vec![pimg(8192, 100, 1000, 1)]), PT, 614_400, None).await.is_ok(), "8,192 a side is taken");
        let e = plan_images(&w, &recs(vec![pimg(8193, 100, 1000, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("at most 8192 pixels a side") && is_request_error(&e) && !is_too_large(&e), "{e}");
        let e = plan_images(&w, &recs(vec![pimg(100, 8193, 1000, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("at most 8192 pixels a side"), "{e}");
        // 15 images: 4,096 a side; 14: 8,192
        let mut v = vec![pimg(544, 544, 1000, 1); 14];
        v.push(pimg(4097, 100, 1000, 1));
        assert!(plan_images(&w, &recs(v.clone()), PT, 614_400, None).await.unwrap_err().contains("at most 4096 pixels a side"));
        v.pop();
        v.push(pimg(4096, 100, 1000, 1));
        assert!(plan_images(&w, &recs(v.clone()), PT, 614_400, None).await.is_ok());
        let mut v = vec![pimg(544, 544, 1000, 1); 13];
        v.push(pimg(8000, 100, 1000, 1));
        assert!(plan_images(&w, &recs(v), PT, 614_400, None).await.is_ok(), "14 images: 8,192 a side");
        assert!(sent.lock().unwrap().iter().any(|r| r["max_side"] == 4096) && sent.lock().unwrap().iter().any(|r| r["max_side"] == 8192), "the worker is told the side");
        // a worker that did not check: the front-end refuses from the plan's size
        assert_eq!(side_limit(15), 4096);
        // bytes: 32 MiB an image, 64 MiB a request
        assert!(plan_images(&w, &recs(vec![pimg(544, 544, 32 << 20, 1)]), PT, 614_400, None).await.is_ok());
        let e = plan_images(&w, &recs(vec![pimg(544, 544, (32 << 20) + 1, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("at most 32 MiB an image") && is_request_error(&e) && !is_too_large(&e), "a 400, as everywhere: {e}");
        assert!(plan_images(&w, &recs(vec![pimg(544, 544, 32 << 20, 1); 2]), PT, 614_400, None).await.is_ok(), "64 MiB exactly");
        let e = plan_images(&w, &recs(vec![pimg(544, 544, 32 << 20, 1), pimg(544, 544, 32 << 20, 2), pimg(544, 544, 1, 3)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("at most 64 MiB of images per request") && is_request_error(&e) && !is_too_large(&e), "a 400: {e}");
        // rows: no cap of ours; the engine's. 600 images of the largest span are 614,400 rows, the engine's default: taken
        let big = plan_images(&w, &recs(vec![pimg(3024, 588, 1000, 1024); 600]), PT, 614_400, None).await.unwrap();
        assert_eq!(big.iter().map(|p| p.rows as u64).sum::<u64>(), 614_400, "600 x 1,024 rows: no row cap of ours refuses them");
        let rows: u64 = ok.iter().map(|p| p.rows as u64).sum();
        assert_eq!(rows, 600 * 184);
        let e = plan_images(&w, &recs(vec![pimg(544, 544, 1000, 1); 600]), PT, rows - 1, None).await.unwrap_err();
        assert!(e.starts_with(&format!("at most {} image tokens per request (the engine's limit)", rows - 1)) && is_request_error(&e), "{e}");
    }

    /// A file the worker cannot read is refused at PLAN (400): the request never reaches the engine.
    #[tokio::test]
    async fn a_broken_file_is_refused_at_plan() {
        let (a, _) = fake_worker(false).await;
        let e = plan_images(&workers(&[&a]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: image file is truncated") && is_request_error(&e), "{e}");
    }

    /// PLAN and PIXELS spread over the workers (the least busy first); a worker that does not answer is skipped and the call goes
    /// to the next; an answer, an error included, is final.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_spread_over_the_workers_and_a_dead_one_is_skipped() {
        let (a, sa) = fake_worker(false).await;
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&a, &b]);
        let p = plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 40]), PT, 614_400, None).await.unwrap();
        let (na, nb) = (sa.lock().unwrap().len(), sb.lock().unwrap().len());
        assert_eq!(na + nb, 40);
        assert!(na > 0 && nb > 0, "both workers took calls: {na} and {nb}");
        assert_eq!(w.in_flight(), vec![0, 0], "every call counted out");
        // a dead worker first in the list: every call still answered, by the other
        let (d, sd) = fake_worker(true).await;
        let w = workers(&[&d, &a]);
        let n0 = sa.lock().unwrap().len();
        let p2 = plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 6]), PT, 614_400, None).await.unwrap();
        assert_eq!(p2.len(), 6);
        assert!(!sd.lock().unwrap().is_empty(), "the dead one was tried");
        assert_eq!(sa.lock().unwrap().len() - n0, 6, "the live one answered every call");
        // an address nobody listens on is skipped too
        let w = workers(&["127.0.0.1:1", &a]);
        assert_eq!(plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]), PT, 614_400, None).await.unwrap().len(), 1);
        // no worker answers: not the request's fault (503)
        let e = plan_images(&workers(&["127.0.0.1:1"]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("no media worker answered") && !is_request_error(&e), "{e}");
        // an error answer is final: the broken file is asked once, not of every worker
        let (c, sc) = fake_worker(false).await;
        let n0 = sc.lock().unwrap().len();
        let w = workers(&[&c, &a]);
        let na0 = sa.lock().unwrap().len();
        assert!(plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.is_err());
        assert_eq!(sc.lock().unwrap().len() - n0 + sa.lock().unwrap().len() - na0, 1, "one call: the answer was final");
        // PIXELS take the same way: a dead worker first, the image still comes
        let src = PulledImages::new(workers(&[&d, &a]), std::sync::Arc::new(vec![pimg(544, 544, 1000, 9)]), vec![Planned { hash: 0x5009, ..p[0].clone() }], PT);
        assert_eq!(src.pixels(0).await.unwrap()[0], 9);
    }

    /// A worker that cannot reach a URL's host (code "unreachable") is no answer: the call goes to the next worker, which fetches it.
    /// When no worker reaches the host the last such answer is the call's: the client's 400. A host's own answer stays final.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_cannot_reach_the_host_passes_the_call_on() {
        let (far, sf) = fake_worker_reach(false, false).await;
        let (near, sn) = fake_worker(false).await;
        let recs = std::sync::Arc::new(vec![purl(600, 400, 0, 8)]);
        let p = plan_images(&workers(&[&far, &near]), &recs, PT, 614_400, None).await.unwrap();
        assert!(p[0].url_bytes.is_some(), "the second worker fetched it");
        assert_eq!((sf.lock().unwrap().len(), sn.lock().unwrap().len()), (1, 1), "asked of the first, then of the second");
        let (far2, _) = fake_worker_reach(false, false).await;
        let e = plan_images(&workers(&[&far, &far2]), &recs, PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: image url's host could not be reached") && is_request_error(&e), "{e}");
        // a final answer of the host (a file that does not decode) is not passed on
        let n0 = sn.lock().unwrap().len();
        let (b, sb) = fake_worker(false).await;
        assert!(plan_images(&workers(&[&b, &near]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.is_err());
        assert_eq!(sb.lock().unwrap().len() + sn.lock().unwrap().len() - n0, 1, "one call: final");
    }

    /// The part a pulled request sends: the spans' room, the grids padded to 8, no pixels; the hashes as the whole path's.
    #[tokio::test]
    async fn the_pulled_part_is_spans_and_grids_only() {
        let (a, _) = fake_worker(false).await;
        let p = plan_images(&workers(&[&a]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 2), pimg(544, 544, 1000, 3)]), PT, 614_400, None).await.unwrap();
        let e = pull_part(&p, false);
        assert!(e.pixels && e.pull);
        assert_eq!(e.data.len(), 4 + 16 * 3 + 16, "the span table's room, three grids padded to 16, nothing more");
        assert_eq!(&e.data[52..64], &[39, 0, 39, 0, 39, 0, 39, 0, 39, 0, 39, 0]);
        assert_eq!(e.hashes, vec![(0x5001) ^ ENGINE_ENCODER_KIND, (0x5002) ^ ENGINE_ENCODER_KIND, (0x5003) ^ ENGINE_ENCODER_KIND]);
        let part = payload(&[10, 300, 600], e);
        assert_eq!(u32::from_le_bytes(part[..4].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(part[4 + 16..4 + 20].try_into().unwrap()), 300);
    }

    /// Protocol 10: each image's key follows the grids; without that version, or when a worker supplied no SHA-256, no key is sent (protocol 9's part).
    #[tokio::test]
    async fn the_pulled_part_names_each_image_by_key_when_the_engine_takes_them() {
        let (a, _) = fake_worker(false).await;
        let p = plan_images(&workers(&[&a]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 2), pimg(544, 544, 1000, 3)]), PT, 614_400, None).await.unwrap();
        assert!(p.iter().all(|x| x.sha.is_some()), "the worker's plan says each image's SHA-256");
        let plain = pull_part(&p, false);
        assert!(!plain.keys && plain.data.len() == 4 + 16 * 3 + 16, "no version 10: no keys");
        let e = pull_part(&p, true);
        assert!(e.keys && e.pull && e.pixels);
        assert_eq!(e.data.len(), 4 + 16 * 3 + 16 + 40 * 3, "the keys, 40 bytes an image, after the grids");
        let at = 4 + 16 * 3 + 16;
        for (i, tag) in [0x5001u64, 0x5002, 0x5003].iter().enumerate() {
            let k = &e.data[at + 40 * i..at + 40 * (i + 1)];
            assert_eq!(&k[..30], &[0u8; 30][..]);
            assert_eq!(&k[30..32], &(*tag as u16).to_be_bytes(), "the SHA-256 whole, as the worker said it");
            assert_eq!(&k[32..40], &[0u8; 8], "original detail, reserved zero");
        }
        let mut q = p.clone();
        q[1].sha = None;
        assert!(!pull_part(&q, true).keys, "one image without its SHA-256: no keys for the request");
        q = p.clone();
        q[2].sha = q[2].sha.map(|(h, _)| (h, true));
        let low = pull_part(&q, true);
        assert_eq!(u32::from_le_bytes(low.data[at + 80 + 32..at + 80 + 36].try_into().unwrap()), 1, "an image at detail low says so");
    }

    /// PIXELS: each image from a worker, checked against its plan (grid and hash); a URL image's bytes are the ones PLAN fetched, sent
    /// back as the record (no second fetch); a worker whose pixels are of another grid or hash is refused.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pixels_are_the_planned_images() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 7), purl(600, 400, 0, 8), pimg(544, 544, 1000, 401), pimg(544, 544, 1000, 402)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        assert!(p[0].url_bytes.is_none() && p[1].url_bytes.as_deref() == Some(&b"https://example.invalid/P600x400x0x8"[..]), "a URL image's bytes come back with its plan");
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT);
        let b0 = src.pixels(0).await.unwrap();
        assert_eq!((b0.len(), b0[0]), (588 * 39 * 39, 7));
        let n0 = sent.lock().unwrap().len();
        let b1 = src.pixels(1).await.unwrap();
        assert_eq!(b1[0], 8);
        let call = sent.lock().unwrap()[n0].clone();
        assert!(call["_raw"].is_string() && call["pixels"].get("url").is_none(), "the fetched bytes go back, not the URL: {call}");
        assert!(src.pixels(2).await.unwrap_err().contains("not of the image it planned"), "another grid");
        assert!(src.pixels(3).await.unwrap_err().contains("not of the image it planned"), "another hash");
        assert!(src.pixels(4).await.unwrap_err().contains("asked for image 5 of 4"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_gave_no_answer_is_tried_last_while_it_is_down() {
        let (d, sd) = fake_hung_counting().await;
        let (a, sa) = fake_worker(false).await;
        let one = || std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]);
        let quiet = Duration::from_millis(300);
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{d},{a}"))).with_hung_after(quiet));
        for _ in 0..5 {
            plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        }
        assert_eq!(sa.lock().unwrap().len(), 5);
        let nd = calls_of(&sd, "plan", None);
        assert_eq!(nd, 1, "tried first once, then last while it is down: {nd} calls reached it");
        assert_eq!(Workers::new(Some("127.0.0.1:1")).down_for(), Duration::from_secs(10));
        // after its time down, its next call tries it first again
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{d},{a}"))).with_down_for(Duration::from_millis(300)).with_hung_after(quiet));
        plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        let n = calls_of(&sd, "plan", None);
        plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        assert_eq!(calls_of(&sd, "plan", None), n, "down: not tried first");
        tokio::time::sleep(Duration::from_millis(400)).await;
        plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        assert_eq!(calls_of(&sd, "plan", None), n + 1, "its first call after its time down is a probe");
    }

    fn calls_of(s: &std::sync::Arc<std::sync::Mutex<Vec<Value>>>, kind: &str, tag: Option<u64>) -> usize {
        s.lock().unwrap().iter().filter(|c| c.get(kind).is_some_and(|r| tag.is_none_or(|t| parse_pimg(r).is_some_and(|p| p.3 == t)))).count()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_image_that_ends_a_worker_goes_to_one_other_worker_only() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = workers(&addrs.iter().map(String::as_str).collect::<Vec<_>>());
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 666)]);
        let e = plan_images(&w, &recs, PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read image 2") && e.contains("ended two media workers"), "{e}");
        assert!(is_request_error(&e), "the image's fault, not the workers': {e}");
        let reached: usize = sent.iter().map(|s| calls_of(s, "plan", Some(666))).sum();
        assert_eq!(reached, 2, "the image reached {reached} workers: one, and one other");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_image_that_ended_two_workers_is_refused_again_without_a_call() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = workers(&addrs.iter().map(String::as_str).collect::<Vec<_>>());
        let bad = std::sync::Arc::new(vec![pimg(544, 544, 1000, 666)]);
        let first = plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err();
        let asked = |sent: &[std::sync::Arc<std::sync::Mutex<Vec<Value>>>]| sent.iter().map(|s| calls_of(s, "plan", Some(666))).sum::<usize>();
        assert_eq!(asked(&sent), 2);
        let again = plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err();
        assert_eq!(again, first, "the same error");
        assert_eq!(asked(&sent), 2, "no call for a refused image");
        let t0 = Instant::now();
        let ok = loop {
            match plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]), PT, 614_400, None).await {
                Ok(p) => break p,
                Err(e) => assert!(t0.elapsed() < Duration::from_secs(5), "never served again: {e}"),
            }
        };
        assert_eq!(ok.len(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_ended_gets_no_call_until_it_answers_a_ping() {
        let pings = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (d, sd) = fake_worker_full(false, true, pings.clone(), true).await;
        let (a, _) = fake_worker_full(false, true, std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)), false).await;
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{d},{a}"))).with_down_for(Duration::from_millis(200)));
        let one = |tag| std::sync::Arc::new(vec![pimg(544, 544, 1000, tag)]);
        plan_images(&w, &one(666), PT, 614_400, None).await.unwrap();
        assert_eq!(calls_of(&sd, "plan", None), 1);
        tokio::time::sleep(Duration::from_millis(400)).await;
        for _ in 0..4 {
            plan_images(&w, &one(1), PT, 614_400, None).await.unwrap();
        }
        assert_eq!(calls_of(&sd, "plan", None), 1, "a worker that ended and answers no ping was sent a call");
        assert_eq!(w.down()[0], true, "it counts as down");
        pings.store(true, std::sync::atomic::Ordering::SeqCst);
        let t0 = Instant::now();
        while calls_of(&sd, "plan", None) < 2 {
            assert!(t0.elapsed() < Duration::from_secs(5), "never given a call again");
            plan_images(&w, &one(1), PT, 614_400, None).await.unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// A stand-in worker that dies as a process does: the PLAN of tag 666 ends it with every call in flight.
    async fn fake_worker_that_dies_whole() -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let (die, _) = tokio::sync::broadcast::channel::<()>(8);
        tokio::spawn(async move {
            while let Ok((mut s, _)) = l.accept().await {
                let (die, mut dead) = (die.clone(), die.subscribe());
                tokio::spawn(async move {
                    let serve = async {
                        let mut n4 = [0u8; 4];
                        s.read_exact(&mut n4).await.ok()?;
                        let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                        s.read_exact(&mut body).await.ok()?;
                        let req: Value = serde_json::from_slice(&body).ok()?;
                        let mut raw = vec![0u8; req.get("plan").and_then(|r| r.get("raw")).and_then(Value::as_u64).unwrap_or(0) as usize];
                        s.read_exact(&mut raw).await.ok()?;
                        let (h, d) = if req.get("ping").is_some() {
                            (json!({"ok": true}), Vec::new())
                        } else {
                            match req.get("plan").and_then(parse_pimg).map(|p| p.3) {
                                Some(666) => {
                                    tokio::time::sleep(Duration::from_millis(50)).await;
                                    let _ = die.send(());
                                    return None;
                                }
                                Some(950..=959) => tokio::time::sleep(Duration::from_millis(400)).await,
                                _ => {}
                            }
                            answer_of(&req)
                        };
                        let h = h.to_string().into_bytes();
                        let mut out = (h.len() as u32).to_le_bytes().to_vec();
                        out.extend(h);
                        out.extend((d.len() as u64).to_le_bytes());
                        out.extend(d);
                        s.write_all(&out).await.ok()
                    };
                    tokio::select! { _ = serve => {}, _ = dead.recv() => {} }
                });
            }
        });
        addr
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_image_beside_the_one_that_ends_workers_is_served_not_refused() {
        let (a, b) = (fake_worker_that_dies_whole().await, fake_worker_that_dies_whole().await);
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{a},{b}"))).with_ping_every(Duration::from_millis(50)));
        let one = |tag| std::sync::Arc::new(vec![pimg(544, 544, 1000, tag)]);
        let good: Vec<_> = (951..=954)
            .map(|tag| {
                let (w, r) = (w.clone(), one(tag));
                tokio::spawn(async move { plan_images(&w, &r, PT, 614_400, None).await.map(|p| p.len()) })
            })
            .collect();
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(w.in_flight(), vec![2, 2], "the premise: the bad image comes while both workers read others' images");
        let e = plan_images(&w, &one(666), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("ended two media workers"), "{e}");
        for (g, tag) in good.into_iter().zip(951..) {
            assert_eq!(g.await.unwrap(), Ok(1), "image {tag} only shared a worker with the bad one");
        }
        assert_eq!(w.refused.lock().unwrap().0.len(), 1, "the bad image alone is refused");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pixel_call_that_ends_two_workers_names_the_image() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = workers(&addrs.iter().map(String::as_str).collect::<Vec<_>>());
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 667)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT);
        let e = src.pixels(1).await.unwrap_err();
        assert!(e.starts_with("cannot read image 2") && e.contains("ended two media workers"), "{e}");
        let asked = |sent: &[std::sync::Arc<std::sync::Mutex<Vec<Value>>>]| sent.iter().map(|s| calls_of(s, "pixels", Some(667))).sum::<usize>();
        assert_eq!(asked(&sent), 2, "one worker and one other");
        assert_eq!(src.pixels(1).await.unwrap_err(), e, "the same error again");
        assert_eq!(asked(&sent), 2, "no call for a refused image");
        assert!(src.pixels(0).await.is_ok(), "the other image of the request is served");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_timeout_and_an_answered_refusal_are_not_poison_signs() {
        let (a, sa) = fake_worker(false).await;
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&a, &b]);
        // tag 900 takes 3 s, the call gets 0.6 s
        let slow = std::sync::Arc::new(vec![pimg(544, 544, 1000, 900)]);
        let e = plan_images(&w, &slow, Duration::from_millis(600), 614_400, None).await.unwrap_err();
        assert!(!e.contains("ended"), "{e}");
        let reached = |s: &std::sync::Arc<std::sync::Mutex<Vec<Value>>>| calls_of(s, "plan", Some(900));
        let n = reached(&sa) + reached(&sb);
        assert_eq!(plan_images(&w, &slow, PT, 614_400, None).await.unwrap().len(), 1);
        assert!(reached(&sa) + reached(&sb) > n, "the image was refused without a call");
        let n0 = calls_of(&sa, "plan", Some(400)) + calls_of(&sb, "plan", Some(400));
        for _ in 0..3 {
            let e = plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.unwrap_err();
            assert!(e.starts_with("cannot read the image:") && !e.contains("ended"), "{e}");
        }
        assert_eq!(calls_of(&sa, "plan", Some(400)) + calls_of(&sb, "plan", Some(400)) - n0, 3, "each asked once: nothing was refused for it");
    }

    /// The one worker with room for a call is gone (its connect fails and it was not yet marked down) while the live workers are only at
    /// their cap: the call waits for a live worker's room; it is not answered with an error.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_call_waits_for_a_live_worker_when_the_only_one_with_room_is_gone() {
        use std::sync::atomic::Ordering::Relaxed;
        let gone = {
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            l.local_addr().unwrap().to_string()
        };
        let (live, _) = fake_worker(false).await;
        let w = workers(&[&gone, &live]);
        let load = std::sync::Arc::new(w.load());
        // the premise: the request has the live worker at its cap, so only the gone worker has room
        load.on[1].fetch_add(CALLS_PER_WORKER, Relaxed);
        let call = {
            let (w, load) = (w.clone(), load.clone());
            tokio::spawn(async move { w.call(&load, &json!({"ping": true}), RawPart::None, PT, MAX_HEADER).await })
        };
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!call.is_finished(), "the call waits for room on the live worker");
        load.on[1].fetch_sub(CALLS_PER_WORKER, Relaxed);
        let answer = call.await.unwrap();
        assert!(answer.is_ok(), "the live worker answers once it has room: {answer:?}");
    }

    #[test]
    fn the_refused_list_is_bounded_and_forgets_what_ran_out() {
        let key = |k: u32| {
            let mut b = [0u8; 16];
            b[..4].copy_from_slice(&k.to_le_bytes());
            b
        };
        let (mut r, now) = (Refused::default(), Instant::now());
        for k in 0..(MAX_REFUSED + 50) as u32 {
            r.add(key(k), now + Duration::from_secs(600 + k as u64), now);
        }
        assert_eq!(r.0.len(), MAX_REFUSED);
        assert!(!r.has(&key(0), now), "the one that ran out first went");
        assert!(r.has(&key(MAX_REFUSED as u32 + 49), now), "the newest stays");
        assert!(!r.has(&key(MAX_REFUSED as u32 + 49), now + Duration::from_secs(10_000)), "past its time it is not refused");
        assert!(r.0.is_empty(), "what ran out is dropped");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_refused_image_is_taken_again_after_its_time() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = std::sync::Arc::new(Workers::new(Some(&addrs.join(","))).with_refused_for(Duration::from_millis(600)).with_ping_every(Duration::from_millis(50)));
        let bad = std::sync::Arc::new(vec![pimg(544, 544, 1000, 666)]);
        let asked = |sent: &[std::sync::Arc<std::sync::Mutex<Vec<Value>>>]| sent.iter().map(|s| calls_of(s, "plan", Some(666))).sum::<usize>();
        let first = plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err();
        assert!(first.contains("refused for 0 s"), "{first}");
        assert_eq!(plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err(), first);
        assert_eq!(asked(&sent), 2);
        tokio::time::sleep(Duration::from_millis(800)).await;
        let _ = plan_images(&w, &bad, PT, 614_400, None).await;
        assert!(asked(&sent) > 2, "after its time the image went to the workers again ({} calls)", asked(&sent));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_refusal_the_worker_answered_before_it_read_the_bytes_is_the_answer() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let refuser = l.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = l.accept().await {
                tokio::spawn(async move {
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    if s.read_exact(&mut body).await.is_err() {
                        return;
                    }
                    let h = json!({"ok": false, "error": "image larger than 33554432 bytes"}).to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend(0u64.to_le_bytes());
                    let _ = s.write_all(&out).await;
                    // closes with the raw part unread, once the answer has arrived
                    tokio::time::sleep(Duration::from_millis(200)).await;
                });
            }
        });
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&refuser, &b]);
        // a 12 MiB inline image: its bytes go raw after the JSON, more than a socket buffer holds
        let big = json!({"url": format!("data:image/png;base64,{}", "A".repeat(12 << 20))});
        let e = plan_images(&w, &std::sync::Arc::new(vec![big]), PT, 614_400, None).await.unwrap_err();
        assert_eq!(e, "cannot read the image: image larger than 33554432 bytes");
        assert_eq!(calls_of(&sb, "plan", None), 0, "the refusal was answered: no other worker was asked");
        assert_eq!(w.down(), vec![false, false], "a worker that answered is not ended");
    }

    /// PIXELS of a URL image: the bytes PLAN fetched go raw after the call's JSON (`{"raw": n}` in its record), never as a base64 copy.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pixels_send_a_url_images_bytes_raw_after_the_json() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![purl(600, 400, 0, 8)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT);
        let n0 = sent.lock().unwrap().len();
        assert_eq!(src.pixels(0).await.unwrap()[0], 8);
        let call = sent.lock().unwrap()[n0].clone();
        let url = b"https://example.invalid/P600x400x0x8";
        assert_eq!(call["pixels"]["raw"], json!(url.len()), "the bytes' count in the record: {call}");
        assert!(call["pixels"].get("data").is_none(), "no base64 copy of the bytes: {call}");
        assert_eq!(call["_raw"], json!(base64(url)), "the bytes themselves after the JSON");
    }

    /// What a pulled request holds is counted (the front-end's image count): its inline records' text, its URL images' fetched bytes, and each
    /// PIXELS reply while it is held on its way to the engine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pulled_request_counts_what_it_holds() {
        let (a, _) = fake_worker(false).await;
        let w = workers(&[&a]);
        let inline = pimg(544, 544, 1000, 1);
        let text = inline["url"].as_str().unwrap().len();
        let fetched = b"https://example.invalid/P600x400x0x8".len();
        let recs = std::sync::Arc::new(vec![inline, purl(600, 400, 0, 8)]);
        let mem = ImageMemory::new();
        let held = mem.hold();
        let p = plan_images(&w, &recs, PT, 614_400, Some(&held)).await.unwrap();
        assert_eq!(held.bytes(), text + fetched, "the inline record's text and the URL image's fetched bytes");
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT).with_memory(mem.clone());
        let b = src.pixels(0).await.unwrap();
        assert_eq!(mem.image_bytes(), text + fetched + b.len(), "a PIXELS reply counts while it is held");
        drop(b);
        assert_eq!(mem.image_bytes(), text + fetched);
    }

    /// Each call tells the worker the time it is given (then the front-end asks another worker): the worker drops it after that.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_carry_the_time_the_front_end_gives_them() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        PulledImages::new(w.clone(), recs, p, Duration::from_secs(7)).pixels(0).await.unwrap();
        let s = sent.lock().unwrap().clone();
        assert_eq!(s[0]["timeout_ms"], json!(PT.as_millis() as u64), "PLAN: {}", s[0]);
        assert_eq!(s[1]["timeout_ms"], json!(7000), "PIXELS: {}", s[1]);
    }

    /// The images a request may carry: the whole frame's 100 without the engine's CAPS; with them, the engine's own number, never past
    /// DeepSeek's 600.
    #[test]
    fn the_image_limit_is_the_engines_caps_up_to_deepseeks() {
        use crate::protocol::Caps;
        assert_eq!(image_limit(None), MAX_FRAME_IMAGES);
        assert_eq!(image_limit(Some(Caps { max_images: 600, max_image_rows: 614_400, ..Caps::default() })), 600);
        assert_eq!(image_limit(Some(Caps { max_images: 300, max_image_rows: 614_400, ..Caps::default() })), 300, "the engine's own lower limit");
        assert_eq!(image_limit(Some(Caps { max_images: 1000, max_image_rows: 614_400, ..Caps::default() })), 600, "never past DeepSeek's");
    }

    /// An inline image's size in pixels from its first bytes, for each of the four formats; its byte count from its base64 text.
    #[test]
    fn inline_images_are_measured_from_their_bytes() {
        let png = |w: u32, h: u32| {
            let mut v = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
            v.extend(w.to_be_bytes());
            v.extend(h.to_be_bytes());
            v.extend([8, 2, 0, 0, 0]);
            v
        };
        assert_eq!(header_size(&png(8193, 10)), Some((8193, 10)));
        let mut gif = b"GIF89a".to_vec();
        gif.extend(300u16.to_le_bytes());
        gif.extend(200u16.to_le_bytes());
        assert_eq!(header_size(&gif), Some((300, 200)));
        let riff = |kind: &[u8], body: &[u8]| [&b"RIFF\0\0\0\0WEBP"[..], kind, &[0u8; 4][..], body].concat();
        let mut x = vec![0u8; 4]; // VP8X: flags and reserved, then the canvas's width and height less one, 24 bits each
        x.extend(&4999u32.to_le_bytes()[..3]);
        x.extend(&2u32.to_le_bytes()[..3]);
        assert_eq!(header_size(&riff(b"VP8X", &x)), Some((5000, 3)));
        let l = (4099u32 - 1) | (17 - 1) << 14; // VP8L: 0x2f, then 14 bits each of the width and height less one
        assert_eq!(header_size(&riff(b"VP8L", &[&[0x2fu8][..], &l.to_le_bytes()[..]].concat())), Some((4099, 17)));
        let lossy = [&[0u8, 0, 0, 0x9d, 0x01, 0x2a][..], &640u16.to_le_bytes()[..], &(480u16 | 0x4000).to_le_bytes()[..]].concat(); // a scale in the top bits
        assert_eq!(header_size(&riff(b"VP8 ", &lossy)), Some((640, 480)));
        // a JPEG: its APP0 segment skipped, then the frame header (precision, height, width)
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe0, 0, 16];
        jpeg.extend([0u8; 14]);
        jpeg.extend([0xff, 0xc2, 0, 17, 8]);
        jpeg.extend(4097u16.to_be_bytes());
        jpeg.extend(33u16.to_be_bytes());
        assert_eq!(header_size(&jpeg), Some((33, 4097)));
        assert_eq!(header_size(&jpeg[..20]), None, "the frame header not in these bytes");
        assert_eq!(header_size(b"BM\0\0"), None, "no other format");
        assert_eq!(b64_size_and_head("Zm9vYmFy", 3), Some((6, b"foo".to_vec())));
        assert_eq!(b64_size_and_head("Zm8=", 10), Some((2, b"fo".to_vec())));
        assert_eq!(b64_size_and_head("Zm9v\nYmFy", 10), Some((6, b"foobar".to_vec())), "white space skipped");
        assert_eq!(b64_size_and_head("Zm9v!", 10), None);
        // the checks: the side from the header (4,096 at 15 or more images), the bytes from the text
        let url = |b: &[u8]| json!({"type": "image", "url": format!("data:image/png;base64,{}", base64(b))});
        assert!(check_inline(&[url(&png(8192, 10))]).is_ok());
        let e = check_inline(&[url(&png(8193, 10))]).unwrap_err();
        assert_eq!(e, "at most 8192 pixels a side; image 1 is 8193 x 10");
        assert!(is_request_error(&e) && !is_too_large(&e));
        let mut fifteen = vec![url(&png(10, 10)); 14];
        fifteen.push(url(&png(10, 4097)));
        assert!(check_inline(&fifteen).unwrap_err().starts_with("at most 4096 pixels a side for a request of 15 or more images; image 15"));
        assert!(check_inline(&[json!({"type": "image", "url": "https://example.com/a.png"})]).is_ok(), "a URL image is its PLAN's to check");
        assert_eq!(record_bytes(&url(&png(1, 1))), url(&png(1, 1))["url"].as_str().unwrap().len());
        assert_eq!(record_bytes(&json!({"type": "image", "url": "https://example.com/a.png"})), 0);
    }

    /// Every call names its request first (`{"req": N, "plan" | "pixels": ...}`): the worker shares its lanes fairly between requests,
    /// and reads the key before the body. A request's calls share one key; another request has another.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_name_their_request_first() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 2)]);
        let p1 = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), p1, PT);
        src.pixels(0).await.unwrap();
        src.pixels(1).await.unwrap();
        let s = sent.lock().unwrap().clone();
        for c in &s {
            assert_eq!(c.as_object().unwrap().keys().next().map(String::as_str), Some("req"), "{c}");
        }
        let req = |i: usize| s[i]["req"].as_u64().unwrap();
        assert_eq!(req(0), req(1), "one request's PLANs share its key");
        assert_ne!(req(0), req(2), "another request's have another");
        assert_eq!(req(2), req(3));
        assert_eq!(req(4), req(5), "a request's PIXELS share one key");
    }

    /// One request's calls are spread over the workers, at most two in flight on each (the worker's share for one request): none of
    /// them waits in a worker behind the same request's own calls, and the other requests find the rest of each worker.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn one_requests_calls_spread_evenly_over_the_workers() {
        let (a, ma) = fake_worker_slow(200).await;
        let (b, mb) = fake_worker_slow(200).await;
        let w = workers(&[&a, &b]);
        plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 12]), PT, 614_400, None).await.unwrap();
        let (ma, mb) = (ma.load(std::sync::atomic::Ordering::SeqCst), mb.load(std::sync::atomic::Ordering::SeqCst));
        assert!(ma <= 2 && mb <= 2, "at most two calls of one request in flight on a worker: {ma} and {mb}");
        assert!(ma >= 1 && mb >= 1, "both workers used");
    }

    /// Calls among equally idle workers take turns (a reader that pulls one image at a time spreads its PIXELS over every worker,
    /// rather than sending each to the first of the list).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_among_idle_workers_take_turns() {
        let (a, sa) = fake_worker(false).await;
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&a, &b]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 4]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs, p, PT);
        for k in 0..4 {
            src.pixels(k).await.unwrap();
        }
        let pixels = |s: &std::sync::Arc<std::sync::Mutex<Vec<Value>>>| s.lock().unwrap().iter().filter(|c| c.get("pixels").is_some()).count();
        assert_eq!((pixels(&sa), pixels(&sb)), (2, 2), "four pulls one at a time: two on each worker");
    }

    /// A worker that answers other calls while one call of it runs out of time is busy, not down: the call goes to the next worker
    /// and the busy one keeps its place (a flood of slow images must not push everyone's calls off a healthy worker). One that
    /// answered nothing in a call's whole time (a hung process) is down.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_busy_worker_is_not_down_and_a_hung_one_is() {
        let (a, _) = fake_worker(false).await;
        let w = workers(&[&a]);
        let w2 = w.clone();
        let slow = tokio::spawn(async move { plan_one(&w2, &pimg(544, 544, 1000, 900), 8192, Duration::from_millis(800)).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        plan_one(&w, &pimg(544, 544, 1000, 1), 8192, PT).await.unwrap();
        assert!(slow.await.unwrap().is_err(), "the slow call had no reply in its time");
        assert_eq!(w.down(), vec![false], "a worker that answered another call meanwhile is busy, not down");
        let h = fake_hung().await;
        let w = workers(&[&h]);
        assert!(plan_one(&w, &pimg(544, 544, 1000, 1), 8192, Duration::from_millis(300)).await.is_err());
        assert_eq!(w.down(), vec![true], "a worker that answered nothing in the call's time is down");
        let w = workers(&["127.0.0.1:1"]);
        assert!(plan_one(&w, &pimg(544, 544, 1000, 1), 8192, PT).await.is_err());
        assert_eq!(w.down(), vec![true], "no connection: down");
    }

    /// An inline image goes to PLAN and PIXELS as its bytes raw after the call's JSON (`{"raw": n}`), never as base64 inside a
    /// JSON the worker must parse whole (tens of MB under its interpreter's lock, stalling its other calls).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_inline_image_goes_to_plan_and_pixels_raw() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let bytes = b"P544x544x1000x5";
        let recs = std::sync::Arc::new(vec![json!({"type": "image", "url": format!("data:image/png;base64,{}", base64(bytes))})]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        PulledImages::new(w.clone(), recs, p, PT).pixels(0).await.unwrap();
        let s = sent.lock().unwrap().clone();
        assert_eq!(s.len(), 2);
        for c in &s {
            let r = c.get("plan").or_else(|| c.get("pixels")).unwrap();
            assert_eq!(r["raw"], json!(bytes.len()), "{c}");
            assert!(r.get("url").is_none() && r.get("data").is_none(), "no base64 in the JSON: {c}");
            assert_eq!(c["_raw"], json!(base64(bytes)));
        }
    }

    /// Base64 wrapped in lines (MIME's 76 characters, CR LF) is an image like any: it goes raw too,
    /// not as tens of MB of JSON the worker parses under its interpreter's lock (Python's base64 drops the white space alike).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_line_wrapped_inline_image_goes_raw() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let bytes = b"P544x544x1000x5";
        let wrapped: String = base64(bytes).as_bytes().chunks(8).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\r\n");
        let recs = std::sync::Arc::new(vec![json!({"type": "image", "url": format!("data:image/png;base64,{wrapped}")})]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        PulledImages::new(w.clone(), recs, p, PT).pixels(0).await.unwrap();
        for c in sent.lock().unwrap().iter() {
            let r = c.get("plan").or_else(|| c.get("pixels")).unwrap();
            assert_eq!(r["raw"], json!(bytes.len()), "{c}");
            assert_eq!(c["_raw"], json!(base64(bytes)));
        }
    }

    /// A big inline image's base64 is checked and decoded off the runtime's threads: on a
    /// one-thread runtime a 1 ms ticker beside a 24 MB PLAN never waits long (scans and decodes on the runtime thread would hold it
    /// for their whole pass).
    #[test]
    fn a_big_inline_plan_leaves_the_runtime_free() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
            rt.block_on(async move {
                let (a, _) = fake_worker(false).await;
                tx.send(a).unwrap();
                std::future::pending::<()>().await
            })
        });
        let a = rx.recv().unwrap();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let worst = rt.block_on(async move {
            let w = workers(&[&a]);
            let big = base64(&vec![7u8; 18 << 20]);
            let recs = std::sync::Arc::new(vec![json!({"type": "image", "url": format!("data:image/png;base64,{big}")})]);
            drop(big);
            let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let d2 = done.clone();
            let ticker = tokio::spawn(async move {
                let mut worst = Duration::ZERO;
                while !d2.load(std::sync::atomic::Ordering::SeqCst) {
                    let t = Instant::now();
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    worst = worst.max(t.elapsed());
                }
                worst
            });
            tokio::task::yield_now().await;
            let _ = plan_images(&w, &recs, PT, 614_400, None).await;
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            ticker.await.unwrap()
        });
        assert!(worst < Duration::from_millis(50), "the runtime's one thread was held {worst:?} by a PLAN's base64");
    }

    /// A worker that answers nothing at all while it has calls (a hung process) gives its calls up after a short silence: they go
    /// to the next worker then, not after their whole time (a PIXELS call's 60 s), and the worker is down.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_hung_worker_gives_its_calls_up_after_a_short_silence() {
        let h = fake_hung().await;
        let (a, _) = fake_worker(false).await;
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{h},{a}"))).with_hung_after(Duration::from_millis(500)));
        let t0 = Instant::now();
        plan_one(&w, &pimg(544, 544, 1000, 1), 8192, Duration::from_secs(8)).await.unwrap();
        assert!(t0.elapsed() < Duration::from_secs(3), "the call left the hung worker after {:?}, not its 8 s", t0.elapsed());
        assert_eq!(w.down(), vec![true, false]);
    }

    /// A worker that answers nothing else while one long call of it runs (a 30 s download, a clip) is alive if it
    /// answers a ping: the call is waited for, never sent again to another worker, and the worker is not down.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_long_call_on_a_quiet_live_worker_is_waited_for() {
        let (a, _) = fake_worker(false).await; // tag 900: answered after 3 s; pings at once
        let (b, sb) = fake_worker(false).await;
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{a},{b}"))).with_hung_after(Duration::from_millis(500)));
        let p = plan_one(&w, &pimg(544, 544, 1000, 900), 8192, Duration::from_secs(10)).await.unwrap();
        assert_eq!(p.hash, 0x5000 + 900);
        assert_eq!(w.down(), vec![false, false], "a live worker with a long call is not down");
        let again = sb.lock().unwrap().iter().filter(|c| c.get("plan").is_some()).count();
        assert_eq!(again, 0, "the call was sent again to another worker");
    }

    /// A request's admission counts what it holds, its inline images' text;
    /// nothing for its URL images, whose bytes take room as they come from the workers.
    #[test]
    fn a_url_images_bytes_are_not_reserved_at_admission() {
        let url = |i: u32| json!({"type": "image", "url": format!("https://example.com/{i}.png")});
        let inline = json!({"type": "image", "url": "data:image/png;base64,AAAA"});
        assert_eq!(admission_bytes(&[url(1), url(2), url(3)]), 0);
        assert_eq!(admission_bytes(&[inline.clone(), url(1)]), record_bytes(&inline));
    }

    /// An "=" before the end is no base64 (the size would be under-counted): the worker reads such a payload.
    #[test]
    fn an_early_padding_character_is_no_base64() {
        assert_eq!(b64_size_and_head("Zm8=Zm9v", 10), None);
        assert_eq!(b64_size_and_head("Zm9vYg==", 10), Some((4, b"foob".to_vec())));
    }

    #[test]
    fn the_limits_are_deepseeks() {
        assert_eq!((MAX_IMAGES, MAX_FRAME_IMAGES, MAX_CLIP_FRAMES), (600, 100, 100));
        assert_eq!((MAX_SIDE, MAX_SIDE_MANY, MANY_IMAGES), (8192, 4096, 15));
        assert_eq!((MAX_IMAGE_BYTES, MAX_REQUEST_IMAGE_BYTES), (32 << 20, 64 << 20));
        assert_eq!((side_limit(14), side_limit(15), side_limit(600)), (8192, 4096, 4096));
        assert_eq!(MAX_TOTAL_IMAGE_ROWS, 110_000, "--max-image-rows (a whole frame's path) keeps the frame's bound");
    }

    // ------------------------------------------------------------------ URL images asked of their origin again each turn

    const STAMP: &str = "Sat, 01 Jan 2028 00:00:00 GMT";
    /// The plan rules of the stand-in workers (media_worker.py PLAN_RULES).
    const RULES: u64 = 1;

    type Said = (Value, Vec<u8>);
    type Calls = std::sync::Arc<std::sync::Mutex<Vec<Value>>>;

    /// A stand-in worker that answers each call (but a ping) with what `f` makes of it, its JSON and bytes, and keeps every call it was
    /// sent: a call's raw part (a PLAN or PIXELS call's bytes) is read and kept as "_raw", base64.
    async fn fake_with(f: std::sync::Arc<dyn Fn(&Value) -> Said + Send + Sync>) -> (String, Calls) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let sent: Calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sent2 = sent.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = l.accept().await else { return };
                let (sent, f) = (sent2.clone(), f.clone());
                tokio::spawn(async move {
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    s.read_exact(&mut body).await.unwrap();
                    let mut req: Value = serde_json::from_slice(&body).unwrap();
                    if let Some(n) = req.get("pixels").or_else(|| req.get("plan")).and_then(|r| r.get("raw")).and_then(Value::as_u64) {
                        let mut raw = vec![0u8; n as usize];
                        s.read_exact(&mut raw).await.unwrap();
                        req["_raw"] = json!(base64(&raw));
                    }
                    let reply = if req.get("ping").is_some() {
                        (json!({"ok": true}), Vec::new())
                    } else {
                        sent.lock().unwrap().push(req.clone());
                        f(&req)
                    };
                    let h = reply.0.to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend((reply.1.len() as u64).to_le_bytes());
                    out.extend(reply.1);
                    let _ = s.write_all(&out).await;
                });
            }
        });
        (addr, sent)
    }

    /// `fake_with`, answering the next of `replies` to each call: a test scripts what the origin said, turn by turn.
    async fn fake_scripted(replies: Vec<Said>) -> (String, Calls) {
        let queue = std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from(replies)));
        fake_with(std::sync::Arc::new(move |_req: &Value| {
            let next = queue.lock().unwrap().pop_front();
            next.expect("a scripted reply for every call")
        }))
        .await
    }

    /// Workers that are asked again at once about a host that was out of reach (no short circuit: that has its own test).
    fn workers_asking_always(addrs: &[&str]) -> std::sync::Arc<Workers> {
        std::sync::Arc::new(Workers::new(Some(&addrs.join(","))).with_out_for(Duration::ZERO))
    }

    /// A worker's PLAN reply for a URL image read from its origin: the plan of image `tag`, its fetched bytes, and what the origin said
    /// (the content's hash, the ETag, a Last-Modified, "plan" kept, the plan rules).
    fn url_plan(tag: u64, sha: &str, etag: &str) -> Said {
        let data = format!("bytes-of-{tag}").into_bytes();
        let h = json!({"ok": true,
            "image": {"rows": rows_of_grid(39, 39), "hash": 0x5000 + tag, "sha": format!("{:064x}", 0x5000 + tag), "grid": [39, 39, 13, 13],
                      "bytes": data.len(), "width": 600, "height": 400, "ms": 1.0},
            "origin": {"sha": sha, "etag": etag, "last_modified": STAMP, "keep": "plan", "rules": RULES}});
        (h, data)
    }

    /// `reply` with what the origin's Cache-Control lets a shared cache keep said as `word`.
    fn with_keep(mut reply: Said, word: &str) -> Said {
        reply.0["origin"]["keep"] = json!(word);
        reply
    }

    /// The reply of an origin that said 304 (a 304 that says nothing of Cache-Control: no "keep").
    fn unchanged_reply(sha: &str, etag: &str) -> Said {
        (json!({"ok": true, "unchanged": true, "origin": {"sha": sha, "etag": etag, "last_modified": STAMP, "rules": RULES}}), Vec::new())
    }

    fn failed(code: Option<&str>, error: &str) -> Said {
        let mut h = json!({"ok": false, "error": error});
        if let Some(c) = code {
            h["code"] = json!(c);
        }
        (h, Vec::new())
    }

    /// A worker's PIXELS reply for image `tag` (the plan `url_plan(tag, ..)` made: its grid and hash).
    fn pixel_reply(tag: u64) -> Said {
        let n = PATCH_BYTES * 39 * 39;
        (json!({"ok": true, "image": {"rows": rows_of_grid(39, 39), "hash": 0x5000 + tag, "grid": [39, 39, 13, 13], "ms": 1.0, "bytes": n}}), vec![tag as u8; n])
    }

    /// What a call names of an origin it asked again about ("revalidate").
    fn revalidate_of(sha: &str, etag: &str) -> Value {
        json!({"sha": sha, "etag": etag, "last_modified": STAMP, "rules": RULES})
    }

    fn url_records(urls: &[&str]) -> std::sync::Arc<Vec<Value>> {
        std::sync::Arc::new(urls.iter().map(|u| json!({"url": u})).collect())
    }

    fn one_url() -> std::sync::Arc<Vec<Value>> {
        url_records(&["https://example.invalid/a.png"])
    }

    /// The second turn of a conversation holding a URL image: the call carries what the origin said the first time (its content hash,
    /// ETag, Last-Modified and the worker's plan rules), and an "unchanged" answer gives the plan the first turn made, with no bytes and
    /// no new look; it says which file it is (`url_sha`), for a pixel call that has to read the URL again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_url_image_is_asked_again_and_unchanged_gives_its_stored_plan() {
        let sha = "a".repeat(64);
        let (addr, sent) = fake_scripted(vec![url_plan(1, &sha, "\"v1\""), unchanged_reply(&sha, "\"v1\"")]).await;
        let w = workers(&[&addr]);
        let first = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        assert_eq!(first[0].url_bytes.as_deref(), Some(&b"bytes-of-1"[..]), "read the first time: its bytes come back with its plan");
        assert_eq!(first[0].url_sha, None, "the bytes are held: no hash to read the URL by");
        let second = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        let calls = sent.lock().unwrap().clone();
        assert_eq!(calls.len(), 2);
        assert!(calls[0].get("revalidate").is_none(), "nothing stored yet: a plain call: {}", calls[0]);
        assert_eq!(calls[1]["revalidate"], revalidate_of(&sha, "\"v1\""), "{}", calls[1]);
        assert_eq!(second[0], Planned { url_bytes: None, url_sha: Some(sha.clone()), ..first[0].clone() }, "the first turn's plan, without its bytes");
        assert_eq!(second[0].sha.map(|(_, low)| low), Some(false));
    }

    /// An "unchanged" answer brings the origin's current validators, and the next call carries those.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_validators_of_an_unchanged_answer_are_the_next_calls() {
        let sha = "a".repeat(64);
        let (addr, sent) = fake_scripted(vec![url_plan(1, &sha, "\"v1\""), unchanged_reply(&sha, "\"v2\""), unchanged_reply(&sha, "\"v2\"")]).await;
        let w = workers(&[&addr]);
        for _ in 0..3 {
            plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        }
        let calls = sent.lock().unwrap().clone();
        assert_eq!(calls[1]["revalidate"]["etag"], "\"v1\"");
        assert_eq!(calls[2]["revalidate"]["etag"], "\"v2\"", "the answer's ETag replaced the stored one: {}", calls[2]);
    }

    /// New content (a 200 whose bytes differ) is read as a new image: its own plan and bytes, and what is stored from then on.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn changed_content_is_read_as_new_and_stored_anew() {
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let (addr, sent) = fake_scripted(vec![url_plan(1, &a, "\"v1\""), url_plan(2, &b, "\"v2\""), unchanged_reply(&b, "\"v2\"")]).await;
        let w = workers(&[&addr]);
        let first = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        let second = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        assert_ne!(second[0].hash, first[0].hash);
        assert_eq!(second[0].url_bytes.as_deref(), Some(&b"bytes-of-2"[..]), "the new image's bytes");
        let third = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        assert_eq!(third[0], Planned { url_bytes: None, url_sha: Some(b.clone()), ..second[0].clone() }, "the stored plan is the new image's");
        let calls = sent.lock().unwrap().clone();
        assert_eq!(calls[1]["revalidate"]["sha"], json!(a));
        assert_eq!(calls[2]["revalidate"]["sha"], json!(b), "{}", calls[2]);
    }

    /// An origin that cannot give the file (no connection; silent, cut or out of time after it; a 500, 502, 503 or 504): the stored plan
    /// is used, and kept. With nothing stored the same answer is the error it always was.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_origin_that_cannot_give_the_file_gives_the_stored_plan() {
        let sha = "a".repeat(64);
        let unreachable = failed(Some("unreachable"), "image url's host could not be reached: [Errno -2] Name or service not known");
        let slow = failed(Some("disconnected"), "image url took longer than 60 s to download");
        let down = failed(Some("disconnected"), "HTTP Error 503: Service Unavailable");
        let (addr, sent) = fake_scripted(vec![url_plan(1, &sha, "\"v1\""), unreachable.clone(), slow, down.clone(), unchanged_reply(&sha, "\"v1\"")]).await;
        let w = workers_asking_always(&[&addr]);
        let first = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        let want = Planned { url_bytes: None, url_sha: Some(sha.clone()), ..first[0].clone() };
        assert_eq!(plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap()[0], want, "no connection to the origin");
        assert_eq!(plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap()[0], want, "the origin did not finish its answer");
        assert_eq!(plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap()[0], want, "the origin answered 503");
        assert_eq!(plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap()[0], want, "and the plan is kept for the turn after");
        assert!(sent.lock().unwrap().iter().skip(1).all(|c| c.get("revalidate").is_some()), "every turn asked the origin again");
        let (addr, _sent) = fake_scripted(vec![unreachable]).await;
        let e = plan_images(&workers(&[&addr]), &one_url(), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: image url's host could not be reached"), "nothing stored: the error as ever: {e}");
        let (addr, _sent) = fake_scripted(vec![down]).await;
        let e = plan_images(&workers(&[&addr]), &one_url(), PT, 614_400, None).await.unwrap_err();
        assert_eq!(e, "cannot read the image: HTTP Error 503: Service Unavailable", "nothing stored: the words of the error as ever");
    }

    /// An origin that answers with an error (404, 410, 401, 403, any other 4xx): the same error as for an image never read, and the stored
    /// plan goes, so that a later outage does not bring back what the origin last said it no longer has.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_error_answer_is_the_error_and_the_stored_plan_goes() {
        let sha = "a".repeat(64);
        let (addr, sent) = fake_scripted(vec![
            url_plan(1, &sha, "\"v1\""),
            failed(None, "HTTP Error 404: Not Found"),
            failed(Some("unreachable"), "image url's host could not be reached: x"),
        ])
        .await;
        let w = workers_asking_always(&[&addr]);
        plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        let e = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap_err();
        assert_eq!(e, "cannot read the image: HTTP Error 404: Not Found");
        assert!(is_request_error(&e), "the request's fault, as ever: {e}");
        let e = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("could not be reached"), "nothing stored any more: {e}");
        let calls = sent.lock().unwrap().clone();
        assert!(calls[1].get("revalidate").is_some() && calls[2].get("revalidate").is_none(), "{calls:?}");
    }

    /// The same URL at detail low and at the original are two images: each is stored, and asked, on its own.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn low_and_original_of_one_url_are_two_stored_images() {
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let (addr, sent) = fake_scripted(vec![url_plan(1, &a, "\"v1\""), url_plan(2, &b, "\"v2\""), unchanged_reply(&a, "\"v1\"")]).await;
        let w = workers(&[&addr]);
        let original = std::sync::Arc::new(vec![json!({"url": "https://example.invalid/a.png"})]);
        let low = std::sync::Arc::new(vec![json!({"url": "https://example.invalid/a.png", "detail": "low"})]);
        plan_images(&w, &original, PT, 614_400, None).await.unwrap();
        plan_images(&w, &low, PT, 614_400, None).await.unwrap();
        plan_images(&w, &original, PT, 614_400, None).await.unwrap();
        let calls = sent.lock().unwrap().clone();
        assert!(calls[1].get("revalidate").is_none(), "the low image was never read: a plain call: {}", calls[1]);
        assert_eq!(calls[2]["revalidate"]["sha"], json!(a), "the original's own: {}", calls[2]);
    }

    /// A worker that says nothing of an origin (one that does not revalidate) leaves nothing stored: the next call is plain.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_does_not_say_its_origin_leaves_nothing_stored() {
        let sha = "a".repeat(64);
        let plain = |tag| {
            let mut r = url_plan(tag, &sha, "\"v1\"");
            r.0.as_object_mut().unwrap().remove("origin");
            r
        };
        let (addr, sent) = fake_scripted(vec![plain(1), plain(1)]).await;
        let w = workers(&[&addr]);
        plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        assert!(sent.lock().unwrap().iter().all(|c| c.get("revalidate").is_none()));
    }

    /// An "unchanged" for an image that was not asked about is the worker's fault, not a plan.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn unchanged_for_an_image_not_asked_about_is_refused() {
        let (addr, _sent) = fake_scripted(vec![unchanged_reply(&"a".repeat(64), "\"v1\"")]).await;
        let e = plan_images(&workers(&[&addr]), &one_url(), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("unchanged") && !is_request_error(&e), "{e}");
    }

    /// Data URLs and uploaded bytes are never revalidated: no stored state, no key in their calls, any number of turns.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn inline_images_are_never_revalidated() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 2)]);
        for _ in 0..2 {
            plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        }
        let calls = sent.lock().unwrap().clone();
        assert_eq!(calls.iter().filter(|c| c.get("plan").is_some()).count(), 4, "every turn plans every image again");
        assert!(calls.iter().all(|c| c.get("revalidate").is_none()), "{calls:?}");
    }

    /// What the origin's Cache-Control lets a shared cache keep (RFC 9111 5.2.2): "none" (no-store, private, Vary: *) keeps nothing, at
    /// the first read and when a 304 says it later; the image is read plainly the next turn.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_origin_that_says_keep_nothing_leaves_nothing_stored() {
        let sha = "a".repeat(64);
        let mut says_none = unchanged_reply(&sha, "\"v1\"");
        says_none.0["origin"]["keep"] = json!("none");
        let (addr, sent) = fake_scripted(vec![with_keep(url_plan(1, &sha, "\"v1\""), "none"), url_plan(1, &sha, "\"v1\""), says_none, url_plan(1, &sha, "\"v1\"")]).await;
        let w = workers(&[&addr]);
        for _ in 0..3 {
            plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        }
        let third = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        assert!(third[0].url_bytes.is_some(), "the turn after a 304 that said no-store read the image again");
        let calls = sent.lock().unwrap().clone();
        assert!(calls[1].get("revalidate").is_none(), "no-store at the first read: nothing stored: {}", calls[1]);
        assert!(calls[2].get("revalidate").is_some(), "stored after a read that said nothing against it");
        assert!(calls[3].get("revalidate").is_none(), "a 304 that said no-store dropped it: {}", calls[3]);
    }

    /// "no_stale" (no-cache, must-revalidate, proxy-revalidate, s-maxage): the image is remembered and asked again, but an origin that
    /// cannot give the file is an error, never the stored plan (RFC 9111 4.2.4); the stored plan stays for the turn after.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_plan_of_an_origin_that_forbids_stale_is_never_served_stale() {
        let sha = "a".repeat(64);
        let (addr, sent) = fake_scripted(vec![
            with_keep(url_plan(1, &sha, "\"v1\""), "no_stale"),
            failed(Some("unreachable"), "image url's host could not be reached: x"),
            failed(Some("disconnected"), "HTTP Error 502: Bad Gateway"),
            unchanged_reply(&sha, "\"v1\""),
        ])
        .await;
        let w = workers_asking_always(&[&addr]);
        plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        let e = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: image url's host could not be reached"), "{e}");
        let e = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap_err();
        assert_eq!(e, "cannot read the image: HTTP Error 502: Bad Gateway");
        let ok = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        assert!(ok[0].url_bytes.is_none(), "an answer of the origin itself still gives the stored plan");
        assert!(sent.lock().unwrap().iter().skip(1).all(|c| c.get("revalidate").is_some()), "the plan was kept, and asked about each turn");
    }

    /// An outage costs one attempt for each image each turn, whatever the number of workers: another worker is not asked about an
    /// origin one of them could not reach (a plain read still asks them all).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_unreachable_origin_is_tried_once_for_a_stored_image_whatever_the_workers() {
        let sha = "a".repeat(64);
        let down = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (down2, sha2) = (down.clone(), sha.clone());
        let f: std::sync::Arc<dyn Fn(&Value) -> Said + Send + Sync> = std::sync::Arc::new(move |req: &Value| {
            if down2.load(std::sync::atomic::Ordering::SeqCst) {
                failed(Some("unreachable"), "image url's host could not be reached: x")
            } else if req.get("revalidate").is_some() {
                unchanged_reply(&sha2, "\"v1\"")
            } else {
                url_plan(1, &sha2, "\"v1\"")
            }
        });
        let (a, sa) = fake_with(f.clone()).await;
        let (b, sb) = fake_with(f).await;
        let w = workers_asking_always(&[&a, &b]);
        let first = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        down.store(true, std::sync::atomic::Ordering::SeqCst);
        let n = |s: &Calls| s.lock().unwrap().len();
        let before = n(&sa) + n(&sb);
        let second = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        assert_eq!(second[0].hash, first[0].hash, "the stored plan");
        assert_eq!(n(&sa) + n(&sb) - before, 1, "one attempt, not one on each worker");
        // nothing stored: the read is as it was, every worker asked before the error
        let fresh = workers_asking_always(&[&a, &b]);
        let before = n(&sa) + n(&sb);
        assert!(plan_images(&fresh, &one_url(), PT, 614_400, None).await.is_err());
        assert_eq!(n(&sa) + n(&sb) - before, 2, "a plain read asks every worker");
    }

    /// A host found out of reach is not asked about again for a while (the images stored of it use their plans at once, the others of
    /// other hosts go on), and is asked again when the time is up.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_host_found_out_of_reach_is_not_asked_again_for_a_while() {
        let (sa, sb, sc) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
        let (addr, sent) = fake_scripted(vec![
            url_plan(1, &sa, "\"a\""),
            url_plan(2, &sb, "\"b\""),
            url_plan(3, &sc, "\"c\""),
            failed(Some("unreachable"), "image url's host could not be reached: x"),
            unchanged_reply(&sc, "\"c\""),
            unchanged_reply(&sb, "\"b\""),
        ])
        .await;
        let w = std::sync::Arc::new(Workers::new(Some(&addr)).with_out_for(Duration::from_millis(500)));
        let (a, b, c) = (url_records(&["https://example.invalid/a.png"]), url_records(&["https://example.invalid/b.png"]), url_records(&["https://other.invalid/c.png"]));
        let first = [plan_images(&w, &a, PT, 614_400, None).await.unwrap(), plan_images(&w, &b, PT, 614_400, None).await.unwrap(), plan_images(&w, &c, PT, 614_400, None).await.unwrap()];
        let n = || sent.lock().unwrap().len();
        assert_eq!(n(), 3);
        assert_eq!(plan_images(&w, &a, PT, 614_400, None).await.unwrap()[0].hash, first[0][0].hash, "its stored plan");
        assert_eq!(n(), 4, "the call that found the host out of reach");
        assert_eq!(plan_images(&w, &b, PT, 614_400, None).await.unwrap()[0].hash, first[1][0].hash, "the same host: its stored plan, no call");
        assert_eq!(n(), 4, "no call for an image of a host out of reach a moment ago");
        assert_eq!(plan_images(&w, &c, PT, 614_400, None).await.unwrap()[0].hash, first[2][0].hash);
        assert_eq!(n(), 5, "another host is asked");
        tokio::time::sleep(Duration::from_millis(600)).await;
        plan_images(&w, &b, PT, 614_400, None).await.unwrap();
        assert_eq!(n(), 6, "asked again when the time is up");
    }

    /// Two turns of one conversation at once: both are answered the plan, and what is stored is not lost.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn two_turns_at_once_on_one_url_both_get_the_plan() {
        let sha = "a".repeat(64);
        let sha2 = sha.clone();
        let f: std::sync::Arc<dyn Fn(&Value) -> Said + Send + Sync> = std::sync::Arc::new(move |req: &Value| {
            if req.get("revalidate").is_some() {
                unchanged_reply(&sha2, "\"v1\"")
            } else {
                url_plan(1, &sha2, "\"v1\"")
            }
        });
        let (addr, sent) = fake_with(f).await;
        let w = workers(&[&addr]);
        let first = plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        let (u1, u2) = (one_url(), one_url());
        let (x, y) = tokio::join!(plan_images(&w, &u1, PT, 614_400, None), plan_images(&w, &u2, PT, 614_400, None));
        let want = Planned { url_bytes: None, url_sha: Some(sha.clone()), ..first[0].clone() };
        assert_eq!((x.unwrap()[0].clone(), y.unwrap()[0].clone()), (want.clone(), want), "both got the stored plan");
        plan_images(&w, &one_url(), PT, 614_400, None).await.unwrap();
        let calls = sent.lock().unwrap().clone();
        assert_eq!(calls.len(), 4);
        assert!(calls[1..].iter().all(|c| c["revalidate"]["sha"] == json!(sha)), "{calls:?}");
    }

    /// A turn that read the origin before another turn replaced what is stored must not put its older answer over the newer: the entry is
    /// refreshed only if it still holds the content that turn asked about.
    #[test]
    fn a_slower_turns_unchanged_does_not_overwrite_a_newer_entry() {
        let w = Workers::new(None);
        let record = json!({"url": "https://example.invalid/a.png"});
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let planned = |hash: u64| Planned { rows: 184, hash, grid: (39, 39), bytes: 10, width: 600, height: 400, url_bytes: None, raw_len: None, url_sha: None, pixel_charge: 0, sha: None };
        let seen = |sha: &str, etag: &str| Seen { etag: Some(etag.to_string()), last_modified: None, sha: sha.to_string(), keep: Some(Keep::Plan), rules: Some(RULES) };
        w.remember_origin(&record, Some(&seen(&a, "\"va\"")), &planned(1), false);
        let stored = w.origin_of(&record, false);
        w.remember_origin(&record, Some(&seen(&b, "\"vb\"")), &planned(2), false);
        let got = w.settle_origin(&record, stored.as_ref(), &unchanged_reply(&a, "\"va2\"").0).unwrap().unwrap();
        assert_eq!(got.hash, 1, "that turn is answered the plan it asked about");
        let now = w.origin_of(&record, false).unwrap();
        assert_eq!((now.sha.as_str(), now.etag.as_deref(), now.planned.hash), (b.as_str(), Some("\"vb\""), 2), "the newer entry stands");
        // and when it still holds what was asked about, the validators are refreshed
        let stored = w.origin_of(&record, false);
        w.settle_origin(&record, stored.as_ref(), &unchanged_reply(&b, "\"vb2\"").0).unwrap().unwrap();
        assert_eq!(w.origin_of(&record, false).unwrap().etag.as_deref(), Some("\"vb2\""));
    }

    /// A plan is used only in the mode it was made in: one made without a lease holds no pixel charge a lease could rely on.
    #[test]
    fn a_plan_made_in_one_mode_is_not_used_in_the_other() {
        let w = Workers::new(None);
        let record = json!({"url": "https://example.invalid/a.png"});
        let planned = Planned { rows: 184, hash: 1, grid: (39, 39), bytes: 10, width: 600, height: 400, url_bytes: None, raw_len: None, url_sha: None, pixel_charge: 0, sha: None };
        let seen = Seen { etag: None, last_modified: None, sha: "a".repeat(64), keep: Some(Keep::Plan), rules: Some(RULES) };
        w.remember_origin(&record, Some(&seen), &planned, false);
        assert!(w.origin_of(&record, true).is_none(), "made without a lease, asked about under one");
        assert!(w.origin_of(&record, false).is_some());
        w.remember_origin(&record, Some(&seen), &planned, true);
        assert!(w.origin_of(&record, true).is_some() && w.origin_of(&record, false).is_none(), "the later read replaced it");
    }

    /// The engine's PIXELS pull of an image whose stored plan was used: the worker has no bytes to be given, so the call names the file
    /// it wants (the content's hash and size the plan was made from) beside the URL, for the worker to check before it decodes anything.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_pixels_of_a_stored_plan_name_the_file_they_want() {
        let sha = "a".repeat(64);
        let (addr, sent) = fake_scripted(vec![url_plan(1, &sha, "\"v1\""), pixel_reply(1), unchanged_reply(&sha, "\"v1\""), pixel_reply(1)]).await;
        let w = workers(&[&addr]);
        let recs = one_url();
        let first = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        // the first read holds the bytes: they go back raw, and nothing is "wanted"
        let src = PulledImages::new(w.clone(), recs.clone(), first.clone(), PT);
        src.pixels(0).await.unwrap();
        let second = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), second, PT);
        let px = src.pixels(0).await.unwrap();
        assert_eq!((px.len(), px[0]), (PATCH_BYTES * 39 * 39, 1));
        let calls = sent.lock().unwrap().clone();
        let pulls: Vec<&Value> = calls.iter().filter(|c| c.get("pixels").is_some()).collect();
        assert_eq!(pulls.len(), 2);
        assert!(pulls[0].get("want").is_none() && pulls[0]["_raw"].is_string(), "bytes held: sent back raw: {}", pulls[0]);
        assert_eq!(pulls[1]["want"], json!({"sha": sha, "bytes": "bytes-of-1".len()}), "{}", pulls[1]);
        assert_eq!(pulls[1]["pixels"]["url"], "https://example.invalid/a.png", "the record is the URL, no bytes: {}", pulls[1]);
        assert!(pulls[1].get("_raw").is_none());
    }

    /// A worker that finds another file at the URL than the one planned answers "changed": the request is told that the image changed
    /// while it ran (not that the worker is at fault), and the stored plan goes.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_changed_answer_to_a_pull_is_the_images_change_and_drops_its_plan() {
        let sha = "a".repeat(64);
        let (addr, sent) = fake_scripted(vec![
            url_plan(1, &sha, "\"v1\""),
            unchanged_reply(&sha, "\"v1\""),
            failed(Some("changed"), "the image at this URL is not the one that was planned"),
            url_plan(1, &sha, "\"v1\""),
        ])
        .await;
        let w = workers(&[&addr]);
        let recs = one_url();
        plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let second = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), second, PT);
        let e = src.pixels(0).await.unwrap_err();
        assert!(e.contains("image 1") && e.contains("changed while the request ran"), "{e}");
        assert!(is_request_error(&e) && !e.contains("media worker"), "the request's fault, not the worker's: {e}");
        plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        assert!(sent.lock().unwrap().last().unwrap().get("revalidate").is_none(), "the stored plan went: the next turn reads the image plainly");
    }

    /// A "changed" answer to a pull drops the entry of the plan the pull was made from, not one a later turn stored for the file that is
    /// at the URL now: the next turn asks about that one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_changed_answer_leaves_the_entry_a_later_turn_stored() {
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let (addr, sent) = fake_scripted(vec![
            url_plan(1, &a, "\"v1\""),
            unchanged_reply(&a, "\"v1\""),
            failed(Some("changed"), "the image at this URL is not the one that was planned"),
            unchanged_reply(&b, "\"v2\""),
        ])
        .await;
        let w = workers(&[&addr]);
        let recs = one_url();
        plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let second = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        // a later turn stored the plan of the file now at the URL before this turn's pull was answered
        let (key, mut newer) = remembered("https://example.invalid/a.png", false, "\"v2\"");
        newer.sha = b.clone();
        w.origins.lock().unwrap().put(key, newer);
        let src = PulledImages::new(w.clone(), recs.clone(), second, PT);
        let e = src.pixels(0).await.unwrap_err();
        assert!(e.contains("changed while the request ran"), "{e}");
        let next = plan_images(&w, &recs, PT, 614_400, None).await;
        let calls = sent.lock().unwrap().clone();
        assert_eq!(calls.last().unwrap()["revalidate"]["sha"], json!(b), "the newer entry stayed: the next turn asks about it: {}", calls.last().unwrap());
        assert!(next.is_ok(), "{next:?}");
    }

    /// What a pull made from a plan with no hash asks to forget it unconditionally, and one with a hash only while it is that file.
    #[test]
    fn forgetting_an_origin_by_its_hash_or_not() {
        let w = Workers::new(None);
        let record = json!({"url": "https://example.invalid/a.png"});
        let planned = Planned { rows: 184, hash: 1, grid: (39, 39), bytes: 10, width: 600, height: 400, url_bytes: None, raw_len: None, url_sha: None, pixel_charge: 0, sha: None };
        let seen = Seen { etag: None, last_modified: None, sha: "a".repeat(64), keep: Some(Keep::Plan), rules: Some(RULES) };
        w.remember_origin(&record, Some(&seen), &planned, false);
        w.forget_origin_if(&record, &"b".repeat(64));
        assert!(w.origin_of(&record, false).is_some(), "another file's hash: the entry stays");
        w.forget_origin_if(&record, &"a".repeat(64));
        assert!(w.origin_of(&record, false).is_none(), "its own hash: forgotten");
        w.remember_origin(&record, Some(&seen), &planned, false);
        w.forget_origin(&record);
        assert!(w.origin_of(&record, false).is_none(), "no hash to go by: forgotten whatever it holds");
    }

    fn remembered(url: &str, low: bool, tag: &str) -> ((String, bool), Origin) {
        let planned = Planned { rows: 184, hash: 1, grid: (39, 39), bytes: 10, width: 600, height: 400, url_bytes: None, raw_len: None, url_sha: None, pixel_charge: 0, sha: None };
        ((url.to_string(), low), Origin { etag: Some(tag.to_string()), last_modified: None, sha: "a".repeat(64), planned, leased: false, keep: Keep::Plan, rules: Some(RULES) })
    }

    /// What is remembered of origins is bounded: by the number of images and by the bytes of their text, the least recently used going
    /// first, and what is read counts as used.
    #[test]
    fn the_remembered_origins_are_bounded_and_the_least_recently_used_goes_first() {
        let at = |n: usize| remembered(&format!("https://example.invalid/{n}"), false, "x");
        let mut o = Origins::with_caps(3, usize::MAX);
        for n in 0..3 {
            let (k, v) = at(n);
            o.put(k, v);
        }
        assert!(o.get(&at(0).0).is_some(), "read: 0 is the most recently used now, 1 the least");
        let (k, v) = at(3);
        o.put(k, v);
        assert_eq!(o.len(), 3);
        assert!(o.get(&at(1).0).is_none(), "the least recently used went");
        assert!(o.get(&at(0).0).is_some() && o.get(&at(2).0).is_some() && o.get(&at(3).0).is_some());
        // the bytes: room for two and a half entries holds two
        let (k, v) = at(0);
        let cost = Origins::cost(&k, &v);
        let mut b = Origins::with_caps(100, 2 * cost + cost / 2);
        for n in 0..3 {
            let (k, v) = at(n);
            b.put(k, v);
        }
        assert_eq!(b.len(), 2, "the third did not fit: the oldest went");
        assert!(b.get(&at(0).0).is_none() && b.get(&at(1).0).is_some() && b.get(&at(2).0).is_some());
        // an image put again is one entry, counted once; forgetting it gives its bytes back
        let (k, v) = at(2);
        b.put(k.clone(), v);
        assert_eq!(b.len(), 2);
        b.forget(&k);
        b.forget(&k);
        assert_eq!(b.len(), 1);
        let (k1, v1) = at(1);
        b.forget(&k1);
        assert_eq!((b.len(), b.bytes), (0, 0), "nothing counted for nothing held");
        b.put(k1, v1);
        assert_eq!(b.bytes, cost);
        // low and original of one URL are two entries
        let (lo, lv) = remembered("https://example.invalid/0", true, "x");
        let (hi, hv) = remembered("https://example.invalid/0", false, "x");
        let mut two = Origins::with_caps(10, usize::MAX);
        two.put(lo, lv);
        two.put(hi, hv);
        assert_eq!(two.len(), 2);
        // the stated caps
        assert_eq!((MAX_ORIGINS, MAX_ORIGIN_BYTES), (4096, 16 << 20));
    }

    /// A refresh changes an entry only while it holds the content it was asked about, and its bytes are counted again.
    #[test]
    fn a_refresh_applies_only_to_the_entry_it_was_asked_about() {
        let (k, v) = remembered("https://example.invalid/a.png", false, "v1");
        let mut o = Origins::with_caps(10, usize::MAX);
        o.put(k.clone(), v.clone());
        o.refresh(&k, &"b".repeat(64), Some("\"other\"".to_string()), None, Keep::NoStale);
        assert_eq!(o.get(&k).unwrap().etag.as_deref(), Some("v1"), "another content: untouched");
        let before = o.bytes;
        o.refresh(&k, &v.sha, Some("a-much-longer-validator".to_string()), Some("Sat".to_string()), Keep::NoStale);
        let now = o.get(&k).unwrap();
        assert_eq!((now.etag.as_deref(), now.last_modified.as_deref(), now.keep), (Some("a-much-longer-validator"), Some("Sat"), Keep::NoStale));
        assert!(o.bytes > before && o.len() == 1, "counted again, still one entry");
        o.forget(&k);
        o.refresh(&k, &v.sha, None, None, Keep::Plan);
        assert_eq!((o.len(), o.bytes), (0, 0), "a forgotten entry is not brought back");
    }

    /// What a worker's "origin" says is read with care: a hash of 64 lowercase hex digits, validators of visible ASCII, a known word.
    #[test]
    fn the_origin_a_worker_says_is_read_with_care() {
        let sha = "a".repeat(64);
        let seen = seen_of(&json!({"origin": {"sha": sha, "etag": "W/\"x\"", "last_modified": STAMP, "keep": "no_stale", "rules": 3}})).unwrap();
        assert_eq!((seen.etag.as_deref(), seen.last_modified.as_deref(), seen.keep, seen.rules), (Some("W/\"x\""), Some(STAMP), Some(Keep::NoStale), Some(3)));
        let seen = seen_of(&json!({"origin": {"sha": sha, "etag": "x\r\nInjected: 1", "last_modified": "é", "keep": "whatever"}})).unwrap();
        assert_eq!((seen.etag, seen.last_modified, seen.keep, seen.rules), (None, None, None, None), "unclean validators, an unknown word, no rules");
        assert!(seen_of(&json!({"origin": {"sha": "A".repeat(64)}})).is_none() && seen_of(&json!({"origin": {"sha": "ab"}})).is_none() && seen_of(&json!({})).is_none());
        assert_eq!([Keep::parse("plan"), Keep::parse("no_stale"), Keep::parse("none"), Keep::parse("keep")], [Some(Keep::Plan), Some(Keep::NoStale), Some(Keep::Nothing), None]);
    }

    /// The host a URL is read from, for the hosts found out of reach: authority only, no user, lower case, the port kept.
    #[test]
    fn the_host_of_a_url_is_its_authority_alone() {
        assert_eq!(host_of("https://Example.INVALID/a.png").as_deref(), Some("example.invalid"));
        assert_eq!(host_of("http://user:pw@host.test:8080/x?y#z").as_deref(), Some("host.test:8080"));
        assert_eq!(host_of("https://h?x").as_deref(), Some("h"));
        assert_eq!(host_of("https://h#x").as_deref(), Some("h"));
        assert_eq!((host_of("no host"), host_of("https:///a")), (None, None));
    }

    #[test]
    fn the_vision_kinds() {
        assert_eq!(VisionKind::parse("container"), Some(VisionKind::Container));
        assert_eq!(VisionKind::parse("engine"), Some(VisionKind::Engine));
        assert_eq!(VisionKind::parse("Engine"), None);
    }
}
