//! A client that leaves ends its request on the engine: the real router (`stream()` and `chat()`) against a
//! fake engine on a local socket, a real TCP client that is closed while the engine says nothing, and the
//! cancel frame the engine side must then receive.

use super::*;
use crate::protocol::{read_frame, Done, DoneReason, Frame, HelloEngine, VERSION};
use tokio::io::AsyncReadExt;
use std::path::PathBuf;
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpStream, UnixListener};

/// How long a streaming request may take to be cancelled after its client closed. hyper sees the closed
/// connection at once; the fallback is the keep-alive write failing (KEEP_ALIVE, twice: the first write to a
/// closed peer is answered with a reset, the second fails), plus slack.
const STREAM_BOUND: Duration = Duration::from_secs(12);
/// A non-streaming request is dropped with its handler future when hyper sees the connection close.
const CHAT_BOUND: Duration = Duration::from_secs(3);

/// A rank-0 stand-in that never answers a request: it reports the req_id of every SUBMIT and CANCEL it reads.
struct FakeEngine {
    path: PathBuf,
    submits: mpsc::UnboundedReceiver<u64>,
    cancels: mpsc::UnboundedReceiver<u64>,
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// With `answer`, the stand-in ends every SUBMIT at once with a DONE of that reason and text (the engine's refusal of a frame over its limit).
fn fake_engine_with(tag: &str, vocab: usize, answer: Option<(DoneReason, String)>) -> FakeEngine {
    let path = crate::testsock::sock(&format!("cancel-{tag}"));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    let (stx, submits) = mpsc::unbounded_channel();
    let (ctx, cancels) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else { return };
            let (mut rd, mut wr) = stream.into_split();
            let hello = HelloEngine {
                version: VERSION,
                max_context: 1 << 20,
                vocab_size: vocab as u32,
                eos_id: 1,
                max_sessions: 64,
                keep_positions: 1 << 20,
                name: "fake".into(),
            };
            if wr.write_all(&Frame::HelloEngine(hello).encode()).await.is_err() {
                continue;
            }
            // `wr` stays open until the front-end closes: dropping it would end the connection
            while let Ok(Some((ty, p))) = read_frame(&mut rd).await {
                match Frame::decode(ty, &p, |_| 0) {
                    Ok(Frame::Submit(s)) => {
                        let _ = stx.send(s.req_id);
                        if let Some((reason, text)) = &answer {
                            let done = Done { req_id: s.req_id, reason: *reason, prompt_tokens: 0, cached_tokens: 0, completion_tokens: 0, queue_us: 0,
                                              prefill_us: 0, decode_us: 0, error: text.clone(), tail: None };
                            if wr.write_all(&Frame::Done(done).encode()).await.is_err() {
                                break;
                            }
                        }
                    }
                    Ok(Frame::Cancel { req_id }) => {
                        let _ = ctx.send(req_id);
                    }
                    _ => {}
                }
            }
        }
    });
    FakeEngine { path, submits, cancels }
}

/// The front-end over a local TCP port, connected to a fresh fake engine.
async fn rig(tag: &str) -> (Arc<App>, std::net::SocketAddr, FakeEngine, tokio::task::JoinHandle<()>) {
    rig_with(tag, None, super::tests::cfg()).await
}

async fn rig_with(tag: &str, answer: Option<(DoneReason, String)>, cfg: ServerConfig) -> (Arc<App>, std::net::SocketAddr, FakeEngine, tokio::task::JoinHandle<()>) {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let fake = fake_engine_with(tag, tok.vocab_size(), answer);
    let engine = EngineClient::start(fake.path.clone());
    assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some(), "the front-end did not connect to the fake engine");
    let app = App::new(cfg, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    (app, addr, fake, server)
}

async fn post(addr: std::net::SocketAddr, stream: bool) -> TcpStream {
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "stream": stream}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    s
}

async fn next_id(rx: &mut mpsc::UnboundedReceiver<u64>, within: Duration, what: &str) -> u64 {
    tokio::time::timeout(within, rx.recv()).await.unwrap_or_else(|_| panic!("{what}: nothing within {within:?}")).expect("fake engine ended")
}

/// Open a request, wait until the engine has it, close the client, and require the engine to be sent the
/// cancel for that very request id within `bound`; then the gate must count the request out.
async fn client_leaves(tag: &str, stream: bool, bound: Duration) {
    let (app, addr, mut fake, server) = rig(tag).await;
    let client = post(addr, stream).await;
    let req_id = next_id(&mut fake.submits, Duration::from_secs(5), "submit").await;
    assert!(app.gate.status(true).contains("in_flight 1"), "{}", app.gate.status(true));
    drop(client);
    let t = Instant::now();
    let got = next_id(&mut fake.cancels, bound, "cancel after the client closed").await;
    assert_eq!(got, req_id, "the cancel names another request");
    eprintln!("{tag}: cancel after {:?}", t.elapsed());
    for _ in 0..50 {
        if app.gate.status(true).contains("in_flight 0") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(app.gate.status(true).contains("in_flight 0"), "the request stays counted: {}", app.gate.status(true));
    // the end is named the client's (the engine's run is then cancelled by the front, which the engine reports as
    // "cancelled": the line tells the two apart)
    let mut ends = [0u64; 4];
    for _ in 0..100 {
        ends = std::array::from_fn(|i| app.ends[i].load(Ordering::Relaxed));
        if ends.iter().sum::<u64>() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(ends, [1, 0, 0, 0], "one end, by the client");
    server.abort();
}

/// Control: a cancel sent by the front-end's engine client reaches the fake engine's channel, so a
/// silent channel in the tests below means no cancel was sent.
#[tokio::test]
async fn the_fake_engine_sees_a_cancel() {
    let (app, _addr, mut fake, server) = rig("null").await;
    app.engine.cancel(4242);
    assert_eq!(next_id(&mut fake.cancels, Duration::from_secs(2), "direct cancel").await, 4242);
    server.abort();
}

/// A streaming request whose engine says nothing: the client closing must cancel it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn closed_streaming_client_cancels_its_request() {
    client_leaves("stream", true, STREAM_BOUND).await;
}

/// The same for a non-streaming request, which lives in the handler future.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn closed_non_streaming_client_cancels_its_request() {
    client_leaves("chat", false, CHAT_BOUND).await;
}

/// What the stand-in below was sent.
#[derive(Debug, PartialEq, Clone)]
enum Sent {
    Submit { req_id: u64, session: u64, base: u64, prefix: Option<(u64, u32)>, ids: usize },
    Release(u64),
}

/// A rank-0 stand-in that reads a request's prompt and writes nothing. A cancel ends it: DONE with what it holds, `read` of the
/// prompt's ids (None: it never began, no tail). `late`: the first one's DONE comes behind the next SUBMIT.
fn engine_that_reads(tag: &str, vocab: usize, read: Option<fn(usize) -> usize>, mut late: bool) -> (PathBuf, mpsc::UnboundedReceiver<Sent>) {
    let path = crate::testsock::sock(&format!("leaves-{tag}"));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let Ok((stream, _)) = listener.accept().await else { return };
        let (mut rd, mut wr) = stream.into_split();
        let hello = HelloEngine { version: crate::protocol::VERSION_PREFIX, max_context: 1 << 20, vocab_size: vocab as u32, eos_id: 1, max_sessions: 64, keep_positions: 1 << 20, name: "fake".into() };
        wr.write_all(&Frame::HelloEngine(hello).encode()).await.unwrap();
        let mut prompts = std::collections::HashMap::new();
        let mut held: Option<Done> = None;
        while let Ok(Some((ty, p))) = read_frame(&mut rd).await {
            match Frame::decode(ty, &p, |_| 0) {
                Ok(Frame::Submit(s)) => {
                    prompts.insert(s.req_id, s.prefix.map_or(0, |x| x.1 as usize) + s.prompt.len());
                    let _ = tx.send(Sent::Submit { req_id: s.req_id, session: s.session_id, base: s.base_session_id, prefix: s.prefix, ids: s.prompt.len() });
                    if let Some(done) = held.take() {
                        wr.write_all(&Frame::Done(done).encode()).await.unwrap();
                    }
                }
                Ok(Frame::Cancel { req_id }) => {
                    let n = prompts[&req_id];
                    let tail = read.map(|f| crate::protocol::DoneTail { epoch: 7, n_hist: f(n) as u32 });
                    let done = Done { req_id, reason: DoneReason::Cancelled, prompt_tokens: n as u32, cached_tokens: 0, completion_tokens: 0, queue_us: 0, prefill_us: 0, decode_us: 0, error: String::new(), tail };
                    if std::mem::take(&mut late) {
                        held = Some(done);
                    } else {
                        wr.write_all(&Frame::Done(done).encode()).await.unwrap();
                    }
                }
                Ok(Frame::Release { session_id }) => {
                    let _ = tx.send(Sent::Release(session_id));
                }
                _ => {}
            }
        }
    });
    (path, rx)
}

/// Two clients with one prompt, one after the other, each gone as soon as the engine has the request: what the engine was sent.
async fn twice(tag: &str, read: Option<fn(usize) -> usize>, late: bool) -> Vec<Sent> {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let (path, mut rx) = engine_that_reads(tag, tok.vocab_size(), read, late);
    let engine = EngineClient::start(path.clone());
    assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some(), "the front-end did not connect");
    let app = App::new(super::tests::cfg(), tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    let words: String = (0..3000).map(|i| format!("word{i} ")).collect();
    let body = json!({"messages": [{"role": "user", "content": words}], "stream": false}).to_string();
    let mut seen = Vec::new();
    for turn in 0..2 {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
        loop {
            let x = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.expect("the request did not reach the engine").unwrap();
            let submit = matches!(x, Sent::Submit { .. });
            seen.push(x);
            if submit {
                break;
            }
        }
        drop(s);
        for _ in 0..200 {
            tokio::time::sleep(Duration::from_millis(20)).await;
            if app.gate.status(true).contains("in_flight 0") && app.sessions.lock().unwrap().busy_count() == (late && turn == 0) as usize {
                break;
            }
        }
        assert_eq!(app.sessions.lock().unwrap().busy_count(), (late && turn == 0) as usize, "{tag}: sessions in a request");
    }
    while let Ok(x) = rx.try_recv() {
        seen.push(x);
    }
    server.abort();
    let _ = std::fs::remove_file(path);
    seen
}

/// A client that leaves in the first turn of a conversation: what the engine has read for it stays, and the same prompt again goes on
/// there. Read in part, or not ended yet, the same prompt again names it as its base. A request that never began leaves nothing: its session is let go of.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_was_read_for_a_client_that_left_is_kept() {
    let whole = twice("whole", Some(|n| n - 1), false).await;
    let [Sent::Submit { session, prefix: None, ids, .. }, Sent::Submit { session: again, prefix: Some((7, held)), ids: rest, .. }] = whole[..] else { panic!("read whole: {whole:?}") };
    assert!(again == session && held as usize + rest == ids && rest < 8, "the same conversation goes on at its end: {whole:?}");
    let part = twice("part", Some(|n| n / 2), false).await;
    let [Sent::Submit { session, .. }, Sent::Submit { base, prefix: Some((7, _)), .. }] = part[..] else { panic!("read in part: {part:?}") };
    assert_eq!(base, session, "read in part: the next one names it as its base: {part:?}");
    let soon = twice("soon", Some(|n| n / 2), true).await;
    let [Sent::Submit { session, .. }, Sent::Submit { base, .. }] = soon[..] else { panic!("asked again at once: {soon:?}") };
    assert_eq!(base, session, "asked again before the engine is done with the first: the next one names it too: {soon:?}");
    let none = twice("none", None, false).await;
    let [Sent::Submit { session, .. }, Sent::Release(gone), Sent::Submit { prefix: None, .. }, Sent::Release(_)] = none[..] else { panic!("never begun: {none:?}") };
    assert_eq!(session, gone);
}

/// The engine answers a request whose frame went over its limit with DONE too-large: the front-end answers 413 with the engine's text (the limit),
/// whether or not the client streams; any other engine error stays 500. Control: the same rig with DONE error answers 500.
async fn answer_of(tag: &str, stream: bool, reason: DoneReason) -> String {
    let (_app, addr, _fake, server) = rig_with(tag, Some((reason, "the request is 500 MiB, over the 400 MiB the engine reads in one frame (--frame-stage-mib)".into())),
                                                 super::tests::cfg()).await;
    let mut client = post(addr, stream).await;
    let mut got = Vec::new();
    let mut buf = [0u8; 4096];
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match client.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&got);
                    if text.contains("[DONE]") || (text.contains("\r\n\r\n") && !stream && text.contains("}}")) {
                        break;
                    }
                }
            }
        }
    })
    .await;
    server.abort();
    String::from_utf8_lossy(&got).to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_frame_over_the_engines_limit_is_413() {
    let plain = answer_of("big-chat", false, DoneReason::TooLarge).await;
    assert!(plain.starts_with("HTTP/1.1 413"), "{plain}");
    assert!(plain.contains("--frame-stage-mib") && plain.contains("400 MiB"), "the limit is in the text: {plain}");
    let sse = answer_of("big-stream", true, DoneReason::TooLarge).await;
    assert!(sse.contains("\"code\":413") && sse.contains("400 MiB"), "{sse}");
    let control = answer_of("err-chat", false, DoneReason::Error).await;
    assert!(control.starts_with("HTTP/1.1 500"), "an engine error stays 500: {control}");
}

/// An end the engine makes by itself is named the engine's, with its reason, and the line says who ended a stream in
/// each of the four cases (the words the logs are read by).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_the_engine_makes_is_named_the_engines() {
    let (app, addr, _fake, server) = rig_with("end-engine", Some((DoneReason::Error, "a fault".into())), super::tests::cfg()).await;
    let mut client = post(addr, false).await;
    let mut buf = [0u8; 4096];
    let _ = tokio::time::timeout(Duration::from_secs(5), client.read(&mut buf)).await;
    let mut ends = [0u64; 4];
    for _ in 0..100 {
        ends = std::array::from_fn(|i| app.ends[i].load(Ordering::Relaxed));
        if ends.iter().sum::<u64>() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(ends, [0, 0, 0, 1], "one end, by the engine");
    server.abort();
    let l = end_line(7, 9, Ender::LoopGuard, "a repetition loop", Some(DoneReason::Cancelled));
    assert_eq!(l, "req 7 session 9: stream ended by the loop guard (a repetition loop; the engine's reason: cancelled)");
    assert!(end_line(1, 2, Ender::Client, "it went away", None).contains("stream ended by the client (it went away; the engine's reason: none"));
    assert!(end_line(1, 2, Ender::Front, "a stop string in the answer", Some(DoneReason::Cancelled)).contains("stream ended by the front"));
    assert!(end_line(1, 2, Ender::Engine, "its own end of the run", Some(DoneReason::Stop)).contains("stream ended by the engine (its own end of the run; the engine's reason: stop)"));
}

/// The front-end's governor is switched on by --front-mib and by nothing else, and it never refuses an image request (one user's
/// images never refuse another user's anything; images wait for room instead): with the flag and a process over
/// its limit, an image request is still taken; with 0 (no flag) the governor never runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_governor_runs_when_front_mib_is_set_and_never_refuses_images() {
    let mut on = super::tests::cfg();
    on.front_mib = 1; // 1 MiB: this process is over it
    let (app, _addr, _fake, server) = rig_with("gov-on", None, on).await;
    app.spawn_front_governor(Duration::from_millis(50));
    tokio::time::sleep(Duration::from_millis(500)).await; // ten readings over the limit
    let mut img = super::tests::prepared(1);
    hold_images(&app.image_mem, &mut img);
    assert!(img.image_held.is_some(), "an image request over --front-mib is taken, never refused");
    server.abort();
    let (off, _addr, _fake, server) = rig_with("gov-off", None, super::tests::cfg()).await;
    assert_eq!(off.cfg.front_mib, 0, "the default is off");
    off.spawn_front_governor(Duration::from_millis(50));
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut img = super::tests::prepared(1);
    hold_images(&off.image_mem, &mut img);
    assert!(img.image_held.is_some());
    server.abort();
}

/// With no engine connected, a settings change is refused (503) and nothing changes, so the page never shows a change that went
/// nowhere as applied.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn settings_with_no_engine_are_refused_not_sent() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = crate::testsock::sock("noengine");
    let _ = std::fs::remove_file(&path);
    let mut cfg = super::tests::cfg();
    cfg.dashboard_hosts = vec!["localhost".into()];
    let app = App::new(cfg, tok, EngineClient::start(path));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    let body = json!({"share": 40}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /dashboard/api/v1/settings HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), s.read_to_end(&mut got)).await.expect("an answer").unwrap();
    let text = String::from_utf8_lossy(&got);
    assert!(text.starts_with("HTTP/1.1 503"), "{text}");
    server.abort();
}

/// A settings request refused for one field changes none of them: `{"loop_repair": false, "share": 5}` answers 400 and leaves
/// Loop Repair on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_settings_request_refused_for_one_field_changes_nothing() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = crate::testsock::sock("refused-settings");
    let _ = std::fs::remove_file(&path);
    let mut cfg = super::tests::cfg();
    cfg.loop_repair = true;
    let app = App::new(cfg, tok, EngineClient::start(path));
    assert!(app.repair.on(), "Loop Repair starts on");
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    let body = json!({"loop_repair": false, "share": 5}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /dashboard/api/v1/settings HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), s.read_to_end(&mut got)).await.expect("an answer").unwrap();
    let text = String::from_utf8_lossy(&got);
    assert!(text.starts_with("HTTP/1.1 400"), "share 5 is out of bounds: {text}");
    assert!(app.repair.on(), "the refused request left Loop Repair as it was");
    server.abort();
}


/// A dashboard POST with the wrong or no key is answered at its headers: the body, declared large and never sent, is not waited for
/// (axum reads a `Bytes` body whole before the handler runs, so the key must be checked before it). A right key and a small body still
/// work.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dashboard_post_with_a_wrong_key_is_answered_before_its_body() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = crate::testsock::sock("dash-key-first");
    let _ = std::fs::remove_file(&path);
    let mut cfg = super::tests::cfg();
    cfg.api_key = Some("right-key".into());
    cfg.dashboard_hosts = vec!["localhost".into()];
    let app = App::new(cfg, tok, EngineClient::start(path));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    for route in ["/dashboard/api/v1/settings", "/dashboard/api/v1/fans"] {
        for auth in ["", "authorization: Bearer wrong-key\r\n"] {
            let mut s = TcpStream::connect(addr).await.unwrap();
            let head = format!("POST {route} HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\n{auth}content-length: 40000000\r\n\r\n");
            s.write_all(head.as_bytes()).await.unwrap();
            let mut got = Vec::new();
            tokio::time::timeout(Duration::from_secs(3), s.read_to_end(&mut got)).await.unwrap_or_else(|_| panic!("{route}: no answer without the body")).ok();
            let text = String::from_utf8_lossy(&got);
            assert!(text.starts_with("HTTP/1.1 401"), "{route} {auth:?}: {text}");
        }
    }
    // the right key and a small body still reach the handler (no engine: the settings are refused 503, not 401)
    let body = json!({"share": 40}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /dashboard/api/v1/settings HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\ncontent-type: application/json\r\nauthorization: Bearer right-key\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), s.read_to_end(&mut got)).await.expect("an answer").unwrap();
    let text = String::from_utf8_lossy(&got);
    assert!(text.starts_with("HTTP/1.1 503"), "{text}");
    server.abort();
}

/// A body that stops arriving ends the request, whichever route reads it: the count_tokens route takes its body whole before its handler
/// runs, and a client that sends part of a declared body and then nothing must not hold the connection and the request for ever. The
/// answer comes at the body idle bound; the connection of a client that sends its body in time is served as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_body_that_stops_arriving_ends_the_request() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = crate::testsock::sock("body-stall");
    let _ = std::fs::remove_file(&path);
    let mut cfg = super::tests::cfg();
    cfg.body_idle = Duration::from_secs(1);
    let app = App::new(cfg, tok, EngineClient::start(path));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    for route in ["/v1/messages/count_tokens", "/v1/chat/completions"] {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let head = format!("POST {route} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: 1000\r\n\r\n{{\"model\"");
        s.write_all(head.as_bytes()).await.unwrap();
        let mut got = Vec::new();
        tokio::time::timeout(Duration::from_secs(10), s.read_to_end(&mut got)).await.unwrap_or_else(|_| panic!("{route}: still waiting for the body")).ok();
        let text = String::from_utf8_lossy(&got);
        assert!(text.starts_with("HTTP/1.1 4"), "{route}: {text}");
    }
    server.abort();
}

/// A connection that sends part of a request head and then nothing is closed at the header read timeout, and a client that sends its head
/// whole is served as before. The server is the serve loop the binary runs (`listen::serve`), with a short timeout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_connection_that_does_not_finish_its_head_is_closed() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let path = crate::testsock::sock("head-stall");
    let _ = std::fs::remove_file(&path);
    let app = App::new(super::tests::cfg(), tok, EngineClient::start(path));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(crate::listen::serve(crate::linger::LingerListener::new(l), routes, Duration::from_secs(1), std::future::pending::<()>()));
    // half a head, nothing at all, and one byte (which could start the HTTP/2 preface): each is closed at the timeout
    for sent in [&b"GET /health HTTP/1.1\r\nhost: x\r\n"[..], &b""[..], &b"P"[..]] {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(sent).await.unwrap();
        let mut got = Vec::new();
        let t0 = std::time::Instant::now();
        tokio::time::timeout(Duration::from_secs(8), s.read_to_end(&mut got)).await.unwrap_or_else(|_| panic!("the connection that sent {sent:?} is still open")).ok();
        assert!(t0.elapsed() < Duration::from_secs(6), "{sent:?}: closed after {:?}", t0.elapsed());
    }
    // a whole request on a new connection is answered
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n").await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), s.read_to_end(&mut got)).await.expect("an answer").unwrap();
    assert!(String::from_utf8_lossy(&got).starts_with("HTTP/1.1 "), "{}", String::from_utf8_lossy(&got));
    server.abort();
}

/// The most connections served at once come from the process's open-file limit, less what the process needs for itself and for the
/// connections it is closing.
#[test]
fn the_connection_cap_comes_from_the_open_file_limit() {
    use crate::linger::cap_from_limit;
    assert_eq!(cap_from_limit(Some(1024)), 1024 - 256 - 256);
    assert_eq!(cap_from_limit(Some(1 << 20)), (1 << 20) - 512);
    assert_eq!(cap_from_limit(Some(100)), 64, "never fewer than a floor of 64");
    assert_eq!(cap_from_limit(None), 1 << 16, "no limit named (unlimited): a large bound");
}
