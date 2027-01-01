//! Tables written ahead (ahead.rs): the real router against the mock engine, which takes the texts as the engine's contract says and sends what
//! they bring in long steps. The client gets the same words with and without them.

use super::*;
use crate::mock::{MockConfig, Seen};
use crate::protocol::VERSION_NEWEST;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

async fn chat(addr: std::net::SocketAddr, user: &str) -> String {
    let body = json!({"messages": [{"role": "user", "content": user}], "thinking": {"type": "disabled"}, "max_tokens": 9000}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(Duration::from_secs(60), s.read_to_end(&mut got)).await.expect("an answer").unwrap();
    let text = String::from_utf8_lossy(&got).to_string();
    let v: Value = serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap_or_else(|e| panic!("{e}: {text}"));
    v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_written_ahead_changes_the_steps_and_no_word() {
    let tok = Arc::new(crate::tokenizer::synthetic::tokenizer());
    let socket = crate::testsock::sock("ahead");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mock = tokio::spawn(crate::mock::run(MockConfig { socket: socket.clone(), tok: tok.clone(), delay: Duration::from_millis(1), prefill_tok_per_s: 0.0, max_context: 1 << 20,
        version: VERSION_NEWEST, seen: Some(seen.clone()), ablit_slots: 4, lease_max: crate::mock::MOCK_LEASES }));
    let engine = EngineClient::start(socket.clone());
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some());
    let app = App::new(ServerConfig { loop_guard: None, ..super::tests::cfg() }, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
    let rows: Vec<(usize, usize)> = (0..40).map(|i| (1000 + i * 13 % 97, i * i * 7 % 501)).collect();
    let csv: String = rows.iter().map(|(a, b)| format!("{a},{b}\n")).collect();
    let mut json: Vec<String> = rows.iter().map(|(a, b)| format!("{{\"b\": {b}, \"a\": {a}}},\n")).collect();
    json[20] = "{\"b\": \"not known\", \"a\": 0},\n".into(); // one place where the table is not the source's
    let want = json.concat();
    let user = format!("{csv}\nMOCK_RAW {want}");
    let counts = || {
        let s = seen.lock().unwrap();
        (s.iter().filter(|x| matches!(x, Seen::Ahead { .. })).count(), s.iter().filter_map(|x| if let Seen::Long { ids, .. } = x { Some(*ids) } else { None }).sum::<usize>())
    };
    assert_eq!(app.engine.drafts().command("off"), "off");
    let without = chat(addr, &user).await;
    assert_eq!((without.trim_end(), counts()), (want.trim_end(), (0, 0)), "off: no text goes");
    assert_eq!(app.engine.drafts().command("ahead"), "ahead");
    let with = chat(addr, &user).await;
    assert_eq!(with, without, "the same words");
    let (texts, long) = counts();
    assert!((1..=4).contains(&texts) && long > 300, "{texts} texts brought {long} ids");
    server.abort();
    mock.abort();
    let _ = std::fs::remove_file(&socket);
}
