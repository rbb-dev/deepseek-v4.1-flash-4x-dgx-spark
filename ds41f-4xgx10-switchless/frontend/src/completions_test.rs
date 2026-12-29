//! Raw prompts: requests, sessions, and the routes against the mock engine.
use super::*;
use crate::server::recipe_test::{self, post, rig};
use crate::server::tests::cfg;

fn tok() -> crate::tokenizer::Tokenizer {
    crate::tokenizer::synthetic::tokenizer()
}

fn arc(v: impl IntoIterator<Item = u32>) -> Arc<Vec<u32>> {
    Arc::new(v.into_iter().collect())
}

#[test]
fn what_a_request_may_say() {
    let (c, t) = (cfg(), tok());
    let read = |v: Value| ask(&v, &c, &t);
    let a = read(json!({"prompt": [5, 6, 7]})).unwrap();
    assert_eq!((a.raw.ids.as_slice(), a.max_tokens, a.stream, a.echo, a.logprobs), (&[5, 6, 7][..], 16, false, false, None));
    assert_eq!(read(json!({"prompt": [[5, 6, 7]]})).unwrap().raw, a.raw, "a list of one prompt");
    let text = read(json!({"prompt": "abc"})).unwrap();
    assert_eq!(*text.raw.ids, t.encode("abc"));
    assert_eq!(read(json!({"prompt": ["abc"]})).unwrap().raw, text.raw);
    let all = read(json!({"prompt": "abc", "max_tokens": 8, "ignore_eos": true, "temperature": 0, "stream": true, "stream_options": {"include_usage": true}, "cache_salt": "x", "stop": "z",
                          "top_k": -1, "seed": 3, "logprobs": 2, "n": 1, "best_of": 1, "add_special_tokens": false, "suffix": null})).unwrap();
    assert_eq!((all.max_tokens, all.ignore_eos, all.temperature, all.stream, all.include_usage, all.top_k, all.seed, all.logprobs), (8, true, 0., true, true, 0, Some(3), Some(2)));
    assert_eq!((all.raw.salt.as_deref(), all.stops), (Some("x"), vec!["z".to_string()]));
    let vocab = t.vocab_size();
    for (body, why) in [
        (json!({}), "prompt is missing"),
        (json!({"prompt": ""}), "empty"),
        (json!({"prompt": []}), "empty"),
        (json!({"prompt": ["a", "b"]}), "one prompt"),
        (json!({"prompt": [[1], [2]]}), "one prompt"),
        (json!({"prompt": [1, "a"]}), "one prompt"),
        (json!({"prompt": [vocab]}), "no token id"),
        (json!({"prompt": [-1]}), "no token id"),
        (json!({"prompt": [1.5]}), "no token id"),
        (json!({"prompt": 5}), "must be a text"),
        (json!({"prompt": "a", "n": 2}), "one reply"),
        (json!({"prompt": "a", "suffix": "b"}), "suffix"),
        (json!({"prompt": "a", "echo": true, "logprobs": 1, "stream": true}), "not as a stream"),
        (json!({"prompt": "a", "prompt_logprobs": 0}), "echo with logprobs"),
        (json!({"prompt": "a", "max_tokens": 0}), "max_tokens"),
        (json!({"prompt": "a", "temperature": 3}), "temperature"),
        (json!({"prompt": "a", "stream": 1}), "stream"),
    ] {
        let e = read(body.clone()).expect_err(&body.to_string());
        assert!(e.contains(why), "{body}: {e}");
    }
}

#[test]
fn which_session_a_prompt_gets() {
    let mut s = RawSessions::default();
    let p = arc(0..1000);
    let (one, base, gone) = s.take(&p, &None, 0);
    assert_eq!((base, gone.len(), one >> 63), (0, 0, 1), "the first starts from nothing, under a number no conversation has");
    let (two, base, _) = s.take(&p, &None, 0);
    assert!(two != one && base == one, "the same prompt while the first still runs: a session of its own that starts from it");
    s.give_back(two);
    s.give_back(one);
    let (again, base, _) = s.take(&p, &None, 0);
    assert!((again == one || again == two) && base == 0, "sent again: a session that holds it");
    s.give_back(again);
    let (longer, base, _) = s.take(&arc(0..1200), &None, 0);
    assert!((longer == one || longer == two) && base == 0, "a prompt that goes on from it: its session");
    s.give_back(longer);
    let (fork, base, _) = s.take(&arc((0..500).chain(5000..5400)), &None, 0);
    assert!(fork != one && fork != two && base != 0, "a prompt that leaves it half way starts from it and leaves it as it is");
    assert_eq!(s.take(&arc((0..63).chain(9000..9400)), &None, 0).1, 0, "63 ids in common are not worth a name");
    assert_eq!(s.take(&p, &Some("salt".into()), 0).1, 0, "another cache_salt shares nothing");
    assert_eq!(s.take(&p, &None, 1).1, 0, "another variant shares nothing");
}

#[test]
fn old_prompts_make_room_and_running_ones_stay() {
    let mut s = RawSessions::default();
    let running = s.take(&arc(0..100), &None, 0).0;
    let mut first = 0;
    for k in 1..RAW_SESSIONS as u32 {
        let id = s.take(&arc(k * 1000..k * 1000 + 100), &None, 0).0;
        s.give_back(id);
        first = if k == 1 { id } else { first };
    }
    let (_, _, gone) = s.take(&arc(900_000..900_100), &None, 0);
    assert_eq!(gone, [first], "the oldest that does not run goes");
    assert!(s.entries.iter().any(|e| e.session == running));
    let (_, _, gone) = s.take(&arc(0..RAW_IDS as u32), &None, 0);
    assert_eq!(gone.len(), RAW_SESSIONS - 2, "a prompt that fills the room: all go but the two that run");
}

/// The room holds when a prompt grows and when several end.
#[test]
fn grown_and_ended_prompts_keep_to_the_room() {
    let held = |s: &RawSessions| s.entries.iter().map(|e| e.ids.len()).sum::<usize>();
    let part = |k: u32, n: u32| arc(k << 28..(k << 28) + n);
    let mut s = RawSessions::default();
    let first = (0..3).map(|k| s.take(&part(k, 1000), &None, 0).0).collect::<Vec<_>>();
    first.iter().for_each(|&id| assert!(s.give_back(id).is_empty()));
    let gone: Vec<u64> = (0..3).flat_map(|k| {
        let (id, _, gone) = s.take(&part(k, 3 << 20), &None, 0);
        assert_eq!(id, first[k as usize], "it goes on in its session");
        gone.into_iter().chain(s.give_back(id)).collect::<Vec<_>>()
    }).collect();
    assert!(held(&s) <= RAW_IDS && gone == first[..1], "the longest unused went: {gone:?}, {} ids held", held(&s));

    let mut s = RawSessions::default();
    let ids: Vec<u64> = (0..3).map(|k| s.take(&part(k, 3 << 20), &None, 0).0).collect();
    assert!(held(&s) > RAW_IDS, "all run: none can go");
    assert_eq!(s.give_back(ids[1]), [ids[1]], "the first that ends makes the room");
    assert!(s.give_back(ids[0]).is_empty() && s.give_back(ids[2]).is_empty() && held(&s) <= RAW_IDS);
}

/// The base of a running prompt stays until it ends.
#[test]
fn the_base_of_a_running_prompt_stays() {
    let part = |k: u32, n: u32| arc(k << 28..(k << 28) + n);
    let mut s = RawSessions::default();
    let base = s.take(&part(0, 3 << 20), &None, 0).0;
    s.give_back(base);
    let (fork, from, _) = s.take(&arc((0..1 << 20).chain(5 << 28..(5 << 28) + 1000)), &None, 0);
    assert_eq!(from, base);
    let others: Vec<u64> = (1..3).map(|k| s.take(&part(k, 3 << 20), &None, 0).0).collect();
    assert_eq!(s.give_back(others[0]), [others[0]], "the room is made elsewhere");
    assert!(s.entries.iter().any(|e| e.session == base));
    s.give_back(fork);
    s.give_back(others[1]);
    assert_eq!(s.take(&part(3, 3 << 20), &None, 0).2, [base], "the fork has ended: the longest unused goes");
}

/// Ids arrive as they were sent.
#[tokio::test]
async fn ids_go_to_the_engine_as_they_are() {
    let r = rig("raw-ids", None, false).await;
    let t = &r.app.tok;
    let a = t.encode("a")[0];
    let ids: Vec<u32> = std::iter::repeat_n(a, 300).collect();
    let body = json!({"model": "m", "prompt": ids, "max_tokens": 8, "ignore_eos": true, "temperature": 0});
    let (status, text) = post(r.addr, "/v1/completions", &body, &[]).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(status, 200, "{text}");
    assert_eq!((v["object"].as_str(), v["choices"][0]["finish_reason"].as_str()), (Some("text_completion"), Some("length")), "{v}");
    assert_eq!((v["usage"]["prompt_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64()), (Some(300), Some(8)), "{v}");
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0, "{v}");
    assert!(!v["choices"][0]["text"].as_str().unwrap().is_empty(), "{v}");
    let sent = |r: &recipe_test::Rig| -> Vec<(u64, u64, Vec<u32>)> {
        r.seen.lock().unwrap().iter().filter_map(|s| if let crate::mock::Seen::Submit { session, base, ids, prefix: None, .. } = s { Some((*session, *base, ids.clone())) } else { None }).collect()
    };
    assert_eq!(sent(&r).last().unwrap().2, ids, "the engine reads the ids that were sent");
    // sent again: the same session
    let (_, text) = post(r.addr, "/v1/completions", &body, &[]).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert!(v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() >= 299, "{v}");
    let s = sent(&r);
    assert_eq!((s.len(), s[0].0), (2, s[1].0), "one session for both");
}

#[tokio::test]
async fn a_stream_and_its_errors() {
    let r = rig("raw-stream", None, false).await;
    let body = json!({"prompt": "abc", "max_tokens": 6, "ignore_eos": true, "stream": true, "stream_options": {"include_usage": true}, "logprobs": 2, "echo": false});
    let (status, text) = post(r.addr, "/v1/completions", &body, &[]).await;
    assert_eq!(status, 200, "{text}");
    let data: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(data.last(), Some(&"[DONE]"), "{text}");
    let parts: Vec<Value> = data[..data.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
    let usage = parts.last().unwrap();
    assert_eq!((usage["choices"].as_array().unwrap().len(), usage["usage"]["completion_tokens"].as_u64()), (0, Some(6)), "{usage}");
    assert_eq!(parts[parts.len() - 2]["choices"][0]["finish_reason"], "length", "{text}");
    let n: usize = parts.iter().filter_map(|p| p["choices"][0]["logprobs"]["tokens"].as_array()).map(Vec::len).sum();
    assert_eq!(n, 6, "a log-probability for every token: {text}");
    let whole: String = parts.iter().filter_map(|p| p["choices"][0]["text"].as_str()).collect();
    let mut again = body.clone();
    again["stream"] = json!(false);
    let (_, text) = post(r.addr, "/v1/completions", &again, &[]).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["choices"][0]["text"], whole.as_str(), "whole and streamed say the same");
    assert_eq!(v["choices"][0]["logprobs"]["tokens"].as_array().unwrap().len(), 6, "{v}");
    for (bad, why) in [(json!({"prompt": "a", "prompt_logprobs": 0}), "echo with logprobs"), (json!({"max_tokens": 4}), "prompt is missing")] {
        let (status, text) = post(r.addr, "/v1/completions", &bad, &[]).await;
        assert!(status == 400 && text.contains(why), "{status} {text}");
    }
    let (status, text) = post(r.addr, "/v1/completions", &json!({"prompt": "abc", "echo": true, "max_tokens": 2}), &[]).await;
    assert!(status == 200 && serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["text"].as_str().unwrap().starts_with("abc"), "echo gives the prompt first: {text}");
}

#[tokio::test]
async fn tokens_and_back() {
    let r = rig("raw-tokenize", Some("k"), false).await;
    let key = [("authorization", "Bearer k")];
    for path in ["/tokenize", "/detokenize", "/v1/completions"] {
        assert_eq!(post(r.addr, path, &json!({"prompt": "abc", "tokens": [1]}), &[]).await.0, 401, "{path} asks for the key");
    }
    let (status, text) = post(r.addr, "/tokenize", &json!({"model": "m", "prompt": "abc abc", "add_special_tokens": false}), &key).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    let want = r.app.tok.encode("abc abc");
    assert_eq!((status, v["count"].as_u64(), &v["tokens"]), (200, Some(want.len() as u64), &json!(want)), "{v}");
    let (status, text) = post(r.addr, "/detokenize", &json!({"tokens": want}), &key).await;
    assert_eq!((status, serde_json::from_str::<Value>(&text).unwrap()["prompt"].as_str()), (200, Some("abc abc")), "{text}");
    assert_eq!(post(r.addr, "/tokenize", &json!({"messages": []}), &key).await.0, 400);
    assert_eq!(post(r.addr, "/detokenize", &json!({"tokens": ["a"]}), &key).await.0, 400);
}

/// echo with logprobs.
#[tokio::test]
async fn a_scored_prompt() {
    let r = rig("raw-score", None, false).await;
    let body = json!({"prompt": "abc abc", "echo": true, "logprobs": 1, "max_tokens": 1, "temperature": 0});
    let n = r.app.tok.encode("abc abc").len();
    for _ in 0..2 {
        let (status, text) = post(r.addr, "/v1/completions", &body, &[]).await;
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!((status, v["usage"]["prompt_tokens"].as_u64(), v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64()), (200, Some(n as u64), Some(0)), "{v}");
        let lp = &v["choices"][0]["logprobs"];
        for k in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
            assert_eq!(lp[k].as_array().unwrap().len(), n + 1, "{k}: the prompt's and one of the reply: {v}");
        }
        assert!(lp["token_logprobs"][0].is_null(), "nothing comes before the first: {v}");
        // the mock's values
        assert_eq!((1..n).map(|i| lp["token_logprobs"][i].as_f64().unwrap()).collect::<Vec<_>>(), (1..n).map(|i| -(i as f64) / 8.).collect::<Vec<_>>(), "{v}");
        assert!(lp["top_logprobs"][0].is_null(), "{v}");
        for i in 1..n {
            assert_eq!(lp["top_logprobs"][i], json!({(lp["tokens"][i].as_str().unwrap()): -(i as f32) / 16.}), "{v}");
        }
        assert!(lp["token_logprobs"][n].as_f64().is_some() && v["choices"][0]["text"].as_str().unwrap().starts_with("abc abc"), "{v}");
    }
    let subs: Vec<(u64, u32)> = r.seen.lock().unwrap().iter().filter_map(|s| if let crate::mock::Seen::Submit { session, flags, .. } = s { Some((*session, *flags)) } else { None }).collect();
    assert!(subs.len() == 2 && subs[0].0 != subs[1].0, "a session each: {subs:?}");
    assert!(subs.iter().all(|s| s.1 & (crate::protocol::FLAG_PROMPT_LP | crate::protocol::FLAG_KEEP) == crate::protocol::FLAG_PROMPT_LP), "scored and not kept: {subs:?}");
}

/// The end token is in the lists, not in the text.
#[tokio::test]
async fn the_end_token_is_listed() {
    let r = rig("raw-end", None, false).await;
    let (status, text) = post(r.addr, "/v1/completions", &json!({"prompt": "abc", "max_tokens": 4000, "temperature": 0, "logprobs": 1}), &[]).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((status, v["choices"][0]["finish_reason"].as_str()), (200, Some("stop")), "{v}");
    let tokens = v["choices"][0]["logprobs"]["tokens"].as_array().unwrap();
    let eos = r.app.engine.info().unwrap().eos_id;
    let end = String::from_utf8_lossy(r.app.tok.token_bytes(eos)).into_owned();
    assert_eq!((tokens.last().unwrap().as_str(), tokens.iter().filter(|t| t.as_str() == Some(&end)).count()), (Some(end.as_str()), 1), "{v}");
    assert_eq!(v["choices"][0]["logprobs"]["token_logprobs"].as_array().unwrap().len(), tokens.len(), "{v}");
    assert!(!v["choices"][0]["text"].as_str().unwrap().contains(&end), "{v}");
}

/// A character cut over several tokens counts once.
#[test]
fn offsets_count_characters() {
    let t = tok();
    for text in ["abc", "aé b", "a😀b 😀", "漢字 abc"] {
        let ids = t.encode(text);
        assert_eq!(ids.iter().map(|&i| chars(&t, i)).sum::<usize>(), text.chars().count(), "{text}: {ids:?}");
    }
}

/// A prompt longer than the context is refused.
#[tokio::test]
async fn a_prompt_too_long_takes_no_place() {
    let r = rig("raw-long", None, false).await;
    let a = r.app.tok.encode("a")[0];
    let ctx = r.app.engine.info().unwrap().max_context as usize;
    let (status, text) = post(r.addr, "/v1/completions", &json!({"prompt": vec![a; ctx + 1], "max_tokens": 1}), &[]).await;
    assert_eq!(status, 400, "{}", &text[..text.len().min(300)]);
    assert!(r.app.raw_sessions.lock().unwrap().entries.is_empty(), "no session was made for it");
}
