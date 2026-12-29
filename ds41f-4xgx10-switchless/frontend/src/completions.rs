//! `/v1/completions`, `/tokenize` and `/detokenize`: a prompt as it is, with no chat template.
use super::recipe_routes::{off_runtime, send_event, Sent, BIG_BODY, FIRST_EVENT_WAIT};
use super::*;

/// The raw prompts held for reuse, and their ids together.
const RAW_SESSIONS: usize = 16;
const RAW_IDS: usize = 8 << 20;
/// The shortest shared beginning worth a session.
const RAW_SHARED: usize = 64;

struct RawEntry {
    session: u64,
    ids: Arc<Vec<u32>>,
    salt: Option<String>,
    ablit: u8,
    busy: bool,
    /// The session a running prompt starts from (0: none).
    base: u64,
    used: u64,
}

#[derive(Default)]
pub(crate) struct RawSessions {
    entries: Vec<RawEntry>,
    clock: u64,
    next: u64,
}

impl RawSessions {
    /// A session number no conversation has.
    fn number(&mut self) -> u64 {
        self.next = self.next.max(now_secs() << 20) + 1;
        self.next | 1 << 63
    }

    /// The session for a prompt, its base (0: none), and the sessions to release.
    fn take(&mut self, ids: &Arc<Vec<u32>>, salt: &Option<String>, ablit: u8) -> (u64, u64, Vec<u64>) {
        self.clock += 1;
        let used = self.clock;
        let shared = |e: &RawEntry| e.ids.iter().zip(ids.iter()).take_while(|(a, b)| a == b).count();
        let best = self.entries.iter().enumerate().filter(|(_, e)| e.salt == *salt && e.ablit == ablit).map(|(i, e)| (shared(e), i)).max().filter(|&(n, _)| n >= RAW_SHARED);
        if let Some((n, i)) = best {
            let e = &mut self.entries[i];
            // the same prompt, or one that goes on from it
            if !e.busy && n * 10 >= e.ids.len() * 9 {
                (e.ids, e.busy, e.base, e.used) = (ids.clone(), true, 0, used);
                let session = e.session;
                return (session, 0, self.trim());
            }
        }
        let base = best.map_or(0, |(_, i)| self.entries[i].session);
        let session = self.number();
        self.entries.push(RawEntry { session, ids: ids.clone(), salt: salt.clone(), ablit, busy: true, base, used });
        let gone = self.trim();
        (session, base, gone)
    }

    /// Takes out the longest unused above the room, no running prompt or its base.
    fn trim(&mut self) -> Vec<u64> {
        let mut gone = Vec::new();
        while self.entries.len() > RAW_SESSIONS || self.entries.iter().map(|e| e.ids.len()).sum::<usize>() > RAW_IDS {
            let Some(i) = (0..self.entries.len()).filter(|&i| !self.entries.iter().any(|e| e.busy && [e.session, e.base].contains(&self.entries[i].session))).min_by_key(|&i| self.entries[i].used) else { break };
            gone.push(self.entries.swap_remove(i).session);
        }
        gone
    }

    /// The prompt no longer runs; the sessions to release.
    fn give_back(&mut self, session: u64) -> Vec<u64> {
        if let Some(e) = self.entries.iter_mut().find(|e| e.session == session) {
            (e.busy, e.base) = (false, 0);
        }
        self.trim()
    }
}

/// A raw prompt's session, freed on drop.
pub(crate) struct RawLease {
    app: Arc<App>,
    pub(crate) session: u64,
    pub(crate) base: u64,
}

impl RawLease {
    pub(crate) fn new(app: &Arc<App>, raw: &RawPrompt, ablit: u8) -> RawLease {
        let (session, base, gone) = {
            let mut t = app.raw_sessions.lock().unwrap();
            if raw.score { (t.number(), 0, Vec::new()) } else { t.take(&raw.ids, &raw.salt, ablit) }
        };
        for s in gone {
            app.engine.release(s);
        }
        RawLease { app: app.clone(), session, base }
    }
}

impl Drop for RawLease {
    fn drop(&mut self) {
        let gone = self.app.raw_sessions.lock().unwrap().give_back(self.session);
        for s in gone {
            self.app.engine.release(s);
        }
    }
}

/// A prompt given as ids; `salt` is vLLM's `cache_salt`.
#[derive(Clone, Debug, PartialEq)]
pub struct RawPrompt {
    pub ids: Arc<Vec<u32>>,
    pub salt: Option<String>,
    /// The prompt's own log-probabilities are asked for.
    pub score: bool,
}

#[derive(Debug, PartialEq)]
struct Ask {
    raw: RawPrompt,
    echo: bool,
    stream: bool,
    include_usage: bool,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    logprobs: Option<u32>,
    seed: Option<u64>,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    ignore_eos: bool,
}

/// The prompt's ids: from a text or a list of ids.
fn prompt_ids(p: &Value, tok: &crate::tokenizer::Tokenizer) -> Result<Vec<u32>, String> {
    let ids = match p {
        Value::String(s) => tok.encode(s),
        Value::Array(a) if a.len() == 1 && !a[0].is_number() => return prompt_ids(&a[0], tok),
        Value::Array(a) if a.iter().all(Value::is_number) => a
            .iter()
            .map(|v| v.as_u64().filter(|&i| i < tok.vocab_size() as u64).map(|i| i as u32).ok_or_else(|| format!("prompt: {v} is no token id (0 to {})", tok.vocab_size() - 1)))
            .collect::<Result<_, _>>()?,
        Value::Array(_) => return Err("prompt: one prompt a request (a text, or a list of token ids)".into()),
        _ => return Err("prompt must be a text or a list of token ids".into()),
    };
    if ids.is_empty() {
        return Err("prompt is empty".into());
    }
    Ok(ids)
}

fn ask(r: &Value, cfg: &ServerConfig, tok: &crate::tokenizer::Tokenizer) -> Result<Ask, String> {
    let r = r.as_object().ok_or("the request body must be a JSON object")?;
    let get = |k: &str| r.get(k).filter(|v| !v.is_null());
    let flag = |k: &str| get(k).map_or(Ok(false), |v| v.as_bool().ok_or(format!("{k} must be true or false")));
    let num = |k: &str, lo: f64, hi: f64| get(k).map(|v| num_f64(v).filter(|x| (lo..=hi).contains(x)).ok_or(format!("{k} must be a number from {lo} to {hi}"))).transpose();
    let int = |k: &str, lo: u64, hi: u64| get(k).map(|v| v.as_u64().filter(|x| (lo..=hi).contains(x)).ok_or(format!("{k} must be a whole number from {lo} to {hi}"))).transpose();
    for k in ["n", "best_of"] {
        if int(k, 1, 128)?.is_some_and(|n| n != 1) {
            return Err(format!("{k}: one reply a request"));
        }
    }
    if get("suffix").is_some_and(|s| s.as_str() != Some("")) {
        return Err("suffix is not supported".into());
    }
    let (echo, logprobs) = (flag("echo")?, int("logprobs", 0, 20)?.map(|n| n as u32));
    if get("prompt_logprobs").is_some() {
        return Err("prompt_logprobs is not supported: echo with logprobs gives the prompt's log-probabilities".into());
    }
    let score = echo && logprobs.is_some();
    if score && flag("stream")? {
        return Err("the prompt's log-probabilities (echo with logprobs) come whole, not as a stream".into());
    }
    let stops = match get("stop") {
        None => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be a text or a list of texts")).collect::<Result<_, _>>()?,
        Some(_) => return Err("stop must be a text or a list of texts".into()),
    };
    let stop_ids = match get("stop_token_ids") {
        None => Vec::new(),
        Some(v) => v.as_array().and_then(|a| a.iter().map(|x| x.as_u64().filter(|&i| i < tok.vocab_size() as u64).map(|i| i as u32)).collect()).ok_or("stop_token_ids must be a list of token ids")?,
    };
    Ok(Ask {
        raw: RawPrompt {
            ids: Arc::new(prompt_ids(get("prompt").ok_or("prompt is missing")?, tok)?),
            salt: get("cache_salt").map(|s| s.as_str().map(str::to_string).ok_or("cache_salt must be a text")).transpose()?,
            score,
        },
        echo,
        stream: flag("stream")?,
        include_usage: get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false),
        max_tokens: int("max_tokens", 1, u32::MAX as u64)?.map_or(16, |n| n as u32).min(cfg.max_tokens_cap),
        temperature: num("temperature", 0., 2.)?.map_or(cfg.default_temperature, |t| t as f32),
        top_p: num("top_p", 0., 1.)?.map_or(1., |p| p as f32),
        top_k: match get("top_k") {
            Some(v) if v.as_i64() == Some(-1) => 0, // -1: all
            _ => int("top_k", 0, u32::MAX as u64)?.unwrap_or(0) as u32,
        },
        logprobs,
        seed: get("seed").map(|v| v.as_i64().map(|s| s as u64).or(v.as_u64()).ok_or("seed must be a whole number")).transpose()?,
        stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
        stop_ids,
        ignore_eos: flag("ignore_eos")?,
    })
}

/// The ids' text, the control tokens left out.
fn plain_text(tok: &crate::tokenizer::Tokenizer, ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().filter(|&&i| !tok.is_special(i)).flat_map(|&i| tok.token_bytes(i).iter().copied()).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The text since the last call, with OpenAI's four lists if asked for.
struct Piece {
    text: String,
    logprobs: Value,
}

fn piece(gen: &mut Gen, tok: &crate::tokenizer::Tokenizer, asked: Option<u32>, offset: &mut usize) -> Option<Piece> {
    let (runs, tail) = (gen.take_raw_ids().unwrap_or_default(), gen.take_raw_tail());
    if runs.is_empty() && tail.is_none() {
        return None;
    }
    let (mut text, mut tokens, mut lps, mut tops, mut offsets) = (String::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (ids, probs) in runs {
        if asked.is_some() {
            let mut at = *offset + text.chars().count();
            for (k, &id) in ids.iter().enumerate() {
                let t = String::from_utf8_lossy(tok.token_bytes(id)).into_owned();
                let lp = probs.as_ref().and_then(|p| p.get(k));
                tops.push(lp.map_or(Value::Null, |p| Value::Object(p.top_logprobs.iter().map(|&(i, l)| (String::from_utf8_lossy(tok.token_bytes(i)).into_owned(), json!(l))).collect())));
                lps.push(lp.map_or(Value::Null, |p| json!(p.logprob)));
                offsets.push(at);
                at += chars(tok, id);
                tokens.push(t);
            }
        }
        text.push_str(&plain_text(tok, &ids));
    }
    if let Some((t, _)) = tail {
        text.push_str(&t);
    }
    *offset += text.chars().count();
    let logprobs = if asked.is_some() { json!({"tokens": tokens, "token_logprobs": lps, "top_logprobs": tops, "text_offset": offsets}) } else { Value::Null };
    Some(Piece { text, logprobs })
}

/// The characters that begin in a token's bytes.
fn chars(tok: &crate::tokenizer::Tokenizer, id: u32) -> usize {
    if tok.is_special(id) { 0 } else { tok.token_bytes(id).iter().filter(|&&b| b & 0xC0 != 0x80).count() }
}

/// The prompt's tokens in OpenAI's four lists; the first has no log-probability.
fn prompt_lists(lists: &mut [Vec<Value>; 4], ids: &[u32], lps: &[(f32, u32, f32)], top: bool, tok: &crate::tokenizer::Tokenizer) {
    let name = |id: u32| String::from_utf8_lossy(tok.token_bytes(id)).into_owned();
    let mut at = 0;
    let mut head: [Vec<Value>; 4] = std::array::from_fn(|_| Vec::with_capacity(ids.len() + lists[0].len()));
    for (&id, &(lp, best, best_lp)) in ids.iter().zip(lps) {
        head[0].push(json!(name(id)));
        head[1].push(if lp.is_finite() { json!(lp) } else { Value::Null });
        head[2].push(if !lp.is_finite() { Value::Null } else if top { json!({name(best): best_lp}) } else { json!({}) });
        head[3].push(json!(at));
        at += chars(tok, id);
    }
    for (l, mut h) in lists.iter_mut().zip(head) {
        h.append(l);
        *l = h;
    }
}

fn usage_body(u: &Usage) -> Value {
    json!({"prompt_tokens": u.prompt, "completion_tokens": u.completion, "total_tokens": u.prompt + u.completion, "prompt_tokens_details": {"cached_tokens": u.cached}})
}

/// A reply, or a part of one in a stream.
fn reply(id: &str, created: u64, model: &str, choices: Value, usage: Option<Value>) -> Value {
    let mut v = json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": choices});
    if let Some(u) = usage {
        v["usage"] = u;
    }
    v
}

fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    let body = json!({"error": {"message": msg.into(), "type": kind, "param": null, "code": null}});
    (status, [("content-type", "application/json")], body.to_string()).into_response()
}

fn bad(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

pub(super) async fn completions(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let parsed = {
        let app = app.clone();
        off_runtime(body.len() > BIG_BODY, move || {
            let v: Value = serde_json::from_slice(&body).map_err(|e| format!("invalid JSON: {e}"))?;
            let a = ask(&v, &app.cfg, &app.tok)?;
            let (model, ablit) = resolve_model(&app.cfg, v.get("model"));
            Ok::<_, String>((a, model, ablit, key_label(v.get("user")), if app.cfg.dump_dir.is_some() { v } else { Value::Null }))
        })
        .await
    };
    let (a, model, ablit, key_label, dump_req) = match parsed {
        Ok(x) => x,
        Err(e) => return bad(e),
    };
    let head = if a.echo { plain_text(&app.tok, &a.raw.ids) } else { String::new() };
    let scored = a.raw.score.then(|| a.raw.ids.clone());
    let p = Prepared {
        prompt: Rendered::default(),
        ids: Some(a.raw),
        mode: ThinkingMode::Chat,
        tools: false,
        stream: a.stream,
        include_usage: a.include_usage,
        max_tokens: a.max_tokens,
        temperature: a.temperature,
        top_p: a.top_p,
        top_k: a.top_k,
        logprobs: a.logprobs,
        seed: a.seed,
        stops: Arc::new(crate::guard::StopSet::new(a.stops)),
        stop_ids: a.stop_ids,
        ignore_eos: a.ignore_eos,
        images: Arc::new(Vec::new()),
        image_held: None,
        lease: None,
        model,
        key_label,
        ablit,
        raw: true,
        reasoning_first: false,
    };
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let e = refused(r);
            let mut resp = error(e.0, &e.1, e.2);
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };
    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return error(e.0, &e.1, e.2),
    };
    let failed = gen.refused_at_start(FIRST_EVENT_WAIT).await;
    dump(&app, &dump_req, &p, &gen);
    if let Some(e) = failed {
        return error(e.status, e.kind, e.msg);
    }
    let (id, created) = (format!("cmpl-{}", app.random_hex(24)), now_secs());
    if p.stream {
        return streamed(app, p, gen, id, created, head);
    }
    let (mut out, mut text, mut offset) = (Vec::new(), head.clone(), head.chars().count());
    let mut lists = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    const LISTS: [&str; 4] = ["tokens", "token_logprobs", "top_logprobs", "text_offset"];
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        out.clear();
        if let Some(mut c) = piece(&mut gen, &app.tok, p.logprobs, &mut offset) {
            text.push_str(&c.text);
            for (l, k) in lists.iter_mut().zip(LISTS) {
                if let Some(v) = c.logprobs.get_mut(k).and_then(Value::as_array_mut) {
                    l.append(v);
                }
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return error(e.status, e.kind, e.msg),
        }
    };
    if let Some(ids) = scored {
        if gen.prompt_lps.len() != ids.len() {
            return error(StatusCode::NOT_IMPLEMENTED, "server_error", format!("the engine gave {} of the prompt's {} log-probabilities", gen.prompt_lps.len(), ids.len()));
        }
        let (lps, top, a) = (std::mem::take(&mut gen.prompt_lps), p.logprobs.is_some_and(|n| n > 0), app.clone());
        lists = off_runtime(ids.len() > 1 << 14, move || {
            prompt_lists(&mut lists, &ids, &lps, top, &a.tok);
            lists
        })
        .await;
    }
    let logprobs = if p.logprobs.is_some() { Value::Object(LISTS.iter().zip(lists).map(|(k, l)| (k.to_string(), Value::Array(l))).collect()) } else { Value::Null };
    let choice = json!([{"index": 0, "text": text, "logprobs": logprobs, "finish_reason": finish.as_str()}]);
    (StatusCode::OK, [("content-type", "application/json")], reply(&id, created, &p.model, choice, Some(usage_body(&usage))).to_string()).into_response()
}

fn streamed(app: Arc<App>, p: Prepared, mut gen: Gen, id: String, created: u64, head: String) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    let slow = app.cfg.slow_client;
    tokio::spawn(async move {
        let choice = |text: &str, logprobs: Value, finish: Value| json!([{"index": 0, "text": text, "logprobs": logprobs, "finish_reason": finish}]);
        let event = |choices: Value, usage: Option<Value>| Event::default().data(reply(&id, created, &p.model, choices, usage).to_string());
        let (mut out, mut offset) = (Vec::new(), head.chars().count());
        if !head.is_empty() && !sent(&tx, event(choice(&head, Value::Null, Value::Null), None), slow, &mut gen).await {
            return;
        }
        loop {
            let end = tokio::select! {
                e = gen.next(&mut out) => e,
                _ = tx.closed() => return, // the client left
            };
            out.clear();
            if let Some(c) = piece(&mut gen, &app.tok, p.logprobs, &mut offset) {
                if !sent(&tx, event(choice(&c.text, c.logprobs, Value::Null), None), slow, &mut gen).await {
                    return;
                }
            }
            match end {
                None => continue,
                Some(Err(e)) => {
                    let body = json!({"error": {"message": e.msg, "type": e.kind, "param": null, "code": e.status.as_u16()}});
                    let _ = send_event(&tx, Event::default().data(body.to_string()), slow).await;
                    return;
                }
                Some(Ok((finish, usage))) => {
                    let mut last = vec![event(choice("", Value::Null, json!(finish.as_str())), None)];
                    if p.include_usage {
                        last.push(event(json!([]), Some(usage_body(&usage))));
                    }
                    last.push(Event::default().data("[DONE]"));
                    for e in last {
                        if !sent(&tx, e, slow, &mut gen).await {
                            return;
                        }
                    }
                    return;
                }
            }
        }
    });
    let stream = futures_util::StreamExt::map(tokio_stream::wrappers::ReceiverStream::new(rx), Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response()
}

/// False: the client left.
async fn sent(tx: &mpsc::Sender<Event>, e: Event, slow: Duration, gen: &mut Gen) -> bool {
    match send_event(tx, e, slow).await {
        Sent::Yes => true,
        Sent::Gone => false,
        Sent::Slow => {
            gen.front_ends("the client stopped reading its stream; the front ended the reply");
            false
        }
    }
}

/// `/tokenize` as vLLM has it.
pub(super) async fn tokenize(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let max = app.engine.info().map(|i| i.max_context);
    let ids = off_runtime(body.len() > BIG_BODY, move || {
        let v: Value = serde_json::from_slice(&body).map_err(|e| format!("invalid JSON: {e}"))?;
        v.get("prompt").and_then(Value::as_str).map(|s| app.tok.encode(s)).ok_or_else(|| "prompt must be a text".to_string())
    })
    .await;
    match ids {
        Ok(ids) => (StatusCode::OK, [("content-type", "application/json")], json!({"count": ids.len(), "max_model_len": max, "tokens": ids}).to_string()).into_response(),
        Err(e) => bad(e),
    }
}

/// `/detokenize`, the control tokens spelled out.
pub(super) async fn detokenize(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let text = off_runtime(body.len() > BIG_BODY, move || {
        let v: Value = serde_json::from_slice(&body).map_err(|e| format!("invalid JSON: {e}"))?;
        let ids = v.get("tokens").filter(|t| t.is_array()).ok_or_else(|| "tokens must be a list of token ids".to_string())?;
        if ids.as_array().is_some_and(Vec::is_empty) {
            return Ok(String::new());
        }
        let ids = if ids[0].is_number() { prompt_ids(ids, &app.tok)? } else { return Err("tokens must be a list of token ids".to_string()) };
        Ok(String::from_utf8_lossy(&app.tok.decode_bytes(&ids)).into_owned())
    })
    .await;
    match text {
        Ok(t) => (StatusCode::OK, [("content-type", "application/json")], json!({"prompt": t}).to_string()).into_response(),
        Err(e) => bad(e),
    }
}

#[cfg(test)]
#[path = "completions_test.rs"]
mod completions_test;
