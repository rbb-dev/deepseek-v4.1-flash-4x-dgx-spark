# API

Endpoints, sampling rules, images and video, errors and limitations.

The front-end serves these APIs on one port and key, as `Authorization: Bearer KEY` or Anthropic's `x-api-key: KEY`:

| Route | API |
|---|---|
| `/v1/chat/completions` | OpenAI Chat Completions, streamed or whole: reasoning, tool calls, images, log-probabilities. |
| `/v1/responses` | OpenAI Responses, streamed or whole: reasoning items, function calls, images. Stateless: each request carries the whole conversation; `previous_response_id` is ignored. |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages, streamed or whole: thinking blocks, tool use and results, Claude Code's deferred tools and tool references, images. |
| `/v1/completions` | OpenAI's legacy Completions, streamed or whole: one prompt as it is, text or token ids, with no chat template around it. `echo` with `logprobs` gives the prompt's own log-probabilities (whole replies only). `cache_salt` keeps a prompt's cached part apart from everyone else's. |
| `/tokenize`, `/detokenize` | A text's token ids (`{"prompt": "..."}`), and the text of ids (`{"tokens": [...]}`). |
| `/v1/models` | The served name and one name per loaded abliteration variant (served: `-ablit`, `-derisked`, `-thinkingless`). |
| `/health` | Plain text, no key: `ok`, or 503 while the engine is not connected or the ring is lent. |
| `/dashboard` | The dashboard ([Dashboard](dashboard.md)). |

The three chat APIs are converted and rendered by DeepSeek's [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) 0.2.0, which also
reads the model's reply back into each API's events; it is vendored with small fixes, each listed in its `PATCHES.md`. Sessions, prefix
reuse, stop strings, the loop guard and images are shared, so a conversation costs the same whichever API it comes by.

**Tool calls.** DeepSeek-V4.1-Flash-1214 may write several calls in one reply, to save round trips. They come back as several calls, in the
order written, on every route. A request that turns this off (`parallel_tool_calls: false` on OpenAI's APIs,
`tool_choice.disable_parallel_tool_use: true` on Anthropic's) gets the first call only.

**Model names.** `deepseek-v4.1-flash-1214-ablit`, `deepseek-v4.1-flash-1214-derisked` and `deepseek-v4.1-flash-1214-thinkingless`, the served name with `-ablit`, `-derisked` or `-thinkingless` added, run those variants (`deploy/ablit.conf` lists them); any other `model`
value runs the served model. `deepseek-v4.1-flash-1017` and its `-ablit` are accepted too.

**Sampling.** A request that names no value gets the front-end's defaults. On all three routes the temperature is the request's
(0 is greedy), with thinking on too; DeepSeek's own API ignores it there and samples at 1.0. For top_p DeepSeek's rules apply:
at least 0.95 with thinking on, 1.0 with thinking off, and a value the mode ignores is accepted. A
temperature outside 0 to 2, or a top_p outside (0, 1], is refused with 400; top_p 0 is an error, not greedy. A request without
an effort gets `high`. A temperature above 0 samples at max(T, 1e-5), as DeepSeek's reference sampler does.

**Thinking effort.** Names: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `ultra`, `max`. On the chat route it can also be a whole number from 1
to 100, which reaches the model as it is, or a fraction of 1 (0.4 is 40). The effort stands at the start of the prompt, so a conversation that
changes it is read again.

**Thinking off.** On `/v1/chat/completions` by the effort `none`, by `thinking: {"type": "disabled"}`, or in `chat_template_kwargs` by
`thinking_mode: "chat"` or `enable_thinking: false`; any of them wins. On `/v1/messages` by `thinking: {"type": "disabled"}`, or by the effort `none`
when no `thinking` is sent. On `/v1/responses` by `reasoning: {"effort": "none"}`.

**Log-probabilities.** On `/v1/chat/completions`, `logprobs: true` with `top_logprobs` 0 to 20 returns each answer token's log-probability in
`choices[].logprobs.content` and each reasoning token's in `logprobs.reasoning_content`. On `/v1/responses`,
`include: ["message.output_text.logprobs"]` or `top_logprobs` above 0 returns the answer's log-probabilities. They are the model's own, at temperature 1
whatever temperature the request names, and taken before top-k and top-p. Tool-call tokens and `</think>` have none.

**Images and video.** Images are accepted as URLs, base64 data URLs and inline `file_data` in user, system and tool messages and in a Responses
`function_call_output`. Limits are DeepSeek's:

| Limit | Value |
|---|---|
| Images per request (video frames included) | 600 |
| Pixels per side | 8,192; 4,096 when a request has 15 or more images |
| Size | 32 MiB per image, 64 MiB of images per request, a 48 MiB JSON body (`--max-body-mb`) |
| URL | 8,192 characters, downloaded within 60 s |
| Formats | JPEG, PNG, GIF, WebP, detected by content. `detail: low` downscales to fit 512 x 512. |
| Video (`video_url`) | Sampled to up to 32 frames (`max_frames` 1 to 100), each at most 768 x 768 with its timestamp, within 60 s; 128 MiB per clip. Audio is ignored. |
| Image rows per request | `--max-image-rows` (614,400: 600 images of 1,024 rows) |

An image over a limit is refused with 400 before the engine sees it. An image in an assistant message and a `file_id` are
refused with 400. In `count_tokens` an image counts as one token.

**Errors.** A request the engine will not run is answered as a client error or a wait, never as a 500, so clients do not resend
it unchanged:

| Status | When |
|---|---|
| 400 "prompt is too long: N tokens > M maximum" (`context_length_exceeded` on the OpenAI routes) | Past the allowed context, or more than the store can hold. |
| 400 `invalid_request_error` | A value out of range, or an image the encoder cannot take. A forced tool choice (`required` or a named tool; Anthropic's `any` is served as `auto`) while thinking is on, the default: turn thinking off for that request (`thinking: {"type": "disabled"}`; on `/v1/responses`, `reasoning: {"effort": "none"}`). `json_object` on the OpenAI routes when no message mentions JSON. |
| 401 | No key, or the wrong key. |
| 408 | A request body that sends nothing for `--body-idle-s` (30), or comes slower than `--body-min-kib-s` (16 KiB/s) over that time. |
| 413 | A body over `--max-body-mb`, or a request whose images need more than the largest lease (`--lease-max-mib`, 1,434) or than the ranges in `pico-memlimit`'s config. |
| 503 with `Retry-After` | The engine is stopping or restarting past `--hold-s`, has no room for a larger window, or cannot lend image memory. |

A stream's headers wait up to a second for the engine's first answer, so an immediate refusal gets its own status; a later one
ends the open stream with the route's error event. A row whose logits are all non-finite ends its request with an error, and
the conversation is not kept. A web-search server tool in a request is dropped. Details:
[`docs/protocol.md`](protocol.md#a-request-the-engine-will-not-run).

## Loop Repair

DeepSeek models sometimes repeat a sentence in their reasoning ("The final answer. The final answer. ..."). The loop guard
cancels such a reply. Loop Repair, on by default, turns a loop in the reasoning into an answer:

1. The engine's job is cancelled. What was streamed stays with the client.
2. A follow-up runs on the same conversation: the prompt, the reasoning the client received, then `</think>`, sampled at top_p
   1.0 with the rest of the reply's `max_tokens`. A client's seed becomes a fixed derived seed.
3. Its output reaches the client in the same response; usage counts both parts.
4. An answer that loops, or a loop after the reasoning ended, ends the reply. One repair per reply.
5. On the next turn the looped span is cut from that turn's reasoning before the model reads it (one sentence repeated at least
   8 times and making up at least 80 % of the rest of the turn). The client's copy is not touched.

The follow-up computes only `</think>` and the answer: a text request continues the conversation the engine holds; a request
with images carries its whole prompt. Every route, streamed or whole, seeded or not, and the `-ablit` name work the same way.
`--loop-repair off`, or the LOOP REPAIR switch in the dashboard's header (kept across restarts), turns it off. The dashboard shows
the counts (`repaired`, `still_looped`, `cleaned` in `/dashboard/api/v1/status`).

## Not supported

- **`previous_response_id`** on `/v1/responses` is ignored: the engine stores no responses. Send the whole conversation; the
  prompt cache reads the repeated part from memory.
- **`file_id`** (a Files API reference) is refused with 400. Send the image as base64 or a URL.
- **Web-search server tools** are dropped from the request; the model answers without them.
- **Audio.** Audio output is refused; the sound of a video is ignored.
