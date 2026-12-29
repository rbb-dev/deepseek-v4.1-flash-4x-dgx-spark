| measurement | exact | speed-profile |
|---|---|---|
| one user, chat: TG (average of 27, tok/s) | 94.3 | - |
| one user, code: TG (average of 27, tok/s) | 167.3 | - |
| 4 users, chat: TG while all users decode (median, tok/s) | 175.4 | 192.8 |
| 4 users, chat: all tokens over the whole run (median, tok/s) | 165.8 | 165.3 |
| 4 users, code: TG while all users decode (median, tok/s) | 294.0 | 344.5 |
| 4 users, code: all tokens over the whole run (median, tok/s) | 271.8 | 320.7 |
| 4 users, copies: TG while all users decode (median, tok/s) | 308.4 | 351.5 |
| 4 users, copies: all tokens over the whole run (median, tok/s) | 289.3 | 328.1 |
| 8 users, chat: TG while all users decode (median, tok/s) | 226.2 | 260.9 |
| 8 users, chat: all tokens over the whole run (median, tok/s) | 210.4 | 235.2 |
| 8 users, code: TG while all users decode (median, tok/s) | 378.8 | 451.8 |
| 8 users, code: all tokens over the whole run (median, tok/s) | 334.0 | 389.9 |
| 8 users, copies: TG while all users decode (median, tok/s) | 408.6 | 489.2 |
| 8 users, copies: all tokens over the whole run (median, tok/s) | 385.4 | 456.2 |
| 16 users, chat: TG while all users decode (median, tok/s) | 303.5 | 353.3 |
| 16 users, chat: all tokens over the whole run (median, tok/s) | 283.8 | 323.1 |
| 16 users, code: TG while all users decode (median, tok/s) | 468.7 | 567.4 |
| 16 users, code: all tokens over the whole run (median, tok/s) | 426.3 | 503.0 |
| 16 users, copies: TG while all users decode (median, tok/s) | 536.1 | 637.4 |
| 16 users, copies: all tokens over the whole run (median, tok/s) | 498.0 | 591.4 |
| 32 users, chat: TG while all users decode (median, tok/s) | 402.7 | 468.5 |
| 32 users, chat: all tokens over the whole run (median, tok/s) | 372.0 | 429.8 |
| 32 users, code: TG while all users decode (median, tok/s) | 591.1 | 700.4 |
| 32 users, code: all tokens over the whole run (median, tok/s) | 532.1 | 625.9 |
| 32 users, copies: TG while all users decode (median, tok/s) | 669.7 | 778.0 |
| 32 users, copies: all tokens over the whole run (median, tok/s) | 623.9 | 727.9 |
| one cold prompt (PP) 1 (tokens: time, tok/s) | 32,000: 1.9 s, 16,793 | - |
| one cold prompt (PP) 2 (tokens: time, tok/s) | 128,000: 7.6 s, 16,933 | - |
| one cold prompt (PP) 3 (tokens: time, tok/s) | 256,000: 15.2 s, 16,840 | - |
| one cold prompt (PP) 4 (tokens: time, tok/s) | 512,000: 31.2 s, 16,421 | - |
| one cold prompt (PP) 5 (tokens: time, tok/s) | 1,000,000: 64.4 s, 15,523 | - |
| one cold prompt (PP) 6 (tokens: time, tok/s) | 2,050,000: 147.0 s, 13,948 | - |
| one cold prompt (PP) 7 (tokens: time, tok/s) | 4,000,000: 337.0 s, 11,868 | - |
| a cold prompt of 200K tokens (nominal) arriving beside 4 decoders (median of 3) | first token 16.5 s; the decoders' longest silence while answering 0.52 s; short prompts' first token 0.27 s median | - |
| a cold prompt of 900K tokens (nominal) arriving beside 4 decoders | first token 70.8 s; the decoders' longest silence while answering 0.60 s; short prompts' first token 0.28 s median, 0.54 s slowest | - |
| a cold prompt of 200K tokens (nominal) arriving beside 16 decoders (median of 3) | first token 19.6 s; the decoders' longest silence while answering 0.59 s; short prompts' first token 0.43 s median | - |
| long context: a cold prompt of 1,000,000 tokens, then the one-user prompts | cold read 64.4 s (15,523 tokens/s, 0 of 1,000,000 tokens cached); TG after it, chat 92.4 / code 165.9 tok/s (average of 3) | - |
| long context: a cold prompt of 2,050,000 tokens, then the one-user prompts | cold read 147.0 s (13,948 tokens/s, 0 of 2,050,000 tokens cached); TG after it, chat 94.9 / code 157.4 tok/s (average of 3) | - |
| long context: a cold prompt of 4,000,000 tokens, then the one-user prompts | cold read 337.0 s (11,868 tokens/s, 0 of 4,000,000 tokens cached); TG after it, chat 90.0 / code 152.4 tok/s (average of 3) | - |
| agent edit sessions, thinking high | 146.9 tok/s, first token 0.13 s median, 130 turns, tasks passed 36/36 | - |
| agent edit sessions, thinking off | 156.8 tok/s, first token 0.17 s median, 136 turns, tasks passed 36/36 | - |

