| measurement | exact | speed-profile |
|---|---|---|
| one user, chat: TG (average of 27, tok/s) | 95.3 | - |
| one user, code: TG (average of 27, tok/s) | 168.9 | - |
| 4 users, chat: TG while all users decode (median, tok/s) | 176.0 | 196.6 |
| 4 users, chat: all tokens over the whole run (median, tok/s) | 165.8 | 155.3 |
| 4 users, code: TG while all users decode (median, tok/s) | 302.0 | 352.1 |
| 4 users, code: all tokens over the whole run (median, tok/s) | 276.6 | 324.2 |
| 4 users, copies: TG while all users decode (median, tok/s) | 316.6 | 365.1 |
| 4 users, copies: all tokens over the whole run (median, tok/s) | 298.9 | 353.9 |
| 8 users, chat: TG while all users decode (median, tok/s) | 232.3 | 269.9 |
| 8 users, chat: all tokens over the whole run (median, tok/s) | 215.4 | 241.4 |
| 8 users, code: TG while all users decode (median, tok/s) | 390.4 | 468.5 |
| 8 users, code: all tokens over the whole run (median, tok/s) | 342.0 | 413.7 |
| 8 users, copies: TG while all users decode (median, tok/s) | 429.8 | 515.7 |
| 8 users, copies: all tokens over the whole run (median, tok/s) | 404.6 | 455.7 |
| 16 users, chat: TG while all users decode (median, tok/s) | 314.0 | 374.0 |
| 16 users, chat: all tokens over the whole run (median, tok/s) | 291.3 | 329.9 |
| 16 users, code: TG while all users decode (median, tok/s) | 488.4 | 585.3 |
| 16 users, code: all tokens over the whole run (median, tok/s) | 442.2 | 514.3 |
| 16 users, copies: TG while all users decode (median, tok/s) | 562.0 | 675.8 |
| 16 users, copies: all tokens over the whole run (median, tok/s) | 521.8 | 625.2 |
| 32 users, chat: TG while all users decode (median, tok/s) | 420.6 | 502.1 |
| 32 users, chat: all tokens over the whole run (median, tok/s) | 386.2 | 439.0 |
| 32 users, code: TG while all users decode (median, tok/s) | 631.0 | 762.0 |
| 32 users, code: all tokens over the whole run (median, tok/s) | 566.1 | 682.4 |
| 32 users, copies: TG while all users decode (median, tok/s) | 726.3 | 853.5 |
| 32 users, copies: all tokens over the whole run (median, tok/s) | 674.7 | 802.9 |
| one cold prompt (PP) 1 (tokens: time, tok/s) | 32,000: 1.9 s, 16,793 | - |
| one cold prompt (PP) 2 (tokens: time, tok/s) | 128,000: 7.5 s, 17,160 | - |
| one cold prompt (PP) 3 (tokens: time, tok/s) | 256,000: 15.0 s, 17,025 | - |
| one cold prompt (PP) 4 (tokens: time, tok/s) | 512,000: 30.9 s, 16,566 | - |
| one cold prompt (PP) 5 (tokens: time, tok/s) | 1,000,000: 63.8 s, 15,668 | - |
| one cold prompt (PP) 6 (tokens: time, tok/s) | 2,050,000: 145.4 s, 14,096 | - |
| one cold prompt (PP) 7 (tokens: time, tok/s) | 4,000,000: 337.0 s, 11,868 | - |
| a cold prompt of 200K tokens (nominal) arriving beside 4 decoders (median of 3) | first token 16.2 s; the decoders' longest silence while answering 0.51 s; short prompts' first token 0.28 s median | - |
| a cold prompt of 900K tokens (nominal) arriving beside 4 decoders | first token 75.2 s; the decoders' longest silence while answering 0.59 s; short prompts' first token 0.34 s median, 0.59 s slowest | - |
| a cold prompt of 200K tokens (nominal) arriving beside 16 decoders (median of 3) | first token 22.9 s; the decoders' longest silence while answering 0.57 s; short prompts' first token 0.24 s median | - |
| long context: a cold prompt of 1,000,000 tokens, then the one-user prompts | cold read 63.8 s (15,668 tokens/s, 0 of 1,000,000 tokens cached); TG after it, chat 92.1 / code 165.0 tok/s (average of 3) | - |
| long context: a cold prompt of 2,050,000 tokens, then the one-user prompts | cold read 145.4 s (14,096 tokens/s, 0 of 2,050,000 tokens cached); TG after it, chat 94.4 / code 157.4 tok/s (average of 3) | - |
| long context: a cold prompt of 4,000,000 tokens, then the one-user prompts | cold read 337.0 s (11,868 tokens/s, 0 of 4,000,000 tokens cached); TG after it, chat 90.0 / code 152.4 tok/s (average of 3) | - |
| agent edit sessions, thinking high | 146.9 tok/s, first token 0.13 s median, 130 turns, tasks passed 36/36 | - |
| agent edit sessions, thinking off | 156.8 tok/s, first token 0.17 s median, 136 turns, tasks passed 36/36 | - |

