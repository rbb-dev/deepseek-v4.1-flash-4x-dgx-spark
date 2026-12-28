| measurement | exact | speed-profile |
|---|---|---|
| one user, chat: TG (average of 27, tok/s) | 94.1 | - |
| one user, code: TG (average of 27, tok/s) | 164.4 | - |
| 4 users, chat: TG while all users decode (median of 3, tok/s) | 173.7 | 192.7 |
| 4 users, chat: all tokens over the whole run (median of 3, tok/s) | 161.3 | 170.0 |
| 4 users, code: TG while all users decode (median of 3, tok/s) | 287.0 | 331.8 |
| 4 users, code: all tokens over the whole run (median of 3, tok/s) | 262.1 | 307.0 |
| 4 users, copies: TG while all users decode (median of 3, tok/s) | 300.9 | 349.8 |
| 4 users, copies: all tokens over the whole run (median of 3, tok/s) | 282.1 | 332.4 |
| 8 users, chat: TG while all users decode (median of 3, tok/s) | 226.4 | 258.8 |
| 8 users, chat: all tokens over the whole run (median of 3, tok/s) | 206.7 | 232.6 |
| 8 users, code: TG while all users decode (median of 3, tok/s) | 371.2 | 448.9 |
| 8 users, code: all tokens over the whole run (median of 3, tok/s) | 324.1 | 384.2 |
| 8 users, copies: TG while all users decode (median of 3, tok/s) | 398.2 | 480.1 |
| 8 users, copies: all tokens over the whole run (median of 3, tok/s) | 370.1 | 439.8 |
| 16 users, chat: TG while all users decode (median of 3, tok/s) | 301.7 | 352.6 |
| 16 users, chat: all tokens over the whole run (median of 3, tok/s) | 273.8 | 316.6 |
| 16 users, code: TG while all users decode (median of 3, tok/s) | 466.3 | 557.3 |
| 16 users, code: all tokens over the whole run (median of 3, tok/s) | 408.9 | 474.0 |
| 16 users, copies: TG while all users decode (median of 3, tok/s) | 518.5 | 615.3 |
| 16 users, copies: all tokens over the whole run (median of 3, tok/s) | 478.0 | 564.1 |
| 32 users, chat: TG while all users decode (median of 3, tok/s) | 396.2 | 463.4 |
| 32 users, chat: all tokens over the whole run (median of 3, tok/s) | 362.5 | 415.6 |
| 32 users, code: TG while all users decode (median of 3, tok/s) | 592.3 | 695.4 |
| 32 users, code: all tokens over the whole run (median of 3, tok/s) | 517.8 | 602.8 |
| 32 users, copies: TG while all users decode (median of 3, tok/s) | 652.2 | 765.6 |
| 32 users, copies: all tokens over the whole run (median of 3, tok/s) | 595.1 | 686.6 |
| one cold prompt (PP) 1 (tokens: time, tok/s) | 32,000: 2.0 s, 16,373 | - |
| one cold prompt (PP) 2 (tokens: time, tok/s) | 128,000: 7.6 s, 16,751 | - |
| one cold prompt (PP) 3 (tokens: time, tok/s) | 256,000: 15.4 s, 16,577 | - |
| one cold prompt (PP) 4 (tokens: time, tok/s) | 512,000: 31.8 s, 16,123 | - |
| one cold prompt (PP) 5 (tokens: time, tok/s) | 1,000,000: 65.1 s, 15,367 | - |
| one cold prompt (PP) 6 (tokens: time, tok/s) | 2,049,999: 148.2 s, 13,837 | - |
| one cold prompt (PP) 7 (tokens: time, tok/s) | 3,999,999: 339.1 s, 11,796 | - |
| a cold prompt of 200K tokens (nominal) arriving beside 4 decoders | first token 21.6 s; the decoders' longest silence while answering 0.33 s; short prompts' first token 0.21 s median, 0.35 s slowest | - |
| a cold prompt of 900K tokens (nominal) arriving beside 4 decoders | first token 90.4 s; the decoders' longest silence while answering 0.32 s; short prompts' first token 0.22 s median, 1.65 s slowest | - |
| a cold prompt of 200K tokens (nominal) arriving beside 16 decoders (median of 3) | first token 22.9 s; the decoders' longest silence while answering 0.48 s; short prompts' first token 0.31 s median | - |
| long context: a cold prompt of 1,000,000 tokens, then the one-user prompts | cold read 65.0 s (15,387 tokens/s, 0 of 1,000,000 tokens cached); TG after it, chat 95.6 / code 158.6 tok/s (average of 9) | - |
| long context: a cold prompt of 2,050,000 tokens, then the one-user prompts | cold read 148.2 s (13,837 tokens/s, 0 of 2,049,999 tokens cached); TG after it, chat 91.9 / code 156.7 tok/s (average of 9) | - |
| long context: a cold prompt of 4,150,000 tokens, then the one-user prompts | cold read 363.8 s (11,409 tokens/s, 0 of 4,150,000 tokens cached); TG after it, chat 89.1 / code 151.8 tok/s (average of 9) | - |
| agent edit sessions, thinking high | 146.9 tok/s, first token 0.13 s median, 130 turns, tasks passed 36/36 | - |
| agent edit sessions, thinking off | 156.8 tok/s, first token 0.17 s median, 136 turns, tasks passed 36/36 | - |
