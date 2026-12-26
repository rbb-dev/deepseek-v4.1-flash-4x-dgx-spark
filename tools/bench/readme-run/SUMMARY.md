| measurement | exact | speed-profile |
|---|---|---|
| one user, chat: TG (median of 27, tok/s) | 88.9 | - |
| one user, code: TG (median of 27, tok/s) | 153.8 | - |
| 12 users, code: TG while all users decode (median of 3, tok/s) | 410.6 | - |
| 12 users, code: all tokens over the whole run (median of 3, tok/s) | 361.6 | - |
| 16 users, chat: TG while all users decode (median of 3, tok/s) | 296.6 | 346.7 |
| 16 users, chat: all tokens over the whole run (median of 3, tok/s) | 268.1 | 307.4 |
| 16 users, code: TG while all users decode (median of 3, tok/s) | 459.7 | 552.9 |
| 16 users, code: all tokens over the whole run (median of 3, tok/s) | 402.3 | 472.6 |
| 16 users, copies: TG while all users decode (median of 3, tok/s) | 512.1 | 614.0 |
| 16 users, copies: all tokens over the whole run (median of 3, tok/s) | 469.6 | 550.2 |
| 24 users, code: TG while all users decode (median of 3, tok/s) | 544.4 | - |
| 24 users, code: all tokens over the whole run (median of 3, tok/s) | 471.3 | - |
| 32 users, chat: TG while all users decode (median of 3, tok/s) | 391.8 | 459.5 |
| 32 users, chat: all tokens over the whole run (median of 3, tok/s) | 357.8 | 415.6 |
| 32 users, code: TG while all users decode (median of 3, tok/s) | 584.2 | 690.3 |
| 32 users, code: all tokens over the whole run (median of 3, tok/s) | 510.6 | 592.1 |
| 32 users, copies: TG while all users decode (median of 3, tok/s) | 646.7 | 755.4 |
| 32 users, copies: all tokens over the whole run (median of 3, tok/s) | 590.0 | 680.7 |
| one cold prompt (PP) 1 (tokens: time, tok/s) | 29,300: 2.1 s, 13,854 | - |
| one cold prompt (PP) 2 (tokens: time, tok/s) | 119,163: 7.8 s, 15,355 | - |
| one cold prompt (PP) 3 (tokens: time, tok/s) | 251,486: 16.2 s, 15,491 | - |
| one cold prompt (PP) 4 (tokens: time, tok/s) | 470,442: 31.2 s, 15,081 | - |
| one cold prompt (PP) 5 (tokens: time, tok/s) | 831,060: 56.9 s, 14,614 | - |
| a cold prompt of 200K tokens (nominal) arriving beside 4 decoders | first token 23.4 s; the decoders' longest silence while answering 0.38 s; short prompts' first token 0.2 s median, 0.29 s slowest | - |
| a cold prompt of 900K tokens (nominal) arriving beside 4 decoders | first token 95.2 s; the decoders' longest silence while answering 0.35 s; short prompts' first token 0.23 s median, 2.29 s slowest | - |
| a cold prompt of 200K tokens (nominal) arriving beside 16 decoders (median of 3) | first token 23.8 s; the decoders' longest silence while answering 0.54 s; short prompts' first token 0.30 s median | - |
| long context: a cold prompt of 1,000,000 tokens, then the one-user prompts | cold read 70.0 s (14,282 tokens/s, 0 of 999,999 tokens cached); TG after it, chat 86.9 / code 156.4 tok/s (median of 9) | - |
| long context: a cold prompt of 2,050,000 tokens, then the one-user prompts | cold read 156.5 s (13,100 tokens/s, 0 of 2,049,999 tokens cached); TG after it, chat 84.8 / code 155.1 tok/s (median of 9) | - |
| long context: a cold prompt of 4,150,000 tokens, then the one-user prompts | cold read 372.5 s (11,142 tokens/s, 0 of 4,150,000 tokens cached); TG after it, chat 84.0 / code 147.6 tok/s (median of 9) | - |
| agent edit sessions, thinking high | 135.0 tok/s, first token 0.14 s median, 127 turns, tasks passed 36/36 | - |
| agent edit sessions, thinking off | 150.2 tok/s, first token 0.19 s median, 132 turns, tasks passed 36/36 | - |

