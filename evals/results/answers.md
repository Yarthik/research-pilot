| Configuration | Correctness | Fully correct | Faithfulness | Abstains when it should | False abstentions | Retried |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 round (no retry) | 90.0% | 84.0% | 96.3% | 100.0% | 4.0% | 0.0% |
| 2 rounds (self-correcting) | 94.0% | 92.0% | 96.5% | 100.0% | 4.0% | 17.2% |

Latency p50 / p95: 1 round (no retry) 2.4 s / 4.7 s · 2 rounds (self-correcting) 3.2 s / 10.0 s. Every answer that didn't abstain cited at least one passage; some only through the model's list of sources, without inline `[n]` markers: 1 round (no retry): 2 of 24 (`re4`, `c2`); 2 rounds (self-correcting): 2 of 24 (`re1`, `c2`).

_29 questions (incl. unanswerable ones) · LLM `groq/openai/gpt-oss-120b` · judge `groq/qwen/qwen3.8-27b` (prompt v2) · runs 1 round (no retry): 2026-12-14 10:48 UTC; 2 rounds (self-correcting): 2026-12-15 08:49 UTC_
