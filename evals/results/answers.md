| Configuration | Correctness | Fully correct | Faithfulness | Answers with citations | Abstains when it should | False abstentions | Retried | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 round (no retry) | 90.0% | 84.0% | 96.3% | 100.0% | 100.0% | 4.0% | 0.0% | 2.4 s |
| 2 rounds (self-correcting) | 94.0% | 92.0% | 96.5% | 100.0% | 100.0% | 4.0% | 17.2% | 3.2 s |

_29 questions (incl. unanswerable ones) · LLM `groq/openai/gpt-oss-120b` · judge `groq/qwen/qwen3.8-27b` (prompt v2) · runs 1 round (no retry): 2026-12-14 10:48 UTC; 2 rounds (self-correcting): 2026-12-15 08:49 UTC_
