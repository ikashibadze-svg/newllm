# NEWLLM v0.2 — controlled English pilot

Code revision [7a8f68d](https://github.com/ikashibadze-svg/newllm/commit/7a8f68dcab10a905aa615640b4e08ad88b6e560d).
The [raw report](stories-1337.json) includes model sizes, split hashes,
hyperparameters, completions, candidate counts and training times. CPU wall
times were affected by concurrent work. Do not use them as a speed benchmark.

Reproduce in the CPU dev container with `bash run.sh base`, then
`bash run.sh compare`. Default seed 1337. Both models saw 1,228,800 byte
targets. We evaluated 4,096 paired positions and 500 held-out stories.
Complete stories are distinct. All share one grammar.

| Measure | Transformer | CON + SOC + Hopfield |
| --- | ---: | ---: |
| Next byte, top 1 | 95.51% | 95.24% |
| Byte perplexity | 1.1082 | 1.1092 |
| First repeated name | 65/500 | 45/500 |
| Repeated toy | 87/500 | 110/500 |
| Name in final sentence | 48/500 | 60/500 |

The full hybrid lost 11 of 4,096 correct byte predictions on balance.
SOC after CON retained the target at every measured position. Only 78
positions had a single candidate, all correct. A singleton can occur at
predictable punctuation and says little about recalling a character.

The baseline produced this temperature-0.7 continuation at step 1,200,
including its prompt.

> Once upon a time, Rose had an orange boat. One day, Rose went to the forest and met a small cat. They played with the train until it was time to go home. Lucy was happy.

Both the toy and the name change. With ten names and six toys, uniform
guesses would average 10% and 16.7% respectively. Recall is measured from
the correct prefix each time, so early generation errors cannot explain
the later misses. Neither model reliably tracks the story. The single seed,
overlapping byte windows and shared grammar limit generalization. No
conclusion about open-ended English, reasoning or a general hybrid advantage
follows from these data.
