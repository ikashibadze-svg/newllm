# Paired TinyStories CPU trial

Run bash story_trial.sh with the completed seed 1337 English CPU base checkpoint.
Use the unchanged v0.2 hybrid. Only the backbone, relation heads and intermediate
witness supervision are trained. SOC intersection and one-step Hopfield retrieval
operate at inference. Both arms have the same data and steps. Additional parameters
and retrieval cost are not matched. The memory stores 4096 windows sampled from
the 80000 actual training windows. No test updates.

Before seeing results, fix 112 pairs for ownership, 112 for transfers and 48 for state.
Compare log probability of each complete candidate including punctuation given each
prompt. Each answer is correct once per pair. Report individual and both-correct
counts, strict ties as misses. These tests measure sensitivity to controlled changes
and do not directly evaluate free writing. Report all six inference variants and
4096 identical held-out positions. Do not tune on these results.

For free writing use all 16 blind pairs. Score each continuation before opening
answer_key.json. Coherence 0 for unrelated or unintelligible, 1 for local continuity
with breaks, 2 for a connected sequence consistent with the prompt. Character
continuity 0 for contradictions or loss of protagonist, 1 for ambiguous continuity,
2 for clear stable references. Ignore the truncated final clause. Record ties.
Single seed, repeated templates and a single reviewer are exploratory evidence.
