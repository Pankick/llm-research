# Paper 1 Pilot — Talking Script

*Companion to `Paper1_Pilot_Pitch.pptx` · ~9–11 min · first-person, advisor meeting*

**How to use:** one block per slide. Lead lines are what to say; the *(cue)* notes are reminders, not spoken. Numbers are exact from the runs — say them with confidence but don't rush them. Total spoken time is ~9 minutes, leaving room for questions.

---

## Slide 1 — Title: *When Confidence Stops Tracking Correctness*  (~45s)

"Thanks for the time. This is the lead empirical piece of Paper 1, and I want to walk you through a pilot I finished this week and get your read on whether the result is the right thing to build the paper around.

The one-sentence version: I'm asking whether a language model's own token-level confidence tells us when it's wrong — and crucially, whether that self-knowledge gets *better* or *worse* as the model gets bigger. I ran it across three model sizes, two hundred problems each, with thirteen different confidence metrics.

The headline is that the answer is not what I expected, and I think the surprise is actually the interesting part."

*(cue: set expectation that you'll end on a finding that refutes the obvious hypothesis — that earns attention.)*

---

## Slide 2 — The problem: can one forward pass tell us when an LLM is wrong?  (~60s)

"The motivation is practical. When a model is deployed, it answers in one shot, and if we want to monitor its reliability at scale, we need a signal that's cheap, always-on, and read straight from the generation we already produced — not something that costs extra inference.

The standard strong approach, on the right, is multi-sample — self-consistency — where you sample many answers and look at agreement. It works, but it multiplies your compute by N, so it's impractical for always-on monitoring.

The lever I'm testing is the opposite extreme: a *single* forward pass. One greedy decode, and we reuse the per-step probability distributions the model already computed. The question is simply whether that free signal carries enough information to separate right answers from wrong ones. And the yardstick for 'enough' is AUROC above 0.5 — meaning confident generations rank above unconfident wrong ones."

*(cue: this frames everything as selective prediction — keep it tight, it's setup.)*

---

## Slide 3 — Experiment setup  (~60s)

"The setup is deliberately clean. Three Qwen2.5-Instruct models — half a billion, 1.5 billion, and 3 billion parameters — a clean capability ladder in one family. Two hundred GSM-Symbolic math problems, greedy decoding, run locally on my M4.

Four design choices matter. First, the panel is verifiable — GSM-Symbolic answers are integers, so 'correct' is ground truth, not a judgment call. Second, I use the *same* two hundred problems across all three models, so every cross-model comparison is paired by problem — that's what lets me put tight confidence intervals on the differences. Third, I fixed the answer parser to read boxed answers, which removed a systematic mislabeling bug. And fourth, any generation that runs to the token cap without finishing is flagged incomplete and excluded, so truncation is never miscounted as a wrong answer.

Operationally, I'm treating 'does the model know when it's wrong?' as a selective-prediction problem: reduce each generation to confidence scalars, then measure how well they separate correct from wrong."

*(cue: the rigor here is what makes the later CIs credible — don't skip the paired-design point.)*

---

## Slide 4 — Measurement pipeline  (~75s)

"Here's the pipeline end to end. Start with the prompt panel. Step two, one greedy forward pass per problem, and I capture the full softmax distribution at every step. Step three, from each step's distribution I take five primitives — entropy, the top-1 probability, the margin between top-1 and top-2, the mass in the top-10, and the chosen token's log-probability.

Step four is the key idea. Instead of only averaging confidence over the whole generation, I aggregate over three different token subsets — all tokens, just the answer span, and just the numeric and operator tokens, where the actual computation happens. That gives me thirteen scalar metrics. Step five, each metric is scored by AUROC against verified correctness.

The strip at the bottom shows what those localizations mean concretely. On a line like '8 times 6 equals 48… 53,' the terracotta tokens are the numeric and compute tokens — that's the N family — and the blue token is the final answer span, the A family. The intuition I was testing: uncertainty concentrates where the model computes and commits, and averaging over the formatting and boilerplate washes it out. So I built metrics that look only at those tokens."

*(cue: this is the methods centerpiece — walk left to right, point at the token strip, don't read every primitive name.)*

---

## Slide 5 — The metric basket  (~60s)

"This is the full basket — thirteen metrics organized by where they look. Eight over all tokens, three over the answer span, two over the numeric tokens. The little arrows just mark the direction of higher confidence, oriented so that AUROC always reads 'higher equals more confident.' All of them are built from those same five per-step primitives.

Two evaluation measures sit on top. AUROC is the primary one — it's the Mann–Whitney probability that a correct answer gets scored more confident than a wrong one. It's threshold-free; it measures ranking, which is exactly what you want for triage. ECE is the secondary one — it measures the calibration gap between the model's confidence and its actual accuracy, and it flags over-confidence.

I'll flag one thing that becomes important: the answer-token top-1 metric *saturates* near 1.0 for capable models — they answer confidently whether they're right or wrong — so its AUROC gets unreliable. The planned fix is the answer-span negative log-likelihood, which is continuous."

*(cue: don't linger on all 13 names — the takeaway is 'same primitives, three localizations, two scoring lenses.')*

---

## Slide 6 — Result 1: accuracy climbs, self-monitoring doesn't  (~75s)

"Now the results, and here's where it gets interesting. The blue line is accuracy — it climbs cleanly with size: 39%, 60%, 80%. No surprise; bigger models are better at the math.

The orange line is the best confidence AUROC any metric achieves at each size — in other words, how well the model can flag its own errors. I went in expecting this to decline monotonically — a clean story that confidence gets less useful as models get more fluent. That's *not* what happened. It's U-shaped: 0.76, down to 0.65, back up to 0.77. The two lines actually cross.

So the honest finding — and I want to be upfront that this refuted my original hypothesis — is that capability and self-knowledge are *decoupled*. Bigger is not steadily more self-aware. The middle model is the worst at knowing when it's wrong. I'd argue that's a more interesting and more defensible result than the clean decline I went looking for."

*(cue: own the refuted hypothesis explicitly — it signals integrity and it's the pivot of the talk.)*

---

## Slide 7 — Result 2: the signal relocates  (~90s)

"This slide unpacks *why* the middle is a trough, and it's the part I'm most confident about statistically.

Three metric families, three model sizes, with bootstrapped 95% confidence intervals. The story is that the correctness signal doesn't vanish in the middle — it *relocates*. For the small model, the signal lives in the numeric-token entropy, the terracotta line, at 0.76. For the 3-billion model, it jumps to the answer tokens — answer-entropy hits 0.77. But for the 1.5-billion model in the middle, both collapse toward chance.

The numbers hold up. The 3B's answer-token signal beats the 1.5B's by 0.23, with a confidence interval of plus-0.10 to plus-0.35 and a bootstrap probability of essentially one. The small model beats the middle by 0.15 on numeric entropy, again excluding zero. So the trough is real, not 200-sample noise. The one metric that stays robust across all three sizes is worst-step entropy — the dashed line — which makes it the most reliable scale-agnostic monitor.

So the picture is: small models hedge across their computation, large models concentrate their uncertainty on the answer, and the in-between model is fluent enough to commit but not calibrated enough to hedge — confidently wrong."

*(cue: slow down on the three CI numbers — this is the evidence. Point to the dashed line for the 'robust monitor' aside.)*

---

## Slide 8 — Interpretation and next steps  (~75s)

"To pull the interpretation together: the mid-size model is confidently wrong; the locus of the signal shifts from all-token to collapsed to answer-localized as you scale; worst-step entropy is the one scale-robust monitor; and notably, ECE — pure calibration — actually improves monotonically, 0.53 to 0.31 to 0.12, even where the ranking signal dips. So calibration and selective prediction are genuinely different axes, and this design measures both.

For next steps, four runs. The decisive one is the first: fill in the size curve with 1B, 7B, and 14B on the same panel, to confirm the trough is real and find its bottom — right now it's a three-point pattern and I want it to be a curve. Second, test generality with a different model family and a harder task, to check it isn't Qwen- or GSM-specific. Third, add the answer-span NLL metric to replace the saturated one. And fourth, carry the surviving signals into the time-series stability monitoring that's the actual core of Paper 1."

*(cue: be explicit that run #1 is the primary ask — that's the decision you want from this meeting.)*

---

## Slide 9 — Where this fits, and the ask  (~60s)

"Stepping back — this pilot is the empirical core of Paper 1, reliability monitoring, which leads the three-paper dissertation; Paper 2 is transformer explainability for credit-risk, and Paper 3 bridges them with explanation-drift stability.

Three things I'd like from you today. First, framing: is the non-monotonic 'calibration trough' the right headline to build Paper 1 around — does that land as a contribution? Second, sign-off: are you comfortable with me extending the size sweep and adding a second model family before I write it up? And third, guidance on committee fit and the timeline toward the proposal.

The short version of my own view: the data refuted the clean hypothesis I started with, and I think the messier non-monotonic result is the stronger, more publishable one. I'd love your read on that. Thank you."

*(cue: end on the three asks, then stop talking and let them respond.)*

---

### Anticipated questions — quick answers to have ready

- **"Why greedy, not sampling?"** Greedy is deterministic and reproducible, and the metric definitions assume the emitted token is the argmax. Sampling is a planned robustness check, not the pilot regime.
- **"Is n=200 enough?"** For the headline differences, yes — the bootstrap CIs exclude zero. For locating the trough's exact bottom, no — that's what filling the curve is for.
- **"Could the trough be a Qwen artifact?"** Possibly — that's exactly why next-step #2 adds a second model family. I'm not over-claiming generality yet.
- **"Why does answer-token confidence die at 1.5B but not 3B?"** Working hypothesis: the 3B re-concentrates its uncertainty onto the answer commitment; the 1.5B is fluent enough to look confident everywhere but isn't calibrated. The size sweep should show whether that's monotone re-concentration.
