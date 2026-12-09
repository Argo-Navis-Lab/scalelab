# Write-up 3: Equal FLOPs or Equal Samples? A small RL study, and a scaling fit that missed

ScaleLab M4, 2026-12-09.

**Abstract:** This is a description of an exploratory, small scale study in which I trained character level models[^1] from scratch (ranging from 0.8M to 59.5M non-embedding parameters[^2]) on a single synthetic maths task. I didn't pre-register this at all, though I did have a private note with my decision rules in which I specified in advance how I would choose the task bands, how I would set the RL budget and what RL algorithm I would use for prediction. Some of the decisions were made on the basis of the data that I saw: I reduced the warm-start budget from 100M to 20M tokens after looking at the 100M scores and I made the choice of curve equation, the fitting choices and the backtests after having run all five sizes. To assess the reliability of the measurements I used '95% confidence intervals' to quantify the gap between two RL algorithms (a gap which will vary by luck when you re-run the training runs (the RL seeds) and draw different math test questions (the evaluation problems)). When I build the confidence intervals for the scaling prediction curves they only take into account the randomness across training runs within each model size and not the test questions. None of the confidence intervals account for what would happen if I started from different base models (warm starts[^3]) and the scaling curve intervals do not account for the uncertainty in the choice of the exact functional form used to draw the scaling curves. It is also not known whether any of these findings would generalize to very large pre-trained LLMs.

## Summary

* I built ScaleLab, an open measurement lab for small scale RL on language models. Did a proper systematic sweep on Nvidia T4s (one training run at a time). Started off with Google Colab with checkpointing and then moved on to rented cloud GPUs. The main experiment is a direct comparison of GRPO[^4] against a DAPO[^5]-style (no refill) variant. I run each algorithm across 5 model sizes (m1 to m5), 5 RL seeds per size and all from the same warm start (50 runs total). I also run a third algorithm (RLOO[^6]) under the same conditions (25 runs). The relative performance of the various algorithms will of course depend on what I hold constant in the comparison. When I hold total FLOPs constant the DAPO-style variant beats GRPO by +3.6 to +7.0pp across all model sizes.
* In contrast when I look at the same number of generated answers I detect no difference at any model size (all 95% CIs contain zero), though the CIs do range from −2.5 to +3.3pp. The DAPO-style variant has a lower FLOP cost per step so within the same FLOP budget it can run 2.2 to 3.4x more training steps and its advantage goes together with those extra steps. I didn't do a controlled experiment to work out which of the differences from GRPO are responsible for the advantage.
* A retrospective backtest tracks m4's learning curve closely, though it very clearly overestimates m5's performance. I fit a single family of S-curves (sigmoids) to each algorithm across all 5 model sizes and the RMS deviation from the actual data was around 1.5pp. When I fit the curves on the smaller models only (m1-m3 to predict m4, m1-m4 to predict m5) the fit did a very good job of predicting m4's learning curve with an RMS of 1.2-1.5pp. It did however under-predict the final value by 0.8-2.3pp and it also over-predicted m5's final accuracy by 2.2-3.5pp. The bootstrap confidence intervals for these predictions only take into account the variation in the random training seeds and do not take into account the uncertainty in the S-curve model itself. I did fit an S-curve to the accuracy vs RL compute relationship with the transformed parameter values being linear in log model size. It's not at all obvious that the S-curve is the correct form of the relationship. Predictive intervals (which would be wider for future individual runs) were not calculated.
* All the code (Apache 2.0), and records of every run in the study (including every graded test answer and every per-step diagnostic metric, CC BY 4.0) are all publicly available. Model weights are not included.

## The Question

Reinforcement learning on language models has gotten to such a scale that people have started to fit scaling laws to it. Khatri et al.[^7] for example fit a sigmoid of performance against compute to individual runs. Tan et al.[^8] fit power laws across the Qwen 2.5 model sizes to predict the test loss of a held out 72B model. The idea being that a small, cheap run will tell you what a large, expensive one will do before you actually go and spend the money on it.

I actually was keen to build a setting in which I could just go and repeat everything with multiple random seeds and proper uncertainty intervals on the base models that I'd trained myself. The good news is "small scale" does that perfectly: every configuration runs at least 5 times and every learning trajectory is inspectable.

I also wanted to check a fairly subtle assumption which the studies I've come across usually overlook. When you're comparing two RL algorithms 'at equal compute' what exactly are you holding constant? Does the winner depend on what you hold constant?

Both of the above questions are important, there are other issues I need to look at very carefully. A mathematical formula could very well be a very good fit for the results of the existing experimentation and yet fail to predict the next model size. The same could be said of one RL algorithm being better than another depending on how I go about measuring their compute cost.

## Setup

| Model | Layers | d_model | Non-embedding params | R₀ (pre-RL) |
|---|---|---|---|---|
| m1 | 4 | 128 | 0.80M | 16.4% |
| m2 | 6 | 256 | 4.82M | 11.3% |
| m3 | 8 | 384 | 14.2M | 12.9% |
| m4 | 10 | 512 | 31.6M | 12.4% |
| m5 | 12 | 640 | 59.5M | 6.7% |

* **Warm starts.** I trained each model size from scratch (character level) on 20M tokens of step-by-step worked arithmetic solutions. For each model size I have one warm-start checkpoint to share and every RL training seed for that size starts from that checkpoint. Prior to doing any of the main RL experiments I trained a full set of warm starts for all 5 sizes to 100M tokens and as a result m5 was already far too strong before any RL had even started. On the fixed test sets I saw that m5 was already at 66% or better single attempt accuracy (greedy pass@1[^9]) on the multiplication problems across all the digit length levels ("bands") from 2 to 5 digits. Specifically it was at 90.2% on 4-digit and 66.5% on 5-digit multiplication which are precisely the two levels that make up the 653 main test problems. Given that m5 was so high I had very little room for RL to do any better and as multiplication beyond 5 digits doesn't fit in the model's 256 character context there was no harder multiplication difficulty level that met my selection criteria. So for the main experiment I reduced the warm start budget to 20M tokens. I made that change before any RL training had even started having already seen the 100M warm start scores. The changes I've made have therefore not been pre-registered.
* **Task and metric.** The multiplication task is in the 4 and 5 digit ranges. Those two ranges were the ones I picked as my test ranges as per a rule I'd already committed to before I'd even looked at any of the RL results. The rule is that the smallest model must get at least 5% of the problems right and the largest model at most 50% (so it's not effectively impossible for the small models and not effectively trivial for the large ones). My R score is the single shot accuracy (greedy pass@1) of the model across both of the fixed test sets. The test set is 653 problems in total (316 4-digit and 337 5-digit). All the accuracy figures in this post are R unless stated otherwise. During training the reward is 1 for a correct answer and 0 for an incorrect answer (the DAPO-style variant also penalizes the reward for correct answers which are very close to the length limit; see footnote 11).
* **Budget.** I assigned each model size a fixed FLOP budget and worked out that budget by reference to how much compute 1000 GRPO training steps would cost according to ScaleLab's cost model prior to the runs. I then gave each algorithm the same total compute budget for that model size. So GRPO gets enough compute to run roughly 1000 steps (it actually ran 1011-1018 as real steps are a bit cheaper than the predicted cost) and the same total compute budget as DAPO-style and RLOO. As each algorithm has a different cost per step they will of course end up doing a different number of steps. More on this in Finding 1 below.
* **Hardware.** Everything was run on a single T4 GPU at a time. I started out with Google Colab and then moved onto two machines that I'd rented. All runs were in FP16. At each training step I'd feed the model 64 problems, ask it to produce 8 practice answers for each and then do the update with a fixed learning rate of 1e-5 across all model sizes.

**How the eval sets were used.** The fixed test sets were not at all kept separate from my design decisions. The 100M token warm start scores on those sets were what caused me to reduce the warm start budget down to 20M tokens. I then used the 20M warm starts' scores on those sets to select the multiplication difficulty levels under the threshold rule as described above. I used the test run that set the 1000 step budget to be graded on those very same sets. The final RL results reported below are all measured on those exact same sets. No test problem ever appeared in training (the training loop just ignores all eval prompts). But the eval sets guided my choice of warm start budget, task difficulty and RL step budget. All of those choices were made on the basis of the eval set results. The final scores are therefore not from completely unseen test data.

### Run Inventory

| Runs | Seeds | m1 | m2 | m3 | m4 | m5 | Total | Used here for |
|---|---|---|---|---|---|---|---|---|
| GRPO | 0 to 4 | 5 | 5 | 5 | 5 | 5 | 25 | Every finding |
| DAPO-style | 0 to 4 | 5 | 5 | 5 | 5 | 5 | 25 | Every finding |
| RLOO | 0 to 4 | 5 | 5 | 5 | 5 | 5 | 25 | Finding 4 |
| GRPO (extra seeds) | 5 to 9 | – | 5 | – | 5 | – | 10 | The seed-variance study only |
| Warm starts (not RL) | – | 1 | 1 | 1 | 1 | 1 | 5 | The starting point for every RL run |

That's 85 RL runs in total (90 in the public dataset, 5 of which were warm-start runs). Findings 1-3 are based on the 50 GRPO and DAPO-style runs. Finding 4 is based on the 25 RLOO runs (the other 10 RL runs being from the GRPO seed variance study).

### How the intervals are built

* **Comparisons and gains.** For each comparison I performed a 10,000 resample percentile bootstrap and took the middle 95% as my confidence interval. In each resample I took a new 653 problem test set (with repeats allowed, shared across all seeds) and 5 training seeds at random. For each comparison I paired the runs with the same model size and seed and then took the average of the score difference across that resampled test set. So if for example m1 DAPO-style seed 0 gets the question right (scored 1) and m1 GRPO seed 0 gets it wrong (scored 0), the difference on that shared problem is 1-0 = +1. That +1 is then averaged across all 653 resampled problems and all 5 of the seed pairs. As both the test problems and the training seeds are resampled together, each error bar is a combination of problem sampling variance and training seed variance. The interval for each size is also calculated individually (i.e. not widened to account for testing 5 sizes at once).
* **Scaling fits.** For the error bars on the scaling curves I refit the curve family 4,000 times, each time randomly resampling the 5 training seeds for each model size. As I wasn't resampling the test problems in this case the error bars only reflect the variation due to random training seed selection and are therefore narrower than the full uncertainty.
* **Power.** With 5 seeds the smallest difference I can reliably spot is about 3pp (that's a fixed assumed improvement). Smaller gaps are easily lost in the noise.
  * *Simulated power:* in my 10 seed GRPO study at m2 and m4 the average 95% margin of error (interval half-width) was 1.69pp at m2 and 1.90pp at m4. If I estimate the standard error by taking the half-width divided by 1.96 (so SE ≈ half-width / 1.96) my probability of catching a true 3pp difference is Power ≈ Φ(3pp/SE − 1.96) which is approximately 93% at m2 and 87% at m4.
  * *Real comparisons:* actual equal samples comparisons gave me wider intervals (half-widths ranging from 1.7pp at m3 to 2.7pp at m1). When I plug those numbers into the same formula I get a probability of catching a true 3pp difference of between about 60% and 93%.
  * *Assumptions and caveats:* these are all very rough, assumption-dependent estimates and by no means guarantees. My simulation is based on the assumption that DAPO-style runs have the same seed-to-seed spread as GRPO runs. It also assumes that using the same seed (s) for two different algorithms doesn't make them any more similar than two GRPO runs would be (they only share the warm-start model and the eval problems). I also estimated the spread from just 10 seeds at two model sizes so there's a degree of uncertainty in those estimates as well.

> **How the simulation was computed**
>
> At m2 and m4 I took the 10 GRPO seeds (0-9, same config and same code) and split them into two groups of five in every one of the 252 possible ways. As both groups run the same algorithm any gap between them is just noise. For each split I did the same paired bootstrap as I did for the real comparisons (10,000 resamples over seeds and the 653 problems) and recorded the 95% half-width. The figures above are the averages over all 252 splits.

## Finding 1: the comparison depends on what you hold equal

### What I actually ran: a DAPO-style variant

My "DAPO" is different to the real DAPO algorithm (Yu et al.) in one respect. The original paper generates extra answers, discards any prompt group where all the answers end up with the same score and then carries on sampling until the training batch is full again. My version does the same in that it discards the groups where all the answers have the same score, but it never refills the batch. Each step simply trains on the groups that are left so the effective batch size gets smaller.

| Settings | GRPO | DAPO-style (no refill) | DAPO paper |
|---|---|---|---|
| Update clipping (how far policy probabilities can shift in one step) | Symmetric (0.2 / 0.2) | Asymmetric (0.2 / 0.28, lets positive updates push higher) | Asymmetric ("clip-higher") |
| KL penalty (leash keeping the model close to its starting checkpoint) | 0.04 | None | None |
| Loss aggregation[^10] (how loss is averaged) | Average per answer first, then average across answers | Average across all tokens in the batch equally | Token-level average |
| Penalty for overlong answers | None | Soft penalty, 16-token buffer[^11] | Soft penalty |
| Groups where every answer gets the same score | Kept in the batch (zero learning signal, still processed) | Dropped, and the batch is not replaced | Dropped, and the batch is refilled with new samples |

My variant dropped somewhere between half (at m1) and three quarters (at m5) of its prompt groups on every step so each update was actually learning from between 130 and 240 of the 512 generated answers. That's not an isolated test of a single change. The two arms are full training recipes which are different across all five settings (clipping, KL penalty, loss aggregation, overlong shaping and group filtering).

### What the FLOP count includes

My compute budget is matrix multiply FLOPs across the three phases: generating all the answers (including those which would subsequently be dropped from the groups), computing the token log-probs and the training update (a forward and backward pass, counted at 3x the forward cost). I don't count the reward scoring at all (that's just a trivial CPU string comparison) and I don't count the actual optimizer step. Per step at m5:

| FLOPs per step at m5 | GRPO | DAPO-style |
|---|---|---|
| Generation, all 512 answers | 1.24e13 | 1.24e13 |
| Log-probs (GRPO: policy and KL reference) | 2.95e13 | 0.34e13 |
| Training, forward and backward | 4.33e13 | 0.94e13 |
| **Total** | **8.52e13** | **2.52e13** |

Dropped groups aren't free (I still have to pay to generate them). What they skip is the log-probability calculation and the training update. In my FLOP bookkeeping a DAPO-style step at m5 is roughly 3.4x cheaper than a GRPO step and the table above shows where that saving comes from:

* Drop the KL reference pass and that GRPO step at m5 goes from 8.52e13 to 7.05e13 FLOPs (that's about a 17% cost saving).
* Skip the log-prob and the training passes on the discarded groups and that's the other 2.8x saving.

RLOO (which drops the reference pass but keeps all the groups) ran 1.21x as many steps as GRPO on the same budget across every model size (1,223 to 1,230 steps vs 1,011 to 1,017 on seed 0) exactly as my accounting would have predicted. Across all sizes the same compute budget got my variant 2.2 to 3.4x as many steps as GRPO. To be absolutely clear this is just a breakdown of what my counter charged. It is not a controlled ablation and so tells me absolutely nothing about which of the differences actually caused the accuracy gap.

**FLOPs and wall-clock time are in conflict here.** In the actual runtimes from my FP16 sweep (per-step timings across all five seeds), generating the answers is a small share of the FLOPs, yet it takes up a large share of the wall-clock time (49% to 86%, depending on algorithm and size).

![Figure 1](figs/03/figure-1.png)

*Figure 1. Why FLOPs and wall-clock time disagree across the different RL phases (FP16 sweep on T4 GPUs).*

In the figure above, panel (a) shows generation's share of total FLOPs (dashed lines, open circles) versus actual wall-clock time (solid lines, filled circles) across model sizes (m1-m5) for GRPO (blue) and my DAPO-style variant (orange), with individual seeds plotted as faint dots (n=5 per size). For GRPO generation is flat at about 14.5% of total FLOPs but consumes 83% of the wall-clock time at m1 and drops to 49% at m5. For my DAPO-style variant generation is 32%-49% of the FLOPs and consumes 86% down to 71% of the wall-clock time. Panel (b) shows wall-clock seconds per step versus matrix multiply FLOPs per step for each phase (generation in purple, log-probs in green and training in gold) plotted on log-log axes for GRPO (filled circles) and my DAPO-style variant (open diamonds). The points along each curve go from m1 (left) to m5 (right); the vertical bars show the step-to-step spread and the diagonal dotted lines are the lines of constant effective throughput (0.1, 1 and 10 TFLOP/s). Since generating answers one token at a time on small models is bottlenecked by GPU kernel launch overhead rather than raw compute, generation is running at a far lower effective throughput than the batched log-prob and training passes and thus sits well above the other phases in terms of wall-clock time per FLOP. (Note: FLOP counts are for matrix multiplies only and do not include the optimizer updates or the CPU reward scoring.)

Generating answers on the small models is bottlenecked by GPU kernel launch overhead rather than by the raw math. The FLOP budget therefore under-bills the exact phase that group filtering can't skip.

### The comparison

I took each DAPO-style run and matched it to its corresponding GRPO partner (same model size, same random seed) and compared them in two ways: at equal FLOPs and at equal numbers of generated answers ("samples", including those from the dropped groups). Using the GRPO run's final grade as my benchmark I then matched that up against the DAPO-style run's closest recorded grade (either by cumulative FLOPs or by total number of samples generated) with no interpolation:

* **At equal FLOPs:** both runs hit the compute budget at the end so I'm just comparing their final grades (their total FLOPs are within 1% of each other).
* **At equal samples:** DAPO-style run's grading at step 1000 vs GRPO's final grading at steps 1,011 to 1,018 (GRPO generated 1.1% to 1.8% more answers).

If you plot the full training curves on both axes you can see why this happens before you even get to the final summary stats. On the FLOPs axis (Figure 2a) my DAPO-style variant pulls ahead of GRPO early and stays ahead across all model sizes. On the generated samples axis (Figure 2b) the two curves are pretty much on top of each other all the way up to GRPO's budget cut-off (the dashed line). Most of the benefit of my variant comes from carrying on past that cut-off point. The tail on the log scale looks very short but in fact it's 2.2 to 3.4 times as many generated samples and gradient updates.

![Figure 2](figs/03/figure-2.png)

*Figure 2. Learning curves for GRPO (blue) and my DAPO-style variant (no refill, orange) across five model sizes. Top (a): accuracy (greedy pass@1 across 653 pooled 4- and 5-digit multiplication problems) plotted against cumulative RL FLOPs. Bottom (b): same runs plotted against total generated answers (including dropped groups). Thin lines are individual seeds (n=5 per size), thick lines are the seed mean. Dashed vertical lines are GRPO's final grading (the shared FLOP budget in (a); GRPO's total generated samples in (b)). X axis is log scale, y axis is independently scaled for each model size.*

The learning curves don't show me how uncertain the final gap is across seeds and test questions so I've plotted the exact differences (DAPO-style minus GRPO) in Figure 3, pairing the runs by size and seed at both of the dashed cutoffs.

![Figure 3](figs/03/figure-3.png)

*Figure 3. The accuracy gap between the DAPO-style variant and GRPO (R, plotted as DAPO-style minus GRPO) at the two comparison cutoffs: equal FLOPs (purple) and equal generated samples (teal).*

In the figure above I've paired the two algorithms by seed for each model size and each grey dot is one of those five pairs. The central circle, the vertical bar and the shaded curve are the mean, the 95% percentile bootstrap interval and the full bootstrap distribution respectively. Each interval was constructed from 10,000 resamples over both seeds and the 653 evaluation problems, with one size being calculated at a time (no multiple comparison correction across the five sizes). As every run at a given size starts from the same warm-start model the intervals I show only capture seed and problem uncertainty (i.e. no variation due to independently trained warm starts). A bar can be wider than the five grey dots as the dots only show the seed to seed spread on this fixed problem set, the bootstrap also takes into account resampling of the evaluation problems.

| DAPO-style − GRPO, pp [95%] | Equal FLOPs | Equal samples |
|---|---|---|
| m1 | +5.6 [2.5, 8.6] | +0.7 [−2.1, 3.3] |
| m2 | +7.0 [4.8, 9.3] | +0.8 [−1.4, 2.9] |
| m3 | +6.1 [4.0, 8.2] | +1.6 [−0.1, 3.3] |
| m4 | +3.6 [1.3, 6.2] | −0.6 [−2.5, 1.4] |
| m5 | +4.7 [2.3, 7.1] | +0.4 [−1.3, 2.2] |

### What this does and does not show

**What the data actually show** is that given the way I've coded the algorithms and counted FLOPs, the DAPO-style variant's lead at equal FLOPs goes hand in hand with the fact that it can fit 2.2 to 3.4x as many training steps into the same budget. When I look at the two side by side having trained for the same number of answers I don't detect any difference at any model size.

**What the data do not show:**

* **That the two algorithms are identical on a per-answer basis.** The fact that I don't detect a difference doesn't mean they're the same. My 95% confidence intervals at equal numbers of generated samples are still wide enough to be concealing a lead of up to +3.3pp for the DAPO-style variant.
* **That filtering alone is what gives the equal FLOP lead.** The two setups differ in five ways not just one. To isolate the effect of dropping the flat groups[^12] I'd have to run a controlled experiment comparing plain GRPO, GRPO with filtering and my full DAPO-style variant at both equal FLOPs and equal samples. I haven't done that experiment.
* **Anything at all regarding the official DAPO algorithm as published.** The original DAPO paper refills its batches after filtering so that every update is trained on a full batch. That has an impact on both the compute per step and the compute per answer as compared to my no-refill variant.

The idea of dropping the uninformative prompt groups isn't new, that's at the very heart of DAPO's dynamic sampling. What my sweep does is give you a measure across 5 model sizes and 5 seeds of just how much the winner changes as a function of which resource you're holding equal. The issue is that these runs don't actually settle the comparison that the practitioner is most interested in (wall-clock time) as I graded the DAPO-style runs too infrequently after step 1000 to be able to read off their accuracy at the exact hour point when GRPO had finished.

## Finding 2: one family of curves fits, but its ceiling is not identified

I model each run's accuracy R as an S-shaped (sigmoid) curve of the RL compute spent C, using the exact same equation as Khatri et al.

$$
R(C) = R_0 + \frac{A - R_0}{1 + \left(\dfrac{C_{\mathrm{mid}}}{C}\right)^{B}}
$$

Here R₀ is the initial accuracy (measured prior to RL even starting) that I simply plug in. The other three parameters control the shape of the curve: A is the final accuracy ceiling, C_mid is the compute required to get to halfway between R₀ and A and B controls the steepness of the rise. To bring all five model sizes into one family I have the transformed versions of those three parameters (logit(A), ln C_mid and ln B) vary linearly with log model size $x = \log_{10}(N / 10^7)$ where N is the non-embedding parameter count. As each of the three lines has a slope and an intercept that's six parameters to fit per algorithm. I fit GRPO and the DAPO-style variant separately using least squares, pooling all five seeds and fitting across every post-step-0 grading from all 25 runs of each algorithm.

![Figure 4](figs/03/figure-4.png)

*Figure 4. R against RL FLOPs spent, GRPO (left) and DAPO-style (no refill) (right). Dots: every grading of every seed. Lines: the fitted family at each size.*

| Size | GRPO fit RMS pp (final R meas. / fit) | DAPO-style fit RMS pp (final R meas. / fit) |
|---|---|---|
| m1 | 2.05 pp (41.2 / 41.0) | 2.48 pp (46.8 / 46.8) |
| m2 | 1.29 pp (26.9 / 27.3) | 1.61 pp (34.0 / 35.1) |
| m3 | 0.70 pp (23.1 / 23.0) | 0.89 pp (29.2 / 28.5) |
| m4 | 1.28 pp (21.5 / 20.0) | 1.23 pp (25.1 / 24.1) |
| m5 | 1.31 pp (12.2 / 14.6) | 1.15 pp (16.9 / 16.8) |
| pooled | 1.39 pp | 1.56 pp |

These are in-sample errors (i.e. I'm looking at how well the curves fit the exact same data that was used to fit them). There are 350 GRPO gradings and 410 DAPO-style gradings in total but they're just checkpoints along 25 training runs each. The points within a given run are strongly correlated. They're not hundreds of independent data points. The real unit of evidence is five seeds at each of the five model sizes.

Once I look closer, two problems stand out that the pooled error averages hide:

* **Only m1 actually starts to bend towards a plateau.** From m2 onwards every run is still climbing the lower half of its S-curve. The curves haven't started to bend over at all so a low ceiling reached quickly and a high ceiling reached far beyond my compute budget fitted the data almost as well. The seed bootstrap makes this perfectly clear: across 4,000 refits GRPO's fitted ceiling A for m3 through m5 ranges from 26% to 82% (29% to 82% at m4 alone). The DAPO-style fit is guessing a ceiling of around 100% which puts C_mid at m5 nearly 1,000x past my final checkpoint. That's pure extrapolation and there is absolutely nothing in the data to confirm it.
* **GRPO's fitted curve misses its own final m5 result.** The actual measured final accuracy at m5 (12.2%) is below the 95% fitted interval of the curve (13.7% to 14.8%). Forcing the curve parameters to track straight lines against log model size doesn't match what happens at the large end of my scale.

## Finding 3: the retrospective backtest is close at m4 but over-predicts m5

My original plan was to lock in the pre-registered predictions for the two larger model sizes prior to training them. I had to axe those runs for budget reasons. Instead I did a retrospective backtest which holds out the largest size and attempts to predict that from the smaller ones. Having chosen the curve equation, the fitting options and the test itself after I'd already got the data, this is just a check on how well the fit extrapolates rather than a genuine independent validation.

Here's how I did it: fit the curve family using just the smaller model sizes, then plug in nothing from the held-out largest model other than its pre-RL starting accuracy (R₀) to forecast its entire learning curve and compare that forecast against its five actual RL runs.

![Figure 5](figs/03/figure-5.png)

*Figure 5. m5 predicted from m1 to m4 (line) against every grading of its five seeds (dots). GRPO on the left, DAPO-style on the right.*

| Fitted on → predicted | m1–m3 → m4 | m1–m3 → m4 | m1–m4 → m5 | m1–m4 → m5 |
|---|---|---|---|---|
| Algorithm | GRPO | DAPO-style | GRPO | DAPO-style |
| Held-out RMS | 1.46 pp | 1.23 pp | 2.22 pp | 2.37 pp |
| Mean bias | −0.85 pp | −0.02 pp | +1.92 pp | +1.84 pp |
| Final R predicted [95%] | 19.2% [18.9, 19.6] | 24.3% [23.7, 24.9] | 15.7% [15.4, 16.0] | 19.1% [17.9, 19.4] |
| Measured | 21.5% | 25.1% | 12.2% | 16.9% |
| Final miss | −2.3 pp | −0.8 pp | +3.5 pp | +2.2 pp |

*Note: To fit on the page width I've arranged the table above with the metrics as the rows and the backtests as the columns. I calculated the held-out RMS error across every grading checkpoint of all five seeds for the predicted model size. For bias I took the average of (predicted minus measured accuracy) across all the checkpoints. As for the 95% intervals, I only resampled the seeds from the smaller sizes used to fit the curves (they don't incorporate the uncertainty in the curve equation itself) so the intervals are too narrow to represent the true uncertainty.*

Predicting m4 across the entire learning curve is pretty much as good as fitting the curves in-sample, with an RMS error of 1.2 to 1.5 pp. At the final checkpoint though, all four of the actual final accuracies (for both algorithms at m4 and m5) are outside the 95% bootstrap intervals around the predicted mean. Again, these are not true predictive intervals at all, they just reflect the uncertainty due to resampling the seeds in the smaller sizes used to fit the curves. My m4 forecast was 0.8 to 2.3 pp too low. My m5 forecast was close at step 1 (just 0.6 pp too high for GRPO), then it starts to drift well above the actuals as compute increases and ends up 2.2 to 3.5 pp too high.

A bigger jump in model size doesn't explain why m5 missed by so much: the scaling from m4 to m5 is actually a smaller multiplier (1.9x) than the scaling from m3 to m4 (2.2x). My bet is the warm start. All the models got the same fixed pre-training budget so m5 is the most undertrained base model (lowest R₀, most params per training token) and there's nothing in my curve equations that tells the fit how many tokens the base was trained on. I haven't proven this though: I didn't vary the warm start token budget, I didn't model pre-training loss and I only trained one warm start per size so model size and under-training are very much intertwined. That said that explanation is consistent with an arXiv preprint by Shen et al.[^13] who found that pre-training loss does predict post-RL performance in a from-scratch chess pipeline. My data is just a very small example rather than independent evidence.

Whatever the root cause, the one thing I'd take away from it was that getting a very tight 1.5pp RMS fit on the data that I had told me very little about what would happen at the next size up.

## Finding 4: RLOO, a third algorithm, shows no detectable difference from GRPO

RLOO ran in the same sweep as the other two algorithms (five model sizes, five seeds each, same FLOP budget). I looked at these runs last using the exact same scripts and didn't do any new runs. When compared to GRPO there was no clear accuracy advantage at either equal FLOPs or equal generated answers. At equal FLOPs the DAPO-style variant beats RLOO at every model size.

**How RLOO is different in this case** is that rather than scoring an answer against the whole group of eight it scores the advantage of that answer as its reward minus the average reward of the other seven answers to that same prompt. It drops the KL penalty (i.e. it removes the forward pass through the reference model). Everything else is GRPO: symmetric clipping (0.2/0.2) and averaging the loss over the tokens of each answer first, then across the answers. Without that reference model pass the RLOO step at m5 is 7.05e13 FLOPs rather than GRPO's 8.52e13 so RLOO can do about 1,230 steps on the same budget as GRPO's 1,017 (1.21x as many). Like the DAPO-style variant it saves compute per step and gets more updates but unlike that variant it keeps all the prompt groups rather than dropping the flat ones.

![Figure 6](figs/03/figure-6.png)

*Figure 6. RLOO minus GRPO (green) and DAPO-style minus GRPO (orange), paired by size and seed, at equal FLOPs (left) and equal generated samples (right), with 95% bootstrap intervals.*

| Difference in final R, pp [95%] | m1 | m2 | m3 | m4 | m5 |
|---|---|---|---|---|---|
| RLOO − GRPO, equal FLOPs | +0.3 [−2.4, 3.1] | +2.3 [0.2, 4.6] | +0.8 [−1.1, 2.8] | −1.0 [−3.0, 0.9] | +0.3 [−1.8, 2.2] |
| RLOO − GRPO, equal samples | −0.8 [−3.2, 1.7] | +1.0 [−1.4, 3.2] | +0.6 [−1.1, 2.3] | −1.3 [−3.3, 0.7] | −0.4 [−2.3, 1.3] |
| DAPO-style − RLOO, equal FLOPs | +5.3 [1.6, 9.0] | +4.7 [2.5, 7.0] | +5.3 [3.2, 7.3] | +4.7 [2.1, 7.1] | +4.4 [1.9, 7.1] |

At equal FLOPs only one of the five RLOO-minus-GRPO intervals excludes zero (at m2). Across five separate comparisons with no multiple testing correction, seeing just one interval exclude zero is very weak evidence. The point estimates are all over the place from −1.0 to +2.3 pp with no obvious pattern as a function of model size. At equal generated samples none of the five intervals exclude zero. I matched the checkpoints in the same way as I did in Finding 1: for equal FLOPs I compared the final checkpoint of each algorithm where the cumulative FLOPs are within 1% of each other; for equal samples I compared RLOO at step 1,000 against GRPO's final checkpoint (i.e. GRPO had generated 1.1% to 1.8% more answers). Matching by wall clock time is only approximate. After step 562 I only graded RLOO at step 1,000 and at its final step (around step 1,230). For each model size the RLOO checkpoint that is closest to GRPO's total wall clock time is step 1,000 (at m1 and m2), the final step (at m5) or either one (at m3 and m4) with the result that it is anywhere from 9% below to 13% above GRPO's wall clock time. Even under that rather crude match none of the intervals exclude zero (−1.3 to +1.0 pp) - again this is just a very rough check and not a clean wall clock comparison.

**What this adds to Finding 1.** RLOO gives me a second algorithm that skips a forward pass (the reference model's) and therefore can squeeze more training steps out of the same FLOP budget. The 21% step boost from RLOO produced no detectable accuracy gain whereas the DAPO-style variant's 2.2 to 3.4x step boost was accompanied by +3.6 to +7.0pp. This is a comparison of two very different multi-part recipes rather than a single parameter being adjusted so it can't tell me what the actual cause is. RLOO is also different to GRPO in the way it computes its baselines and the way it drops the KL penalty. So there are three possible explanations that these runs can't separate: you may simply need a much bigger step multiplier to see any gain at all, the DAPO-style recipe may have something in it that is specifically responsible for the improvement, or a 21% step boost on top of a flatter learning curve just adds less accuracy than the ~2pp of noise that my study is able to pick up.

**Entropy.** At the same training step RLOO and the DAPO-style variant have pretty much identical policy entropy across all model sizes. At m3 and step 1000 they're at 0.0163 and 0.0164 nats per token respectively (GRPO is at 0.0201). GRPO is the only one of the three that has a KL penalty actively pulling it towards the base policy which likely keeps its entropy higher. The DAPO-style variant does make use of asymmetric "clip-higher" bounds[^14] which are specifically designed to encourage exploration and maintain entropy, but in my runs it didn't get any higher than RLOO. There are a number of other differences between the two recipes as well. None of the runs ever actually dropped down to the 0.01 nats per token[^15] floor that my collapse detector picks up on.

![Figure 7](figs/03/figure-7.png)

*Figure 7. Policy entropy by RL step at m1, m3 and m5: mean of five seeds, 50-step moving average, log scale. RLOO (dashed green) is pretty much on top of the DAPO-style variant (orange).*

**Fit and backtest.** Same S-curve family fits the 25 RLOO runs with RMS error of 1.50pp across 350 checkpoints. On the 4000 seed-bootstrap refits the 95% interval for RLOO's ceiling A is 28%-53% at m3, 23%-41% at m4 and 20%-32% at m5. That's a lot narrower than the GRPO intervals but by no means settled. In an earlier run with just 400 bootstrap refits the upper edges were between 92% and 98% so there is still a small proportion of resamples that go off to a very high ceiling. The upper edge of the 95% interval is therefore very much dependent on how many refits you do. The leave-largest-out backtests produce the exact same pattern as in Finding 3:

| Fitted on → predicted | m1–m3 → m4 | m1–m4 → m5 |
|---|---|---|
| Held-out RMS | 1.27 pp | 2.40 pp |
| Mean bias | −0.30 pp | +1.96 pp |
| Final R predicted [95%] | 20.4% [19.9, 20.9] | 16.1% [15.9, 16.4] |
| Measured | 20.5% | 12.5% |
| Final miss | −0.1 pp | +3.7 pp |

RLOO is the only one of the three algorithms whose m4 forecast actually lies within its 95% interval. Just like GRPO and the DAPO-style variant, its m5 forecast also overshoots, by 3.7pp. All three algorithms overshoot m5 by 2-4pp so the issue is likely something about m5 itself (possibly its undertrained warm start) rather than some quirk of one particular RL method.

## Aside: ScaleLab's step-time cost model

I price every run with a cost model prior to you spending any money. I work out the FLOPs and the memory bytes moved in each operation and then I calibrate those numbers against actual benchmark data from the GPU that I'm using. When I ran it on fresh RL steps (steps that weren't part of that calibration) the MAPE on step time was 4.1% on a T4 (28 runs) and 13.2% on an A100 (13 runs).

## How the study actually went

Everything you just read is what the data shows. I need to be absolutely clear about what I set out to do initially and what actually happened as a number of those design decisions were made once I'd already seen the early results.

### The plan: a pre-registered prediction for m6 and m7

The entire study was predicated on one clean test: fit the scaling curves on m1 through m5, write down my prediction for m6 and m7, commit and push that file to Git prior to running a single RL step on m6 and then train m6 and m7 to see if the prediction held. As the prediction required the starting accuracy (R₀) of each model I would of course have to train the m6 and m7 warm starts first. I also had a rule as to which algorithm I would predict: stick with GRPO unless another method beat it at m5 with a paired 95% interval that excluded zero. The DAPO-style variant passed that test (+4.69pp) whereas RLOO didn't (+0.25pp) so my prediction would have been for the DAPO-style variant.

In the end I nixed that test and with it m6 and m7. None of those runs actually took place. I didn't kill them off because of the results, I killed them off because I ran out of money. Every GPU hour in that study was paid for out of my own pocket!

By the time I'd finished the 75 run sweep I'd already used up circa 350 T4 hours (more than double the 155 I'd originally budgeted) and had spent around $65 of my own money. The RL sweeps that I'd originally planned for m6 and m7 (five DAPO-style seeds at each size plus their warm start pre-training) would have taken another 275 to 360 T4 hours, each individual m6 seed taking between 22 and 28 hours. So I decided to just call it a day and publish what I'd got. The retrospective backtest in Finding 3 is the one that replaced that pre-registered forecast and it's considerably weaker evidence as I had already seen the data for all five sizes when I picked the curve equation, the fitting setup and the test itself.

Still it's worth bearing in mind what that cut prediction would have hit. Finding 2 showed that the data from m2 upwards simply never pinned down the ceiling of the curve (A) and Finding 3 showed that that curve family was in fact over-predicting the largest held out model size. A forecast for m6 generated in the same way would most likely have missed too (I'd have discovered that in a clean pre-registered test rather than a post-hoc one).

### Where the budget went

**My RL budget roughly doubled as a result of the pilot.** I'd originally priced the study on the basis that RL would require fewer steps. I ran a pilot (GRPO at m1, m3 and m5 for 1k steps each) to establish at what step count the models would be approaching their accuracy ceilings. None of the three actually got to 90% of the way from their R₀ to their fitted ceiling in 1k steps so the pre-set rule kicked in and I went to 1k GRPO steps (the maximum the rule would allow) which effectively doubled my RL GPU hours.

**The DAPO-style runs by a long way ate up the most time.** They fitted 2.2 to 3.4 times as many steps into the same FLOP budget and as the majority of the clock time was spent on answer generation (which filtering can't skip) they were by far the slowest to complete. When I started the 75-run sweep I estimated the DAPO-style runs still needed about 150 T4-hours, RLOO 90 and GRPO 50.

**I trained a 100M token set of warm starts and put those to one side.** That took 6.45 T4 hours and the m5 became far too good at multiplication to pass my task selection rule (see Setup). I still have those checkpoints saved, just didn't include them in the public dataset and didn't use them in any of the work described in this post.

**Health of the runs.** None of the 85 RL runs ever hit a NaN or infinity in their loss, gradients, weights or log-probs. The largest gradient spike in any run (norm 14.6 vs a clipping threshold of 1) was a single step in the GRPO run at m1, seed 3, step 951 though it recovered straight away and didn't have any effect on that run's accuracy R. Neither RLOO nor the DAPO-style variant computes a KL penalty against the reference model so their runs have no KL to reference metric. In the public dataset those rows are simply dropped rather than filled in with zeros. My run-health detectors did raise warnings (advisory only: no run ever triggered a HALT or a SNAPSHOT): 460 across the 25 GRPO runs, 143 across the RLOO runs and 3,624 across the DAPO-style runs. They are spike warnings (a loss, KL or gradient norm far from its recent median) and throughput warnings (a step slower than the cost model predicted). 3,395 of the DAPO-style warnings are loss spikes. My guess is that its loss is noisier because it is computed on a batch that shrinks and changes size every step, while the spike detector's thresholds were set on GRPO-style runs, but I haven't tested that. The per-run numbers (final R, last step, entropy, gradient norm, warning counts) are in this table: [per-run summary, 75 runs](https://huggingface.co/datasets/argo-navis-research-laboratory/scalelab-runs/blob/main/per-run-summary.csv).

### What changed after outside review

In the first draft of this post I simply referred to it as "DAPO". Two external reviewers picked up on something that was very clearly present in my code: it will drop the prompt groups where all the answers get the same reward, but it doesn't go out and sample additional answers to refill the batch as the original DAPO paper does. The first draft also overstates the statistical power of the comparisons and doesn't mention that the m4 backtest also misses at the final checkpoint. All three of those issues are now rectified in this version and the code and figures have been updated to "DAPO-style (no refill)".

### What I did not analyze until the end

**RLOO.** All 25 of the RLOO runs were completed during the original sweep, they just sat completely unexamined at the start. My pre-set decision rule was simply to compare GRPO against whichever algorithm won at m5 so I'd built my analysis scripts to run for just two algorithms. Finding 4 is the result of going back after all the other bits of this post were complete and running the RLOO runs through the exact same scripts (with zero additional GPU runs).

## Limits

* **Nothing was pre-registered.** I picked the curve equation, the fitting options and the backtests once I already had the data in front of me. The only decision rules I set in advance are those that are in my personal notes.
* **This is a DAPO-style variant not actual DAPO.** As I don't refill the batches once the flat groups are dropped the effective batch size goes down on each update and my two setups are different in five rather than just one respect.
* **Only one warm start per model size.** My confidence intervals tell me nothing about how much the results would have varied had I independently trained a number of warm starts. Given that all the sizes were given the same pre-training token budget, larger model size and heavier under-training go hand in hand.
* **Extremely limited statistical resolution.** I ran 5 seeds per configuration, built point-wise intervals without any multiple testing correction across the 5 sizes and only very crudely estimated my statistical power using a 10 seed GRPO study at two model sizes.
* **One task, one learning rate and one budget rule.** Each run used 4- and 5-digit multiplication, a fixed learning rate of 1e-5 across all sizes and a FLOP budget of 1000 GRPO steps. A task with an unlimited supply of supervised data is an absolutely bizarre thing to try and learn via RL; I picked it simply because the answers are fast and cheap to verify automatically.
* **Tiny, from-scratch character models.** My models have between 0.80M and 59.5M non-embedding parameters, are character-by-character models and were all trained from scratch (i.e. not started off from any pre-trained LLM).
* **Modest compute.** The whole study took about 350 T4 GPU hours.

## What would change my mind, and what I'd run next

* **A controlled filtering ablation.** I'd compare plain GRPO, GRPO with flat group filtering added and my full DAPO-style variant at both equal FLOPs and equal generated samples. If adding the filtering on its own accounts for most of the equal FLOP lead then the step count explanation is valid. If it doesn't then the other recipe changes are doing the work.
* **DAPO with batch refilling.** Full dynamic sampling of the paper keeps every training batch full and that in turn changes both the compute cost and the gradient statistics and could therefore change the behavior of the algorithm.
* **Warm starts on size appropriate token budgets.** If giving the larger models proportionally more pre-training tokens gets the m1-m4 → m5 backtest into its confidence interval then under-training was the cause of the miss. If it still misses then the problem is with the S-curve equation itself.
* **A proper wall-clock comparison.** All I need to do is to grade the DAPO-style runs more frequently later in training so that I can compare them directly against GRPO at exactly the same GPU hours.

Running DAPO with batch refilling requires writing new code, the other three experiments just require GPU time.

## Reproduce it

The published dataset is set up as a ready to use ScaleLab home directory so you can just run the analysis commands on it straight away (the m5 comparison in Finding 1 is reproduced with just two commands once you've downloaded it). The walkthrough runs on a standard laptop CPU in a few minutes. All the numbers in Finding 4 come from running the exact same commands (`scalelab versus`, `joint` and `backtest`) on the 25 RLOO runs with 4,000 bootstrap refits for the curve fits and backtests.

* **Code:** [github.com/Argo-Navis-Lab/scalelab](https://github.com/Argo-Navis-Lab/scalelab) (Apache 2.0)
* **Data:** [scalelab-runs on Hugging Face](https://huggingface.co/datasets/argo-navis-research-laboratory/scalelab-runs), 90 runs, 312 MB (CC BY 4.0)
* **Per-run summary:** [one row per run, 75 runs](https://huggingface.co/datasets/argo-navis-research-laboratory/scalelab-runs/blob/main/per-run-summary.csv) (final R, last step, health metrics and warning counts)
* **Full write-ups:** [the scaling study] and [the cost model]

> **Run IDs and reproduction commands**

The runs: config hash per size and algorithm, seeds 0-4, code at commit `0413a34f`. So each run id is `<hash>-s<seed>-0413a34f`.

| Method | m1 | m2 | m3 | m4 | m5 |
|---|---|---|---|---|---|
| GRPO | `04568b9187309a00` | `a2f03ca3586f3bd7` | `f18c79f8cdc97d83` | `c885be542cd1b57b` | `5b7f83e07935b6fa` |
| DAPO-style | `9e52d8444af3da4a` | `fda59e83fa576a05` | `d6fcb97580964ec2` | `9f1a8171ddc6e4f5` | `bc652cd7a72d1ce9` |
| RLOO | `f2f88fb691139ca0` | `c39204b198630d96` | `97142389552b13c6` | `e0614bfb878c6916` | `5edf25932bb11f3a` |

Once you've pointed `$SCALELAB_HOME` at the directory containing their registry, gradings and metrics (the public dataset is already in this format) and stored the run IDs for each algorithm in `$GRPO`, `$DAPO` and `$RLOO`:

```bash
uv run scalelab report scaling $GRPO $DAPO --out docs/writeups/figs
uv run scalelab joint $GRPO --bootstrap 4000
uv run scalelab backtest $GRPO --bootstrap 4000
uv run scalelab versus $GRPO --against $DAPO --at flops
uv run scalelab versus $GRPO --against $DAPO --at samples
uv run scalelab power $GRPO
uv run scalelab versus $GRPO --against $RLOO --at flops
uv run scalelab joint $RLOO --bootstrap 4000
uv run scalelab backtest $RLOO --bootstrap 4000
```

The sweep files are in `configs/sweeps` (`main-grpo.yaml`, `main-dapo.yaml`, `main-rloo.yaml`). The code: `scaling.py`, `versus.py`, `scalingreport.py`.

If you've got this far I'd be very interested to know your thoughts on two particular things: how I've accounted for compute and my own take on why the backtests missed.

Next I'm extracting ScaleLab's run health detectors into their own standalone library called rlvitals which will be usable with any RL trainer. I'll report back on whether those actually do catch any real training failures (pass or fail).

Thank you for reading!

[^1]: **Character level models:** rather than reading in multi-character chunks the models in this study read and write one character (letter, digit or symbol) at a time.
[^2]: **Non-embedding parameters:** these are the parameters where the actual computation in the transformer takes place (i.e. the parameters in the Self-Attention and Feed Forward (MLP) layers) i.e. where the actual problem solving occurs.
[^3]: **Warm start:** a base model trained from scratch on worked arithmetic solutions (next-token prediction), whose weights are used to initialize a new RL training job.
[^4]: **GRPO:** Group Relative Policy Optimization. *DeepSeekMath: Pushing the limits of mathematical reasoning in open language models* [Shao et al., 2024].
[^5]: **DAPO:** Decoupled Clip and Dynamic sAmpling Policy Optimization. *DAPO: An open source LLM reinforcement learning system at scale* [Yu et al., 2025].
[^6]: **RLOO:** REINFORCE Leave-One-Out. *Buy 4 REINFORCE samples, get a baseline for free!* [Kool et al., 2019]; *Back to Basics: Revisiting REINFORCE style optimization for learning from human feedback in LLMs* [Ahmadian et al., 2024].
[^7]: *The Art of Scaling Reinforcement Learning Compute for LLMs* [Khatri et al., 2025].
[^8]: *Scaling Behaviors of LLM reinforcement learning post-training: An empirical study in mathematical reasoning* [Tan et al., 2025].
[^9]: **Greedy pass@1:** the % of problems the model gets correct on the very first attempt (no retries, no random guessing). At each step the model just picks its single highest probability next token.
[^10]: **Loss aggregation:** just the order in which the training loop averages the token losses across a batch and whether or not short answers and long answers are given equal weight. In a given training step the model will compute a loss value for every token (character) in every generated answer and there are two ways used here to aggregate those thousands of individual losses down to a single number for the update. GRPO will first average the token losses within each answer, then average across answers. Each answer is given equal weight so the tokens in the short answer get a bigger update than the tokens in the long answer. Both my DAPO-style variant and the DAPO paper simply average across all the surviving tokens at once, giving every token equal weight regardless of answer length.
[^11]: **Overlong shaping (16-token buffer):** GRPO just effectively ignores the answer length up to the max. My DAPO-style variant on the other hand smoothly decays the reward for a correct answer from 1 to 0 over the final 16 tokens prior to the cutoff. So with a 100 token limit as an example, a correct answer under 84 tokens would get the full 1.0, whereas one that's in the final 16 token window would be smoothly decayed down to 0.
[^12]: **Flat groups:** the prompts where all 8 generated answers get the same reward (i.e. either all 8 are correct [1,1,1,1,1,1,1,1] or all 8 are wrong [0,0,0,0,0,0,0,0]). Since each answer is scored against the group average every answer gets zero advantage and they therefore teach the model nothing. You'd want to simply ignore these completely as they represent a wasted backward pass.
[^13]: *Understanding Reasoning from Pretraining to Post-Training* [Shen et al., 2026].
[^14]: **"Clip-higher":** increases the clip value on the amount a single training step can change a character's probability. Standard GRPO clips both the drop and the rise at 20% (0.2/0.2); clip-higher (0.2/0.28) allows the character probability to rise by up to 28% (0.28) while still clipping the drop at 20% (0.2). This gives a bit more room for rare exploratory characters to grow when they happen to be the ones that lead to the correct answer.
[^15]: **Nats per token:** A "nat" (short for natural unit of information) is the same as a bit, just on a different scale (i.e. measuring distance in km rather than miles). It's a measure of how uncertain the model is on average when picking the next character (using natural logs rather than base 2 logs which give bits). The higher the number the more it's still exploring, the lower the number the more it will always pick the same character.
