# Generative Doppler

**How much can we infer from four consecutive echoes when tissue and blood move together?** We test fixed-rate imaging first and keep pulse timing as a separate acquisition control.

[Four-pulse simulation](#what-do-four-consecutive-echoes-tell-us) · [Measured signals](#does-the-model-transfer-to-measured-echoes) · [Timing controls](#how-does-changing-the-clock-affect-aliasing) · [Demo](demo.ipynb)

## Which part of the next echo is predictable from four measurements?

**Advecting speckle improves future log loss and optical velocity over a phase-only flow model on all three pumps. A slow-only acoustic model with the same supervised velocity head still has lower average velocity error.** On pumps 120 and 160, removing the predicted flow component even improves the squared error of the IQ forecast.

![Predictive log loss, optical velocity error and effect of removing the flow mean on three excluded pumps](results/generative/separated_echo.png)

| Acoustic model | Bits per future IQ | Optical RMSE (mm/s) | IQ MSE | MSE without flow mean | MSE without slow mean |
|---|---:|---:|---:|---:|---:|
| Slow | 2.6698 | 36.11 | .8827 | .8827 | 1.0090 |
| Phase | 2.6523 | 38.92 | .8814 | .8708 | .9792 |
| Advect | 2.6224 | 37.47 | .8751 | .8680 | .9920 |

**Representation.** A network maps position and normalized correlations between four echoes in two views to vector velocity, component powers, decorrelation and slow phase drift. A proper complex Gaussian model adds slow clutter, flow and white noise covariances. The slow phase moves by at most .12 rad per echo. Phase ties flow phase to predicted velocity. Advect also translates the correlation envelope at 4 ms intervals using lateral and axial scales .72 and .35 mm. For each of three patch rows in each view, condition the next four echoes at three lateral pixels jointly on the first four. Separate cross-covariances yield additive conditional means. The last two columns remove one mean after fitting, keeping the other fixed.

**Protocol.** Reuse Twente vortexflow (Zorgdrager et al., Open-H-RF, CC BY 4.0). Each split uses four early 3.4 V windows per source pump and two later 7.1 V windows on the excluded pump. Normalize by past RMS only. Train for 320 AdamW steps on future log loss in bits plus optical vector squared error divided by 2,500. Only four echoes enter inference. Average scores equally over pumps, using 2,352 site-packets and 1,058 valid optical estimates. These sites are correlated. One seed per split.

**Interpretation.** Optical RMSE for Advect is 33.41, 23.55 and 55.45 mm/s on pumps 80, 120 and 160. The Slow model reaches 35.41, 23.30 and 49.64. Predictive density rewards covariance as well as mean accuracy. Without isolated tissue and blood IQ, physical attribution remains unverified. The earlier timing benchmark uses different windows within each packet.

[Per-pump and per-window scores, component energies and ablations](results/generative/separated_echo.json). Reuse the Twente cache or enable the range reader.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_separated_echo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python separated_echo.py cache
```

## Which four pulse times predict both future IQ and optical velocity?

**A wider span improves the acoustic forecast on all three held-out pumps. Velocity RMSE increases from 37.17 to 39.64 mm/s on average.** The joint score is essentially tied with four recent echoes. For velocity alone, keep consecutive sampling on this benchmark.

![Each point is a timing pattern. Lower future IQ loss and lower velocity error are better.](results/generative/pulse_design.png)

| Timing rule | Bits per complex IQ | Velocity RMSE (mm/s) | IQ MSE | Joint loss |
|---|---:|---:|---:|---:|
| Recent | 2.9056 | 37.17 | .8889 | 3.2773 |
| Even | 2.8707 | 43.23 | .8610 | 3.3030 |
| IQ | 2.8698 | 42.99 | .8596 | 3.2998 |
| Velocity | 2.8807 | 38.94 | .8709 | 3.2701 |
| Joint | 2.8818 | 39.64 | .8715 | 3.2782 |

**Design.** Replay Twente vortexflow (Zorgdrager et al., Open-H-RF, CC BY 4.0) at 4 ms resolution. Fix the last observation at 60 ms so every design predicts the same future at 64–76 ms. Enumerate all 455 choices of three earlier instants. Recent uses 48, 52, 56, 60 ms and Even uses 0, 20, 40, 60 ms. Joint minimizes future negative log likelihood in bits per complex value plus .01 times vector RMSE in mm/s. Trading 0.1 bit for 10 mm/s is a design choice. Weights from .0025 to .04 all give worse average velocity than Recent.

**Selection.** On each split, fit on four early 3.4 V windows of one source pump and validate on the other, then reverse roles and average scores. Select the schedule on these sources alone. Refit on both and evaluate two late 7.1 V windows from the excluded pump. Mean scores give each pump equal weight. Three disjoint 20-frame episodes per window and 49 sites give 882 acoustic site-episodes and 417 valid optical targets. Sites within a window are dependent.

| Excluded pump | Selected times (ms) | Optical targets | Recent → Joint RMSE (mm/s) |
|---|---|---:|---:|
| 80 | 0, 24, 32, 60 | 240 | 36.29 → 40.39 |
| 120 | 4, 28, 32, 60 | 113 | 24.48 → 28.10 |
| 160 | 0, 4, 8, 60 | 64 | 50.74 → 50.43 |

**Models.** Normalize each patch by its final echo RMS. Fit complex ridge regression with joint four-frame Gaussian residuals for IQ. For velocity use ridge regression on site coordinates and the six complex pair correlations in each receive view. Average at least two valid optical displacements in the last 12 ms. Only four acoustic echoes enter either predictor. The optical window favors recent motion. The previous neural forecast used different scaling, so compare scores within this replay. Prospective hardware timing remains untested.

[Source validation, held-out scores for all schedules and sensitivity](results/generative/pulse_design.json). Reuse the Twente cache or enable the range reader.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_pulse_design
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pulse_design.py cache
```

## Can two recent echoes select two earlier ones for forecasting?

**On Twente, adaptive selection gains .074 bits per complex IQ value over four consecutive echoes. A fixed pair chosen on the training data gains .084 bits.** Rotating the learned decisions across sites gives nearly identical average performance to adaptive selection. The evidence supports changing the spacing more strongly than site-specific adaptation.

![Log score gain over the last four echoes, future IQ error over time and the distribution of selected lag pairs.](results/generative/future_echo.png)

| Four-input rule | Bits per IQ ↓ | Scaled MSE ↓ | 90% coverage |
|---|---:|---:|---:|
| Last four | 2.2962 | .7739 | 89.1% |
| Training-best fixed pair | 2.2119 | .7454 | 90.8% |
| Adaptive | 2.2226 | .7478 | 90.65% |
| Rotated decisions | 2.2223 | .7496 | 90.6% |
| Uniform pair | 2.2414 | .7532 | 90.5% |
| Hindsight oracle | 2.0520 | .7086 | 91.8% |

**Decision.** For each 20-echo episode, observe echoes 14 and 15 and request two earlier echoes from indices 0, 4, 8, 10, 12 and 13. The selector receives only the two recent echoes. It predicts relative log loss for 15 actions from their complex Gram matrices. At training time the frozen forecaster scores every pair and the selector regresses clipped relative losses. At test time the forecaster reads exactly four echoes. This is retrospective selection from a 16-echo buffer and assumes access to archived samples. The oracle uses the future and is only a diagnostic.

**Generative model.** Scale each episode by the RMS of the two recent echoes. A neural network maps four-echo Gram matrices and lag coordinates to complex linear prediction weights and a real Cholesky factor. A proper complex Gaussian generates the next four echoes jointly at 4, 8, 12 and 16 ms. Each of the 18 patch and receive-view traces shares the same conditional temporal covariance. The loss factorizes across traces. Coverage counts marginal complex disks. The score uses pilot-normalized units. Persistence gives MSE 1.4271.

**Transfer.** Reuse Twente vortexflow (Zorgdrager et al., Open-H-RF, CC BY 4.0). Fit on four early 3.4 V windows of each of the other two pumps. Evaluate two 7.1 V windows per held-out pump, three disjoint episodes per window and 49 sites. Average three training seeds on the same 882 site-episodes. Adaptive gains versus recent are +.216, −.009 and +.014 bits for pumps 80, 120 and 160. The fixed pair is selected per fit. The shift control averages 48 nonzero cyclic rotations of the decisions within each episode. The measured outcome is future acoustic IQ, which can include tissue and clutter. It does not validate blood velocity.

[Per-window scores, action counts, decision shifts and horizons](results/generative/future_echo.json). Reuse the Twente cache or install the range reader as below.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_future_echo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python future_echo.py cache
```

## Do longer ensembles recover finer fluctuations?

**On 426 fixed Twente targets, longer temporal averages lose the small four-echo advantage at 5.41 mm.** No combination beats the zero-fluctuation predictor when training and test sites are both matched across optical widths. This tests two ways of using context. An optimal estimator could always ignore extra echoes.

![Skill relative to shared optical energy at three optical widths with 2 mm spatial smoothing. The two rows differ in training masks. Vertical scales vary.](results/generative/scale_budget.png)

| Optical width, mean pooling | 4 echoes | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| 1.86 mm | −32.5% | −33.1% | −23.5% | −28.0% | −91.0% |
| 3.64 mm | −4.4% | −4.8% | −7.2% | −20.7% | −59.7% |
| 5.41 mm | +6.0% | +2.5% | −2.3% | −17.3% | −41.7% |
| 5.41 mm, matched training too | −2.0% | −4.5% | −15.3% | −49.5% | −41.6% |

**Measurement.** Reuse the two split optical displacements and the four-echo regression below. Hold the original target time fixed. Extend in contiguous blocks of four echoes, forward for the first 64-frame window and backward for the second. The 64 echoes span 252 ms. The two windows can overlap in IQ support. Mean averages block features. Context presents the target features and the average of all other blocks separately. Both use within-block correlations. Neither estimates a single velocity over a longer optical interval. Train on early 3.4 V windows of the other two pumps. An additional window at start 192 supplies IQ context only. Test two 7.1 V windows per excluded pump. Recompute all three spatial supports with and without matching the training masks. The four-echo cases reproduce the previous scores.

**Alignment.** Repeat all 8⁶ synchronized shifts of the predictions, and 8³ shifts tying both windows of each pump. Also hold the target packet fixed and shift only the additional Context features. For smoothed 5.41 mm targets with width-specific training, the 16-echo Context score is −11.0% of shared energy. Correct alignment nevertheless improves over the mean context shift by 28.4% of total optical energy. At 64 echoes that advantage is −5.3%. These descriptive controls span overlapping windows and many comparisons. They measure predictive skill under this pipeline, without estimating mutual information. The finest optical width has a particularly unstable denominator.

[Per-pump, window and shift results for every setting](results/generative/scale_budget.json). Twente vortexflow by Zorgdrager et al., Open-H-RF, CC BY 4.0. Use the range reader and dependencies below. The script fills missing ensemble caches.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_scale_budget
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scale_budget.py cache
```

## How much optical fluctuation energy can four echoes predict?

**A small gain at coarse optical resolution disappears when training also uses common sites.** With 5.41 mm optical windows and smoothed IQ features, vector RMSE falls from 8.375 to 8.130 mm/s on the same 426 targets. Restricting training to sites valid at all three widths raises it to 8.454 mm/s. This experiment measures the performance of one predictor. It cannot establish an acoustic information ceiling.

![Shared optical energy for two error assumptions, followed by skill relative to that energy on common test and common training plus test sets. The panels use different scales.](results/generative/optical_resolution.png)

| Optical width | Shared / total | Center | Patch | Smooth | Smooth, common training |
|---|---:|---:|---:|---:|---:|
| 1.86 mm | 9.2% | −12.5% | −26.7% | −32.5% | −77.8% |
| 3.64 mm | 95.4% | −8.2% | −4.9% | −4.4% | −9.8% |
| 5.41 mm | 96.0% | −2.4% | +4.1% | +6.0% | −2.0% |

**Optical uncertainty.** On Twente vortexflow (Zorgdrager et al., Open-H-RF, CC BY 4.0), track disjoint frame pairs 0→1 and 2→3 within each four-echo packet. Repeat normalized correlation with 21, 41 and 61 pixel templates. Require interior peaks above .35 for both pairs and at least three valid packets per site and window. For temporally centered velocities a and b, define y = (a+b)/2, total energy T = Σ‖y‖², disagreement N = Σ‖a−b‖²/4 and shared energy S = T−N = Σa·b. For independent zero-mean errors on the same velocity, N estimates noise energy. True changes over the 8 ms midpoint gap also enter N. Under equal error variances and correlation .25, replacing N with 1.25 N / .75 gives shared fractions −51%, 92% and 93%. The negative estimate flags an unstable denominator.

**Prediction.** Fit a ridge regression (penalty .25) on standardized within-site lag features and first differences from the other two pumps at 3.4 V. Compare one IQ location, a 3×3 patch at .75 mm spacing and Gaussian smoothing of patch features across sites (2 mm standard deviation). These supports probe spatial averaging without assuming a measured point spread function. Each prediction uses four echoes. Center predictions and references within site and window for scoring only. Skill is (T − Σ‖y−prediction‖²) / S. Negative scores lose to predicting no fluctuation.

**Selection.** Test two 7.1 V windows per excluded pump, eight packets per window. The common test mask yields 90 site-window groups with 346, 61 and 19 observations for pumps 80, 120 and 160. At 5.41 mm the smoothed scores are +3.3%, −2.5% and +15.5%. Using all 777 valid targets gives +5.8% overall. The common-test score ranks in the top 1.08% of all 8⁶ synchronized shifts, including the aligned case. This is exploratory across nine comparisons. Training on the intersection changes both sample size and composition. Even the best gain is fragile.

[Mask comparisons, window energies, per-pump summaries and shift scores](results/generative/optical_resolution.json). Reuse the ensemble64 caches below for starts 0, 64, 128, 256, 384 and 448 at each pump. The script also reads the corresponding camera frames.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_optical_resolution
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python optical_resolution.py cache
```

## What can four echoes tell us about local fluctuations?

**Four echoes and spatial position together predict total optical velocity with 31.96 mm/s vector RMSE. The conditional three-component mixture improves total log loss but raises the local fluctuation error from 11.86 to 12.86 mm/s.** The most reliable point prediction here is the estimated mean alone.

![Mean predictor ablations, total and local vector error, log loss and synchronized shifts. Vertical lines span three training seeds.](results/generative/local_mixture.png)

| Fluctuation model | Total RMSE | Local RMSE | Total log loss | Local log loss | Local 90% coverage |
|---|---:|---:|---:|---:|---:|
| Unconditional mixture | 31.96 | 11.86 | 13.656 | 10.455 | 91.4% |
| Conditional Gaussian | 32.09 | 12.65 | 13.531 | 11.325 | 83.0% |
| Conditional mixture | 32.14 | 12.86 | 13.077 | 11.190 | 81.5% |

**Separate targets.** Average valid optical vectors at each site over eight candidate packets in a 64-frame window. Learn that mean by ridge regression using position, complex lag correlations and first differences from a single four-echo packet. Position alone gives 39.42 mm/s, IQ alone 35.40 and both 31.96. At test time the model never receives the optical mean or any neighboring packet. Subtract the measured site mean only to define fluctuation labels. Require three valid packets per site for this analysis, retaining 959 of 1,058 targets. This empirical centering induces dependence between residuals, which also include optical noise.

**Generative law.** A 16-unit network predicts weights, means and diagonal scales of three Gaussian components from four echoes. Fit by maximum likelihood on residuals. The unconditional control receives zero features. Add the common estimated mean and its diagonal training error variance when sampling total velocity. Draws and exact log densities are available. The table averages three fits without extra smoothing. Log loss uses bits per two-component vector in mm/s. Coverage pools the two marginal intervals. Total 90% coverage is 87.4% for the conditional mixture.

**Transfer and controls.** Use four early windows from the other two pumps for each excluded setting. On the two later windows per setting, enumerate the same 262,144 synchronized temporal shifts as below. The mixture gains .0243 bits per target over shifts when the whole input moves. Freezing the estimated mean and shifting only the residual law gives −.0013 bits. With 15 mm/s smoothing the respective gains are .0132 and .0036 bits. The local-only gain without smoothing varies from −.0469 to +.0934 across seeds. Better total density scores provide little evidence for reliable recovery of individual fluctuations.

[Scores, coverage and window sums by fold and seed](results/generative/local_mixture.json). Use the Twente ensemble caches below (Zorgdrager et al., Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_local_mixture
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python local_mixture.py cache
```

## Does the temporal order of IQ coherence predict velocity?

**On 1,058 Twente targets, dynamic vector RMSE falls from 39.02 to 37.43 mm/s between four and 64 echoes. A static velocity model reaches 37.46 mm/s.** Most of the improvement with additional echoes is also available to the static model.

![Gain over each fitted prior, gain over synchronized temporal shifts and vector error against optical measurements](results/generative/continuous_flow.png)

| Echoes | Static RMSE | Dynamic RMSE | Reversed RMSE | Dynamic gain (bits) | Excess over shifts (bits) |
|---:|---:|---:|---:|---:|---:|
| 4 | 39.02 | 39.02 | 39.02 | .15659 | .00032 |
| 8 | 38.50 | 38.55 | 38.57 | .18205 | .00637 |
| 16 | 38.27 | 38.31 | 38.46 | .19383 | .01148 |
| 32 | 38.00 | 37.96 | 38.22 | .20542 | .00900 |
| 64 | 37.46 | 37.43 | 37.49 | .22928 | .01508 |

**Generative model.** Compute complex coherence across nine pixels for every consecutive echo pair in both views, including pairs crossing four-echo boundaries. Jointly model the four real coherence components and the two optical velocity components with a continuous-time Gaussian process. Sum a constant latent term, two Ornstein–Uhlenbeck processes with learned time scales, and independent measurement noise blocks. Fit positive semidefinite covariance factors to standardized lagged moments up to 192 ms, using available optical pairs only. Exact Gaussian conditioning gives a joint predictive law at arbitrary query times. The draw function samples complete velocity trajectories.

**Controls.** Train on four early windows from the two other pumps per fold. Learned time scales range from 19.7 to 36.8 ms and 89.3 to 120.0 ms. The static fit restricts velocity coupling to the constant component, retaining temporal correlations in IQ. Reversal flips the coherence sequence within each ensemble while preserving complex values. At four echoes the target is centered, making reversal equivalent under this symmetric kernel. Longer supports extend to one side as below.

**Interpretation.** Use the same targets, 15 mm/s smoothing and all 262,144 synchronized shifts. The prior alone gives 41.58 mm/s. At 64 echoes shifting retains .21420 bits of the .22928 gain. The excess is .0038, −.0016 and .0860 bits at settings 80, 120 and 160. The paired dynamic advantage over static exceeds the mean shifted difference by .00394 bits, with 32.0% of shifts at least as favorable. Reversal costs .26 mm/s at 32 echoes but .06 at 64. Overlap, three pump settings and the Gaussian coherence approximation limit interpretation. These results do not establish a physical optimum or a universal loss of information at 64 echoes.

[Learned kernels, individual folds, alternate smoothing and paired ranks](results/generative/continuous_flow.json). Reuse the Twente ensemble caches below (Zorgdrager et al., Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_continuous_flow
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python continuous_flow.py cache
```

## How much velocity information survives at each echo budget?

**On the same 1,058 Twente optical targets, the gain over shifted IQ peaks at 16 echoes with averaged block evidence and at 32 with summed evidence.** The optimum depends on how strongly we trust successive blocks. All five lengths retain a positive alignment advantage with the optically calibrated advection model.

![Optical calibration with fixed and advected envelopes, comparing average and summed block log likelihood](results/generative/echo_budget.png)

| Echoes | Mean gain over prior | Mean shifted | Mean excess | Sum excess | Sum vector RMSE (mm/s) |
|---:|---:|---:|---:|---:|---:|
| 4 | .05916 | .04966 | .00950 | .00950 | 40.07 |
| 8 | .06345 | .05209 | .01137 | .02204 | 40.01 |
| 16 | .06664 | .05377 | .01287 | .04576 | 39.68 |
| 32 | .06490 | .05413 | .01076 | .06703 | 38.97 |
| 64 | .05261 | .04918 | .00343 | .04024 | 38.93 |

**Matched observations.** Keep the frozen leave-one-pump-out priors, temperatures, velocity grid and 15 mm/s optical smoothing from the four-echo test below. For each of the eight target times in each 64-frame window, retain its original four echoes. Add adjacent four-echo blocks to the right for the first window (384) and to the left for the second (448). All RF support lies in frames 384–511, with no wrap. This offline comparison uses overlapping supports. Each block retains its own normalization and the original likelihood. Averaging holds the total evidence weight fixed. Summation assumes conditional independence across blocks. Neither captures long-lag phase explicitly.

**Same permutations.** Within each of six windows shift the eight complete input ensembles together across all sites. Enumerate all 262,144 joint shifts, including zero, and use identical shifts to compare each length with four. Preserve every optical validity mask. The automated test checks all four-echo window sums against the earlier benchmark. Scores are in bits per target. The rank is descriptive because adjacent ensembles overlap and two windows share each acquisition.

**Interpretation.** Averaging changes vector RMSE by less than .05 mm/s across lengths. With summed evidence the gain over the prior reaches .4190 bits at 64 echoes, of which .3787 survives shifting. At 32 echoes the excess is .0546, .0209 and .1924 bits for settings 80, 120 and 160. These predictive scores depend on the decoder, smoothing and temporal support. They cannot establish an intrinsic mutual information limit.

[All settings, shifted sums, paired ranks, valid-only donors and eight-way scores](results/generative/echo_budget.json). Includes both envelopes, IQ-only fits and smoothing widths 7.5, 15 and 30 mm/s. Reuse the Twente caches (Zorgdrager et al., Open-H-RF, CC BY 4.0) and advective_iq.json.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_echo_budget
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python echo_budget.py cache
```

## What do four echoes add to the flow prior?

**With optical calibration and advection, the four echoes gain .0592 bits per optical target over the fitted prior. Shifting the IQ packets still gives .0497 bits.** The alignment-specific difference is .0095 bits. The size of this difference depends on how velocity uncertainty is modeled.

![Optically calibrated models by excluded pump. The middle panel shows the central 95% of the centered shift distribution with vertical lines.](results/generative/iq_gain.png)

| Envelope and fit | Aligned gain | Mean shifted gain | Excess | Eight-way score |
|---|---:|---:|---:|---:|
| Fixed, optical | .0637 | .0549 | .0089 | .0080 |
| Advected, optical | .0592 | .0497 | .0095 | .0084 |
| Fixed, IQ only | .3390 | .3025 | .0364 | −.2037 |
| Advected, IQ only | −1.7010 | −1.7324 | .0314 | −.5198 |

**Scoring.** Freeze the leave-one-pump-out fits below. Recompute the likelihood using exactly the four observed echoes of each 3 × 3 patch. For each of 1,058 valid Twente velocities, take the base-two log density ratio with and without IQ at the measured optical vector. Smooth each discrete velocity atom by an isotropic Gaussian with 15 mm/s standard deviation. The prior retains the fitted mixture weights and probe orientation. The eight-way score compares aligned density with the mean density across the eight possible packets at the same site. Negative values indicate worse matching than uniform guessing. These predictive scores depend on the decoder and do not determine the physical mutual information.

**Permutation check.** Within each of six 64-frame windows shift the eight input packets cyclically, using one common shift across all locations. Evaluate all 8⁶ = 262,144 combinations, including alignment. This preserves setting, window, spatial correlations and site. For the optically calibrated advected model, 3.38% of shifts score at least as well as alignment. Temporal exchangeability is uncertain and the windows share acquisitions. Treat this rank as descriptive. Restricting donors to optically valid packets at the same site gives .0087 bits excess. With smoothing widths 7.5 and 30 mm/s the full shift comparison gives .0127 and .0030 bits.

**Interpretation.** IQ-only advection moves the latent mixture by 2.657 bits on average (posterior-to-prior KL), yet reduces the log score against optics. A large posterior update can be misleading. The optical comparison uses 619, 276 and 163 targets at settings 80, 120 and 160. Its pooled score weights targets equally.

[All window sums, shift ranks and sensitivity checks](results/generative/iq_gain.json). Use advective_iq.json and the Twente ensemble caches below (Zorgdrager et al., Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_iq_gain
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python iq_gain.py cache
```

## Does moving the blood speckle improve velocity estimates?

**Advection improves the likelihood of missing echoes on all three excluded Twente pump settings. Optical velocity error increases on all three.** Fitting the velocity weights to optical displacement reduces error, but removing the IQ evidence from those weights gives nearly the same result.

![Held-out IQ likelihood, vector RMSE and velocity coverage for three Twente pump settings](results/generative/advective_iq.png)

| Mixture weights | Envelope | Masked IQ NLL ↓ | Optical RMSE (mm/s) ↓ | 90% velocity coverage |
|---|---|---:|---:|---:|
| IQ only | Fixed | 2.789 | **49.87** | 97.6% |
| IQ only | Advected | **2.295** | 72.95 | 83.1% |
| Optical calibration | Fixed | 2.831 | 40.09 | 86.6% |
| Optical calibration | Advected | 2.369 | 40.07 | 86.8% |
| Optical calibration, prior alone | Advected | 2.374 | 40.03 | 86.7% |

**Physical control.** Each velocity determines the Doppler phases in both views. The blood covariance envelope between lateral pixels separated by r at pulse lag h scales as exp(−‖(r − v h Δt)/σ‖²/4 − .10 |h|). The control removes only the translation in this envelope. Use 4 ms between pulses, local Gaussian widths .72 and .35 mm, 0.75 mm pixel spacing, slowly decorrelating tissue and white noise. The normalized patch likelihood treats three rows and two views as independent given one velocity and power fraction. The 585 hypotheses span 15 transverse speeds, 13 axial speeds and three blood fractions. These widths and component laws are modeling assumptions.

**Learning.** Normalize each view from four echoes. Fit one log weight per hypothesis and an evidence temperature coefficient by conditional likelihood of echoes 5–8. The optical control instead fits the same parameters to in-fold optical velocity targets smoothed at 15 mm/s. Set the fitted coefficient to zero to isolate the optical prior. This retains the local probe orientation. Predict the posterior mean and use the smallest mean-centered disk containing 90% mass. Coverage on pump 160 with optical calibration and advection falls to 34.4%.

**Evaluation.** Leave each pump out. Train on 3,136 patches at 3.4 V from the other two pumps. Evaluate at 7.1 V and starts 384 and 448. Score 2,352 patches in nats per normalized complex echo. Pool 619, 276 and 163 optical targets at settings 80, 120 and 160 with at least two valid within-input displacement pairs. The constant training-fold mean gives 41.09 mm/s. These observations overlap spatially. Velocity errors from the previous single-pump test below use a different split.

[Fold results, fitted weights and optical errors](results/generative/advective_iq.json). Reuse the Twente ensemble caches below (Zorgdrager et al., Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_advective_iq
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python advective_iq.py cache
```

## Can we learn from missing IQ alone?

**Two components improve average prediction of the next four echoes. The velocity result depends on the acquisition.** The two-component model agrees better with Waterloo RF-derived maps, while a single component fits Twente optical velocities better. Training uses no teacher, velocity or optical targets.

![Mean conditional IQ loss, prediction error on a log scale and vector error. Dots show training seeds.](results/generative/missing_iq.png)

| Evaluation | IQ patches | One → two NLL ↓ | One → two NMSE ↓ | Last echo NMSE | Velocity labels | One → two RMSE (mm/s) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Twente pump 160 | 784 | 1.985 → 1.915 | .933 → .878 | 1.604 | 163 | 105.9 → 116.1 |
| Waterloo Acq2/3/10/20 | 4232 | −1.714 → −1.946 | .0454 → .0146 | .0040 | 640 | 375.1 → 259.2 |
| Waterloo Acq0/1 | 2116 | −1.890 → −2.085 | .0422 → .0166 | .0048 | 320 | 403.3 → 108.9 |

**Conditional law.** For each view use the RMS and raw and centered lag correlations of a 3 × 3 patch from echoes 1–4 only. A shared MLP parameterizes proper complex Gaussian covariances. Each component has kernel power × exp(i × phase × lag − width × |lag|). Add white noise. The tissue phase lies within ±0.2 rad per pulse with decay below .04. Blood spans ±π and decays faster. One unrestricted component plus noise provides the control. Optimize the Gaussian conditional density of echoes 5–8 using the Schur complement. The sampler draws blood, tissue and noise jointly and conditions their sum on the observed IQ. The constraints assign component names without identifying true sources.

**Split and metrics.** Fit on 3,136 eight-echo patches from Twente pumps 80 and 120 at 3.4 V (starts 0, 64, 128, 256). Test at 7.1 V (384, 448). Use the mean optical displacement velocity when at least two of the three within-input pairs are valid. Transfer directly to two Waterloo windows starting at 64 and 80. Score IQ at every interior site and velocity on the previous power mask. Invert the two observed view geometries using the free or blood frequency. Raw and centered lag-one RMSE are 139.0 and 157.4 mm/s on Twente, 385.7 and 368.8 on main Waterloo files. The latter maps share RF with the inputs.

**Limits.** Report means of packet-level NLL in nats per normalized complex echo and NMSE, pooling vector squared errors before the square root. Three training seeds, overlapping neighborhoods and previously explored recordings limit inference. Nominal 90% marginal IQ disks cover 91.5% on Twente and 99.8% on main Waterloo with two components. Waterloo NLL improves for two of three seeds. Simply repeating echo four beats both models on Waterloo NMSE. Coherent clutter can dominate this metric.

[Per-seed and window scores](results/generative/missing_iq.json). Reuse the Twente ensemble and Waterloo beam caches below (Zorgdrager et al. and Hsu and LITMUS, Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_missing_iq
python missing_iq.py cache
```

## Can temporal disagreement predict a harmful correction?

**On Waterloo the temporal model predicts a 40.8% chance of increasing squared velocity error. The measured rate against RF-derived velocities is 84.1%.** A stricter rule reduces the damage, but the original teacher remains preferable.

![Teacher and student errors and predicted versus observed risk on held-out Twente pumps and Waterloo recordings](results/generative/temporal_harm.png)

| Teacher rule | Four-echo RMSE on main files (mm/s) | Main 80% coverage | Development RMSE (mm/s) |
|---|---:|---:|---:|
| Original | 219.62 | 78.7% | 70.92 |
| Always correct | 282.95 | 34.5% | 208.08 |
| Static risk below .50 | 259.02 | 56.5% | 204.42 |
| Temporal risk below .50 | 279.65 | 54.4% | 208.08 |
| Temporal risk below .25 | 246.26 | 62.4% | 171.18 |

**Risk labels.** Fit the geometry-normalized correction on other Twente pumps. Label each excluded observation by whether applying it increases squared vector error against optical displacement. Train a regularized logistic model on these out-of-pump labels. The static model uses Gram and coherence features. The temporal model adds eight measures of disagreement between two disjoint 16-echo estimates within each 32-echo teacher. Filter each half separately using high-pass filtering or mean subtraction and compare vector distances, directions and magnitudes. Adjacent halves can share clutter, flow and systematic errors. Their statistical independence is unverified.

**Optical evaluation.** Repeat the whole fit inside each outer pump exclusion. On 353 test observations, static and temporal ROC AUC are .582 and .584. Brier scores are .256 and .257. The temporal model predicts 53.9% harm for 40.2% observed. The classifier estimates the probability of harm without modeling its magnitude.

**Transfer.** Refit on 846 Twente observations. Transfer without Waterloo labels. For each of the first two 32-echo packets, retain the original teacher when risk reaches the cutoff. Distill across opposite halves and predict from four echoes starting at 64 or 80. Score 640 later observations on Acq2/3/10/20 and 320 on Acq0/1 separately. A retrospective teacher audit uses 320 sites from echoes 64–95 on the main files against map 80. Static to temporal AUC drops from .511 to .413 and Brier increases from .251 to .376. On Acq3, risk averages 20.6% and 79 of 80 corrections worsen agreement. These files were examined before and neighborhoods overlap. Agreement with the RF-derived map does not establish physical velocity accuracy.

[Per-site risks, decisions through thresholds and student scores](results/generative/temporal_harm.json). Reuse transfer_trust.json and the Twente and Waterloo caches below (Zorgdrager et al. and Hsu and LITMUS, Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_temporal_harm
python temporal_harm.py cache
```

## When should a teacher correction abstain?

**Abstention limits the damage from full correction on Waterloo. It still misses harmful transfers.** The detector accepts 352 of 353 optical test observations on Twente and 148 of 640 early teacher targets on the four main Waterloo acquisitions. The retained targets all come from Acq2. On two development recordings it accepts 240 of 320 targets and student error more than doubles relative to the original teacher.

![Early packet novelty relative to the cutoff, teacher error and downstream four-echo error](results/generative/teacher_abstention.png)

| Strategy | Twente teacher | Waterloo student | Student 80% coverage | Development student |
|---|---:|---:|---:|---:|
| Original | 88.55 | 219.62 | 78.7% | 70.92 |
| Full correction | 52.79 | 282.95 | 34.5% | 208.08 |
| Previous soft gate | 82.13 | 217.06 | 73.5% | 93.77 |
| Local veto | 52.77 | 239.21 | 74.6% | 208.08 |
| Local and packet veto | 52.77 | 226.65 | 78.3% | 161.07 |
| Both vetoes plus soft gate | 82.13 | 219.68 | 78.7% | 85.88 |

**Learned support.** Append three log-transformed velocity magnitudes to the Gram and coherence descriptors below. Fit a one-class nearest-neighbor detector on Twente. Hold out each training pump in turn and measure standardized distances to the tenth neighbor on the other pumps. Use separate empirical 95th percentiles for sites and median window distances. On a veto retain the original single-filter vector and still produce a four-echo prediction. The hybrid is an exploratory follow-up. Neither cutoff uses Waterloo labels.

**Evaluation.** Report vector RMSE in mm/s. Repeat optical evaluation with the test pump excluded from all fits. Refit on 846 Twente observations. Each Twente calibration window pools two halves. Waterloo tests each 32-echo half separately on 80 power-selected sites. Six of eight early packets are rejected in Acq2/3/10/20, versus one of four in Acq0/1. Distill across the first 64 echoes and score later four-echo inputs at 64 and 80 against RF-derived velocities. The teacher panel uses a separate retrospective window as below. The earlier baseline errors are checked numerically. These exploratory files were previously examined. Source proximity does not guarantee transfer of the optical error law. Keep the original teacher as default.

[Novelty scores, thresholds and prediction errors](results/generative/teacher_abstention.json). Use transfer_trust.json and the same Twente and Waterloo caches as below (Zorgdrager et al. and Hsu and LITMUS, Open-H-RF, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_teacher_abstention
python teacher_abstention.py cache
```

## Can a confidence score tell when to transfer a teacher correction?

**The score is overconfident on Waterloo.** The estimated probability of improving a 32-echo teacher averages 46.9%. Against the RF-derived comparison map the correction helps in 15.9% of 320 cases (Brier .251, ROC AUC .511). On excluded Twente pumps the corresponding rates are 46.6% and 59.8% (353 cases, Brier .256, AUC .582).

![Teacher errors, expected and observed correction success and four-echo student errors by acquisition](results/generative/transfer_trust.png)

| Method | Twente teacher | Waterloo teacher | Waterloo four-echo student | Student 80% coverage | Development student |
|---|---:|---:|---:|---:|---:|
| Original single filter | 88.55 | 181.12 | 219.62 | 78.7% | 70.92 |
| Full correction | 52.79 | 253.84 | 282.95 | 34.5% | 208.08 |
| Fixed 10% | 83.29 | 176.87 | 220.95 | 75.6% | 80.81 |
| Confidence weighted | 82.13 | 189.08 | 217.06 | 73.5% | 93.77 |

**Geometry and confidence.** Convert phase pairs from three filters to Cartesian velocities with the local instrument matrix. Ridge regression learns a residual in their span from a normalized Gram matrix and symmetric coherence statistics. This removes ideal unwrapped phase scaling and respects changes of coordinates and constant view gains. Noise, wrapping and filter response can still depend on the probe. Train logistic regression on out-of-pump wins (lower squared vector error). For predicted probability p, use max(0, 2p−1) times min(1, q90/d)², where d is standardized tenth-neighbor distance to training data and q90 its held-out pump 90th percentile. The distance discount is heuristic. The fixed 10% comparison was added after examining the weights.

**Evaluation.** Errors are vector RMSE in mm/s. Use the optical split below with nested pump exclusion. Refit on 846 Twente observations and freeze before Waterloo. Distill the first 64 echoes in opposite halves, then predict from four echoes starting at 64 or 80 (640 observations from Acq2/3/10/20, 320 from Acq0/1 for development). Separately audit teachers using echoes 64–95 against map 80 after freezing predictions. No target maps train the correction. Spatial overlap and prior exploration limit generalization. The small pooled student gain comes with worse coverage and higher negative log likelihood (13.58 vs 13.49). Keep the original teacher as the default. Waterloo measures agreement with an RF-derived comparator, with no independent optical truth.

[Per-site errors, probabilities, weights and student scores](results/generative/transfer_trust.json). Reuse the Twente and Waterloo caches described below and optical_bias.json. Open-H-RF, Twente vortex flow (Zorgdrager et al.) and Waterloo carotid (Hsu and LITMUS), CC BY 4.0.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_transfer_trust
python transfer_trust.py cache
```

## Can optical references identify a shared teacher bias?

**The best Twente correction fails on Waterloo.** A conditional phase correction reduces 32-echo teacher RMSE from 80.71 to 34.00 mm/s on excluded Twente pumps. A constant optical velocity learned from the other pumps already reaches 38.99 mm/s. On four Waterloo files, conditional correction increases four-echo student RMSE from 246.25 to 285.70 mm/s. A fixed phase offset gives lower pooled error but poor interval coverage.

![Bias and RMSE of corrected teachers on Twente, followed by four-echo student error on Waterloo](results/generative/optical_bias.png)

| Correction | Twente teacher RMSE | Waterloo student RMSE | Waterloo 80% coverage |
|---|---:|---:|---:|
| Uncorrected three-teacher mean | 80.71 | 246.25 | 36.8% |
| Velocity offset | 79.26 | 221.78 | 48.4% |
| Phase offset | 79.21 | 185.91 | 46.5% |
| Conditional phase regression | 34.00 | 285.70 | 14.1% |
| Original single-filter reference | — | 219.62 | 78.7% |

**Optical anchor.** Average lag phases across the three filters below. Define common error as this mean minus the projection of optical velocity in each view. Shared physical bias, registration errors and phase wrapping remain confounded. Fit offsets or a ridge correction using phase mean and spread and lag magnitude statistics. Use 3.4 V Twente windows starting at 0, 64, 128 and 256. Evaluate at 7.1 V and starts 384 and 448, omitting the test pump from fitting. Each 32-echo site needs at least six valid optical displacement pairs out of 24. The 353 retained site-windows overlap spatially. Across them the norm of the mean vector error falls from 33.74 to 10.64 mm/s with conditional regression.

**Between devices.** Refit on all 846 eligible Twente training observations. The estimated mean phase error is (−1.030, −0.248) radians per pulse. Freeze corrections before distilling early Waterloo teachers into four-echo students as below. Score 640 later observations against RF-derived vectors. No Waterloo reference enters training. Phase correction improves over the original filter on Acq3 and Acq10 and deteriorates on Acq2 and Acq20. On two additional development files (Acq0 and Acq1, 320 observations) it scores 92.74 versus 70.92 mm/s for the original filter. These are exploratory comparisons on previously examined recordings. A common offset can absorb the source flow regime and may change under different steering and pulse intervals.

[Optical residuals and acquisition-level audit](results/generative/optical_bias.json). Use the existing six Waterloo beam and map caches, committed multi_teacher.json and Twente ensembles from ensemble64.py. Data from Open-H-RF, Twente vortex flow (Zorgdrager, Lajoinie, Versluis and the University of Twente Physics of Fluids Group) and Waterloo carotid (Hsu and LITMUS), CC BY 4.0.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_optical_bias
python optical_bias.py cache
```

## What can repeated teachers tell us about their errors?

**The pooled gain is driven by Acq10.** On 640 four-echo observations the joint model improves RMSE in Acq2 and Acq10 and deteriorates in Acq3 and Acq20. Excluding Acq10 raises its error relative to the original student from 107.84 to 122.17 mm/s. Repeatability alone gives overly narrow intervals.

![Four-echo estimates on four Waterloo acquisitions, with mean vector bias and coverage](results/generative/multi_teacher.png)

| Teacher model | Vector RMSE (mm/s) | Joint NLL | 80% marginal coverage |
|---|---:|---:|---:|
| Original | 219.62 | 13.49 | 78.7% |
| Previous simulation correction | 229.21 | 12.60 | 76.4% |
| Single repeated estimator | 210.42 | 18.52 | 48.3% |
| Three correlated estimators | 216.30 | 18.01 | 29.0% |
| Ignore between-estimator covariance | 214.31 | 17.70 | 30.2% |
| Anchor on consensus | 245.41 | 18.85 | 13.7% |
| Single, original covariance | 210.42 | 13.49 | 78.5% |
| Joint, original covariance | 216.30 | 13.63 | 75.8% |

**Within-file learning.** From each of two early 32-echo halves, estimate velocity by lag-one phase after high-pass filtering at 0.12 or 0.06 times Nyquist or subtracting the temporal mean. Use the union of the two top-80 power selections to fit a Gaussian latent velocity and correlated teacher errors per file. Half the covariance of paired differences estimates error covariance. The symmetrized cross-half covariance of teacher averages estimates velocity covariance. Project to positive semidefinite matrices and add a variance floor of 25 (mm/s)². Assume persistent velocities and independent errors across halves. Shared bias cannot be inferred from disagreement, so anchor the mean on the original filter and test the three-way average separately.

**Distillation.** Pair each conditional mean with four-echo inputs from the other half. Both halves contribute to the global error model. Add conditional velocity covariance to the student's residual covariance. After observing undercoverage we also retained the original student's covariance as an exploratory control. Predict at starts 64 and 80 before reading reference maps. Flow changes confound the repeatability estimate. The four previously examined Open-H-RF Waterloo carotid recordings (Hsu and LITMUS, CC BY 4.0) use RF-derived comparison vectors. Independent physical bias reduction remains unproven.

[Error covariances and per-site scores](results/generative/multi_teacher.json). Use the four beam caches and committed teacher_error.json.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_multi_teacher
python multi_teacher.py cache
```

## Does learning the teacher's error reduce self-supervision bias?

**The simulated correction transfers poorly.** On 2,048 new synthetic patches, conditioning on teacher errors reduces vector RMSE from 409.6 to 318.8 mm/s and signed speed bias below 200 mm/s from +22.57 to −0.77 mm/s. On the four Waterloo recordings the distilled student's error increases in three files. The original IQ student remains the stronger point estimator on average.

![Comparison of four-echo students by acquisition, including bias magnitude and marginal coverage](results/generative/teacher_error.png)

| Four-echo student | Vector RMSE (mm/s) | Joint NLL | 80% marginal coverage | Mean width (mm/s) |
|---|---:|---:|---:|---:|
| Original IQ teacher targets | 219.62 | 13.49 | 78.7% | 362 |
| Zero speed–error cross-covariance | 235.61 | 12.63 | 73.7% | 288 |
| Joint correction | 229.21 | 12.60 | 76.4% | 323 |
| Joint targets, omit teacher variance | 229.21 | 14.87 | 29.7% | 114 |

**Learning the joint distribution.** Generate 12,288 two-view, 32-echo IQ patches with the acquisition phase matrix, five blood tones per pixel and view around a common projected velocity, slow tissue and noise. Estimate a local joint Gaussian of 2D velocity v and teacher error e from the 192 closest simulations in centered lag phase and coherence features. Condition on the filtered teacher estimate z = v + e. Zeroing the cross-covariance gives 321.8 mm/s synthetic RMSE. The small extra gain from modeling dependence leaves most of the synthetic improvement attributable to the auxiliary features and prior. True velocities are available only in the simulator for fitting this error model.

**Temporal transfer.** On each acquisition, cross-fit two disjoint halves of the first 64 echoes as below. Distill conditional means into a four-echo IQ ridge model and add the site-averaged conditional velocity covariance to its residual scale matrix. Freeze predictions before reference scoring. Evaluate 640 power-selected observations at starts 64 and 80, reusing the original IQ scores below. The norm of the mean vector error changes from 48 to 104, 100 to 151, 318 to 309 and 1.4 to 3.5 mm/s on Acq2, 3, 10 and 20. Propagating uncertainty improves log score but cannot remove a systematic shift. Open-H-RF Waterloo carotid (Hsu and LITMUS, CC BY 4.0) provides RF-derived comparison vectors. These previously studied files cannot establish independent physical accuracy.

[Simulation audit and experimental scores](results/generative/teacher_error.json). Use the four existing Waterloo beam caches and committed early_teacher.json.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_teacher_error
python teacher_error.py cache
```

## Can early IQ replace supervised calibration?

**On four Waterloo files, learning from early IQ alone reduces pooled vector RMSE from 251.8 to 219.6 mm/s.** Reusing the pretrained hybrid as a feature extractor gives 219.4 mm/s. Within-file supervised adaptation still reaches 152.8 mm/s. The self-supervised methods require no Waterloo power or velocity maps for fitting.

![Results on the same later Waterloo windows for five training and calibration budgets](results/generative/early_teacher.png)

| Method | RMSE (mm/s) | Joint NLL (nats) | 80% coverage | Width (mm/s) |
|---|---:|---:|---:|---:|
| Frozen sensitivity mixture | 251.8 | 17.28 | 54.8% | 172 |
| Teacher mean alone | 238.3 | 13.66 | 79.6% | 428 |
| Self-supervised, IQ only | 219.6 | 13.49 | 78.7% | 362 |
| Self-supervised, hybrid | 219.4 | 13.56 | 78.0% | 376 |
| Early reference supervision | 152.8 | 10.40 | 83.8% | 201 |

**Cross-fitting.** Split the first 64 echoes into two contiguous halves. High-pass filter each teacher half in isolation. Rank sites by filtered central power and select 80. Pool lag-one products over each 3 × 3 patch, then invert the two-view phase matrix. Pair these pseudo-velocities with the eight four-echo packets from the opposite half and swap roles. The 1,280 paired examples per file share sites and targets. Fit a separate ridge model with a bivariate Student error distribution as below. The teacher mean drops all student features.

**Information budget.** IQ only uses four-echo lag velocities and coherence. Hybrid uses four-echo posterior moments from the frozen Twente and simulation model. Only its pretraining uses optical supervision. Generate predictions for all 529 interior sites at starts 64 and 80 before reading the evaluation maps. Score the same 640 power-selected observations as below. Reuse the frozen and supervised benchmark scores from the previous JSON. Those controls have access to reference information during calibration.

**Limits.** Hybrid improves on the frozen model in three files, with 133.7 versus 132.4 mm/s on Acq20. Coverage varies from 48.1% to 96.6%. At Acq10 the mean interval width reaches 851 mm/s. Near the flow boundary the hybrid RMSE is 237.9 versus 198.8 mm/s in the interior. Early teacher errors and changes in flow can both limit transfer. These previously examined Open-H-RF Waterloo carotid files (Hsu and LITMUS, CC BY 4.0) provide RF-derived vectors for evaluation. This tests temporal transfer within recordings.

[Per-site scores](results/generative/early_teacher.json). Use the same four Waterloo beam caches, Twente training cache and committed regime-transfer scores described below.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_early_teacher
python early_teacher.py cache
```

## When does an early reference improve four-echo inference?

**An acquisition-specific calibration reduces pooled vector RMSE from 251.8 to 152.8 mm/s.** The early reference mean alone reaches 172.6 mm/s. It beats the adapted model on two of four recordings and at the highest reference speeds.

![Four-echo errors near and inside flow boundaries, by reference speed, and coverage by file](results/generative/regime_transfer.png)

| Method | Vector RMSE (mm/s) | Joint NLL (nats) | 80% coverage | Width (mm/s) |
|---|---:|---:|---:|---:|
| Frozen sensitivity mixture | 251.8 | 17.28 | 54.8% | 172 |
| Fit on Acq0 and Acq1 | 219.6 | 14.23 | 27.9% | 73 |
| Persist early reference at same site | 202.1 | — | — | — |
| Within-file mean only | 172.6 | 10.56 | 83.2% | 232 |
| Within-file adaptation | 152.8 | 10.40 | 83.8% | 201 |

**Information budget.** Fit a separate ridge regression at start 32 in each of Acq2, Acq3, Acq10 and Acq20. It maps Cartesian means and marginal standard deviations from the frozen four-echo mixture to the RF-derived reference vectors at 80 power-selected sites. Fit a bivariate Student distribution with five degrees of freedom using residual second moments from five held-out blocks of sites sorted by lateral position. The mean-only control drops the IQ features. The pooled control uses early examples from Acq0 and Acq1. Frozen interval widths use Acq1. Later predictions use four echoes and the fitted parameters. Adaptation requires early reference vectors. It is supervised and specific to the recording.

**Evaluation.** Pool squared errors across 640 sites at starts 64 and 80 before taking the square root. This differs from averaging window RMSE over all three starts below. Sites and windows are correlated. RF-derived targets may share temporal information. These are exploratory temporal splits within previously examined recordings, without a new device or independent physical velocity labels.

| File | Frozen | Mean only | Adapted | Adapted coverage |
|---|---:|---:|---:|---:|
| Acq2 | 134.4 | 54.9 | 56.0 | 84.1% |
| Acq3 | 184.8 | 119.1 | 78.9 | 96.6% |
| Acq10 | 428.8 | 252.3 | 258.0 | 77.5% |
| Acq20 | 132.4 | 195.8 | 132.1 | 77.2% |

**Flow conditions.** Adapted errors rise from 98.7 to 177.3 to 246.8 mm/s in the reference speed bins below 300, 300 to below 600 and at least 600 mm/s (368, 177 and 95 sites). The early mean gives 233.3 mm/s in the fastest bin. These strata use reference speeds only for evaluation.

![Power maps with cyan flow contours and orange boundary and blue interior samples at start 64](results/generative/flow_edges.png)

**Boundary sensitivity.** Segment the smoothed Doppler power map at 65% of its 15th-to-98th percentile range. This estimates a flow boundary without anatomical wall labels. Count 323 points at most 1 mm inside the contour, including eight with zero distance, and 317 deeper inside. Adapted errors are 182.2 versus 115.3 mm/s. The edge has higher error in all four files. Varying the threshold to 55% or 75% gives 178.8 versus 133.4 and 173.6 versus 88.4 mm/s. Power selects calibration and evaluation sites. Distance is used only for evaluation.

[Per-site scores and distance checks](results/generative/regime_transfer.json). Use the same Twente and Open-H-RF Waterloo caches and attribution as below (Hsu and LITMUS, CC BY 4.0).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_regime_transfer
python regime_transfer.py cache
```

## Can a four-echo model learn when to trust the physical fit?

**On four additional Waterloo recordings the local gate gives almost the same vector error as the tone fit.** It loses to the previous sensitivity rule on joint log likelihood. Calibration on one file transfers unevenly.

![Four new recordings, vector RMSE, joint negative log likelihood and marginal interval coverage](results/generative/local_confidence.png)

| Model | Mean window RMSE (mm/s) | Joint NLL (nats) | Raw / calibrated 80% coverage | Calibrated width (mm/s) |
|---|---:|---:|---:|---:|
| Scaled tone | 217.27 | 23.62 | 45.2% / 54.1% | 162 |
| Residual | 221.22 | 18.44 | 36.7% / 75.0% | 367 |
| Sensitivity | 217.18 | **17.29** | 44.7% / 55.7% | 172 |
| Fitted constant | 217.23 | 17.67 | 45.2% / 54.3% | 164 |
| Local gate | 217.02 | 18.19 | 45.0% / 54.9% | 168 |

**Protocol.** Refit the same three Twente and simulation residual networks with the previous seeds and freeze them. Learn a scalar mixture weight for the residual expert against the scaled tone using Waterloo Acq0 reference vectors. Minimize joint negative log likelihood with a regularized logistic gate on each view's fitted energy fraction, absolute phase and spatial concentration of lag-one correlations, plus the absolute difference between fitted phases. The constant control fits just the intercept. Only the mixture depends on the gate. Calibrate all marginal interval widths separately on Acq1. NLL uses the original predictive density.

**Holdout.** Use [Open-H-RF Waterloo carotid](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/waterloo-carotid) (Hsu and LITMUS, CC BY 4.0). Each file supplies 80 sites in the upper 15% of Doppler power at starts 32, 64 and 80. The power map selects evaluation sites. Inputs use two views of a 3 × 3 patch over four pulses. The 960 correlated site-windows measure agreement with RF-derived vectors. These holdouts establish file separation only. Subject independence and physical accuracy remain unverified.

| File | Residual mass | Tone RMSE | Local RMSE | Local coverage |
|---|---:|---:|---:|---:|
| Acq2 | 20.3% | 125.74 | 125.96 | 62.1% |
| Acq3 | 2.0% | 219.72 | 219.84 | 36.5% |
| Acq10 | 5.8% | 405.78 | 404.07 | 36.3% |
| Acq20 | 11.0% | 117.83 | 118.20 | 85.0% |

**Failure analysis.** Only Acq10 improves in mean RMSE. In a retrospective check, 19 of its 240 sites have a tone versus projected reference discrepancy above π in at least one view. They account for 32% of its squared vector error. Just one projected reference lies outside the principal phase interval. This discrepancy alone cannot establish aliasing.

[Window metrics, gate coefficients, weights and phase diagnostics](results/generative/local_confidence.json). Prepare Twente and Acq0/1 caches as below, then fetch the required ranges of the four additional files.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_local_confidence
python water_holdout.py cache
python local_confidence.py cache
```

## Can a learned residual correct a four-echo tone fit?

**On Twente, learning phase errors reduces vector RMSE from 103.19 to 46.18 mm/s. Applying that correction unchanged worsens both Waterloo recordings.** A sensitivity-weighted mixture stays close to the fitted tone on Waterloo and improves mean error slightly, with incomplete interval coverage.

![Vector error, joint predictive likelihood and 80% interval coverage for five estimators](results/generative/tone_residual.png)

| Model | Twente RMSE | Acq0 RMSE | Acq1 RMSE | Calibrated marginal coverage, Twente / Acq0 / Acq1 |
|---|---:|---:|---:|---:|
| Tone | 103.19 | 86.98 | 61.21 | 78.9% / 100% / 100% |
| Sensitivity-scaled tone | 103.19 | 86.98 | 61.21 | 78.9% / 42.7% / 55.6% |
| Direct phase prediction | **42.49** | 96.12 | 80.61 | 82.5% / 47.7% / 53.8% |
| Residual | 46.18 | 98.84 | 80.85 | 81.7% / 50.6% / 51.0% |
| Gated mixture | 46.18 | **84.38** | **60.39** | 81.7% / 65.6% / 74.8% |

**Hybrid distribution.** Fit a sinusoid plus a complex offset per site on two views of four pulses. Append the two phase estimates and explained energy fractions to the normalized Gram and geometry features. Learn a mixture for the difference between projected optical velocity and fitted phase. Combine three six-component networks. Sample residuals in phase space, add the fitted tone and invert the phase matrix. The joint velocity log density includes the change of variables. Direct prediction uses identical inputs and training draws. All RMSE values are in mm/s.

**Exploratory transfer rule.** The tone control uses source RMS phase errors. A second control scales them by each projection row norm relative to its Twente median. Mix the residual distribution with this scaled tone, weighting the learned model by the mean sensitivity ratio clipped at one. This gives it about 12% weight on Waterloo. We introduced this rule after seeing weak transfer. No Waterloo labels enter training or interval calibration. These two recordings are development comparisons, requiring replication on new files.

**Uncertainty.** Adjust 80% interval widths using only the separate Twente window. On Waterloo the unscaled tone covers everything with a mean width of 635 mm/s. The gated widths are 148 and 144 mm/s. On Acq1 the scaled tone has a better joint NLL than the mixture (10.85 versus 10.89 nats). The gated RMSE gains over the tone are small and do not hold on every window. The previous Twente-specific conditional simulator still reaches 36.51 mm/s.

**Data.** Use 1,164 Twente optical targets and as many simulated packets per training seed, 1,382 independent-window calibration targets and 5,871 test targets across twelve pump-window groups. Reuse the two Open-H-RF Waterloo carotid recordings (Hsu and LITMUS) below with three windows of 80 power-selected sites per file. Their RF-derived reference vectors test consistency. A four-pulse estimate does not access the reference. The cache and source instructions are unchanged.

[All group scores, sensitivity and calibration factors](results/generative/tone_residual.json).

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_tone_residual
python tone_residual.py cache
```

## Can a phase posterior transfer between probes?

**A model trained on measured and simulated four-echo packets reduces Waterloo error relative to a demeaned lag estimate on both recordings. A fitted sinusoid with a constant background still agrees better with the supplied vector maps.**

![Four-echo velocity estimates on Twente and two Waterloo acquisitions](results/generative/probe_velocity.png)

| Vector RMSE (mm/s) ↓ | Twente | Waterloo Acq0 | Waterloo Acq1 |
|---|---:|---:|---:|
| Demeaned lag | 118.70 | 151.11 | 143.63 |
| Fitted tone and constant | 103.19 | **86.98** | **61.21** |
| Twente velocity supervision | 39.67 | 418.99 | 320.46 |
| Twente phase supervision | **39.09** | 300.63 | 173.41 |
| Simulated phase | 82.26 | 110.89 | 99.68 |
| Mixed phase with geometry | 46.40 | 116.88 | 95.45 |

**Representation.** Subtract the temporal mean and divide each view's 4 × 4 complex Gram matrix by its trace over a 3 × 3 patch. This removes constant clutter and a per-view complex gain. For two projections, the known phase matrix F contains transmit and receive directions, frequency, sound speed and pulse interval. The target phase per pulse is Fv. Push the mixture back to velocity through the inverse of F, retaining marginal variances for interval scores. The tone control profiles out site amplitudes and offsets over 256 phase candidates per view.

**Training.** Pool three six-component Gaussian mixtures. Compare direct velocity and unwrapped phase labels on 1,164 Twente optical targets. Simulation uses 16,384 packets with phase uniform in the principal interval, scatterer phase dispersion and receiver noise. The mixed model pairs 1,164 optical and 1,164 simulated packets, appending unit projection rows and log sensitivities and randomizing the simulated acquisition geometry. No Waterloo data enter fitting or interval scaling. The mixed and tone controls were added after inspecting the first transfer results. All comparisons reuse the windows below and are exploratory.

**Transfer limits.** The previous conditional model still reaches 36.51 mm/s on Twente. At least one reference phase exceeds the principal interval for 23.0% of Twente targets on average versus none of the selected Waterloo targets. Rescaling mixed 80% intervals on the separate Twente window yields 82.2% coverage on the Twente test but only 40.0% and 40.6% on Waterloo. A distribution calibrated across devices remains an open problem.

**Data.** Each dot is a pump-window group (Twente optical displacement, 5,871 targets) or a four-pulse window (Open-H-RF Waterloo carotid, Hsu and LITMUS, 80 power-selected sites per window). Waterloo vectors are estimates from the same RF. These recordings measure consistency with a different probe and reference method. The split, data credits and cache preparation are detailed below.

[All group scores and width multipliers](results/generative/probe_velocity.json). Use the same prepared caches as the next section.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
python -m unittest test_probe_velocity
python probe_velocity.py cache
```

## How well do calibrated four-echo intervals transfer?

**On Twente, conditional calibration improves vector RMSE over global calibration at all four window starts when averaging across pumps. The frozen model loses to a lag estimator on both Waterloo recordings.**

![Four-window Twente error, pump-specific coverage and independent device comparison](results/generative/transfer_calibration.png)

| Twente estimate | Vector RMSE ↓ | 80% coverage | Width | Interval score ↓ |
|---|---:|---:|---:|---:|
| Training mean | 39.58 | — | — | — |
| Global | 38.89 | 59.1% | 37.46 | 115.37 |
| Global rescaled | 38.89 | 83.4% | 71.54 | 103.67 |
| Conditional | 36.51 | 62.7% | 38.22 | 104.18 |
| Conditional rescaled | 36.51 | 84.3% | 68.17 | 96.41 |

**Optical validation.** Use the archived forward calibrations fitted on 1,164 optical targets from frames 448–511 at 7.1 V. Refit the three inverse networks per method and pool all 18 mixture components before scoring. The earlier benchmark averaged scores across seeds. Reserve 1,382 separate optical targets at 7.1 V (384–447) for interval calibration. Test 5,871 targets at 3.4 V in four 64-frame windows per pump starting at 0, 64, 128 and 256 (4,556 targets beyond the first window). Each estimate sees two views of a 3 × 3 patch over four pulses. Average equally over the 12 pump-window groups. Sites and windows are correlated. Pump settings occur in training.

**Uncertainty.** Multiply the central 80% interval widths about their midpoints by the pump-balanced 80th percentile of absolute deviations divided by half-width (1.784 conditional, 1.910 global). Interval score is width plus ten times distance outside the interval. Report marginal coordinate coverage and use mm/s for all dimensional scores. Conditional coverage after scaling is 96.9%, 83.8% and 72.0% at 80, 120 and 160 V. The interval score worsens at 80 V. Marginal calibration does not guarantee conditional or joint coverage.

| Waterloo vector RMSE (mm/s) | Zero | Lag | Frozen | Phase conversion | Converted 80% coverage |
|---|---:|---:|---:|---:|---:|
| Acq0 | 459.6 | 151.1 | 414.0 | 277.8 | 57.5% |
| Acq1 | 370.4 | 143.6 | 334.9 | 224.7 | 51.5% |

**Device shift.** Open-H-RF Waterloo carotid (Hsu and LITMUS, CC BY 4.0) uses a 5 MHz linear probe. Take the two outer views at starts 32, 64 and 80 on each file. Score 80 sites per window selected by the top 15% of reference power on the inner 23 × 23 grid. No Waterloo labels enter fitting. Use median Twente steering and optionally map each Gaussian through the inverse Waterloo phase matrix times the Twente matrix, assuming no phase wrapping. Keep the Twente width multiplier. Lag uses demeaned principal phases. The provided vector maps are estimates from the same RF at window onset. They test consistency on a different device without providing independent optical truth.

[Per-window metrics and calibration factors](results/generative/transfer_calibration.json). Public data preparation uses range reads and a sibling SB-ULM-tracking checkout. Reuse prepared caches when available.

```bash
export PYTHONPATH=../SB-ULM-tracking/src
mkdir -p cache
python -c 'from pathlib import Path; from ensemble64 import prepare; [prepare(Path("cache"), p, j) for j in (448,384,0,64,128,256) for p in (80,120,160)]'
for k in Acq0 Acq1; do python external_iq.py cache "$k"; python water_maps.py cache "$k"; done
python water_beams.py cache
python -m unittest test_cross_probe_optics
python cross_probe_optics.py cache
```

## Can optical calibration transfer to independent Twente files?

**On three 3.4 V recordings, conditioning simulated IQ on optical velocity reduces mean vector RMSE from 47.05 to 44.51 mm/s relative to a global calibration.** Direct supervision does better at 160 V and the uncertainty intervals remain too narrow in aggregate.

![Conditional covariance score, four-echo velocity error and coverage on independent Twente files](results/generative/conditional_iq.png)

| Training method | IQ energy ↓ | RMSE (mm/s) ↓ | NLL ↓ | 80% coverage |
|---|---:|---:|---:|---:|
| Uncalibrated simulator | 0.2593 | 49.88 | 5.701 | 46.1% |
| Global calibration | 0.2346 | 47.05 | 4.944 | 58.3% |
| Velocity-conditioned calibration | 0.2321 | 44.51 | 4.907 | 61.4% |
| Shuffled calibration velocities | 0.2371 | 48.67 | 5.061 | 56.8% |
| Direct measured IQ supervision | — | 48.72 | 7.822 | 50.7% |
| Steering alone | — | 47.86 | 4.964 | 70.2% |

**File split.** Fit only on 1,164 valid optical targets from Open-H-RF Twente vortexflow at 7.1 V transmit (frames 448–511). Evaluate separate 3.4 V files (frames 0–63). Pump settings 80, 120 and 160 V contribute 715, 275 and 325 valid targets respectively. The same setup and pump settings occur in training. Each site uses four echoes in a 3 × 3 patch. The optical reference averages valid displacements in the packet. Optical selection, spatial correlation and tracking error limit interpretation. These files have appeared in earlier benchmarks and are held out from this fit.

**Forward calibration.** Estimate a distribution of normalized 8 × 8 complex sample covariances from two views and four pulses. Optimize the energy score with two independent simulations per optical velocity. A small network maps velocity components and their magnitudes to five multipliers for sensitivity widths, clutter, noise and drift. The global control uses constant multipliers. Shuffling breaks the pairing only during calibration. This constrains a summary of IQ, leaving the full signal law underdetermined.

**Inversion.** Freeze calibration and resample training velocity and steering pairs for 8,192 simulated packets per seed. Fit a six-component velocity mixture using short-lag features and steering. Direct and steering-only controls resample the same number of measured training pairs. Test optics enter scoring and the forward diagnostic only. Average three training seeds and weight pumps equally. NLL is in nats per coordinate. Error bars show variation across seeds. The training-mean vector gives 48.01 mm/s. Conditional RMSE is 17.30, 31.26 and 84.95 mm/s across pumps. Steering alone reaches 30.09 at 120 V and direct supervision reaches 75.73 at 160 V. The prior and evaluation files differ from the unlabelled calibration benchmark below.

[Forward weights, loss curves and per-recording scores](results/generative/conditional_iq.json). Use the existing experimental dependencies and a sibling SB-ULM-tracking checkout. Skip cache preparation when the six files are present.

```bash
python -m unittest test_conditional_iq
mkdir -p cache
export PYTHONPATH=../SB-ULM-tracking/src
python -c 'from pathlib import Path; from ensemble64 import prepare; [prepare(Path("cache"), p, j) for j in (448,0) for p in (80,120,160)]'
python conditional_iq.py cache
```

## Does matching measured IQ statistics improve velocity inference?

**Calibration reduces held-out IQ discrepancy by 20.1% and improves the log score. Vector RMSE increases at every pump.** Zero velocity still yields lower error. The previous broad-randomization experiment below also has lower RMSE (77.72 mm/s).

![Held-out IQ discrepancies, vector errors versus zero velocity, and marginal coverage at each excluded pump](results/generative/calibrated_iq.png)

| Equal-weight pump mean | Matched control | Calibrated |
|---|---:|---:|
| IQ moment RMS difference ↓ | 0.1604 | 0.1282 |
| Vector RMSE (mm/s) ↓ | 81.71 | 84.38 |
| Negative log likelihood (nats/coordinate) ↓ | 9.641 | 8.564 |
| Nominal 80% marginal coverage | 64.0% | 66.5% |

**Calibration.** Use the Twente 7.1 V windows at indices 448–511. In each fold hold out one pump entirely. From the other two, average the means and standard deviations of 36 lag features and the fraction of dynamic power (74 statistics in all). The fit uses all 784 four-pulse site packets per training pump without optical screening. Differentiate the squared discrepancy through simulated IQ to estimate five multipliers for lateral and axial sensitivity widths, clutter amplitude, noise and tissue drift. Use a bounded log parameterization and 120 Adam steps. These fitted scales may absorb model error and are not physical measurements.

**Inversion.** Freeze the scales and retrain the six-component velocity posterior on 16,384 simulated packets per fold and seed. Both arms share the same velocity prior, nominal acquisition settings, angle distribution and simulation seeds. The control keeps all multipliers at one. Use the same three seeds and 1,164 valid optical targets as below, only scoring the pump omitted during calibration. Report pump means, with error bars across seeds. The three recordings share the same setup and the optical targets are correlated. This tests pump transfer within one instrument.

[Calibration curves, scale factors and per-seed scores](results/generative/calibrated_iq.json). Prepare the same three Twente caches as below.

```bash
python -m unittest test_calibrated_iq test_iq_sbi
python calibrated_iq.py cache
```

## Can a differentiable IQ simulator teach four-pulse inversion?

**Randomizing the instrument improves transfer, but zero velocity wins at all three Twente pump settings.** We trained only on simulated data. The six-component Gaussian mixture predicts the local velocity vector from raw and mean-subtracted complex correlations at lags 1–3 and the steering matrix. Its mean gives the point estimate.

![Simulation and Twente vector errors against the zero control and marginal coverage on Twente](results/generative/iq_sbi.png)

| Vector RMSE (mm/s) ↓ | Fixed training | Randomized training | Zero velocity |
|---|---:|---:|---:|
| Matched simulator | 78.73 | 83.20 | 107.30 |
| Mixed instruments | 96.58 | 82.86 | 106.46 |
| Shifted instruments | 107.99 | 96.29 | 107.52 |
| Twente 80 V | 59.27 | 57.47 | 44.86 |
| Twente 120 V | 53.38 | 50.17 | 45.35 |
| Twente 160 V | 132.78 | 125.51 | 124.29 |
| Twente mean over pumps | 81.81 | 77.72 | 71.50 |

**Forward model.** Advect 12 complex scatterers per patch site in a local affine velocity field. Evaluate a Gaussian sensitivity envelope, coherent phases for two views, drifting tissue and receiver noise at four pulses across nine sites. Automatic gradients in velocity and its spatial Jacobian pass finite differences. Randomize frequency (2.5–4.5 MHz), sound speed (1450–1600 m/s), pulse spacing (2.5–5 ms), steering (7–14 degrees), sensitivity widths, clutter, drift and noise. The prior spans ±165 and ±85 mm/s laterally and axially. This is a local IQ approximation with independent scatterer clouds at each site.

**Evaluation.** Fit by negative log likelihood on 16,384 simulations per seed and condition. Use 3,072 test packets per synthetic setting. Bars show means and standard deviations over three training seeds. On Open-H-RF Twente vortexflow (7.1 V transmit, indices 448–511), use 16 disjoint packets and 49 sites per pump. Mean valid optical displacements give 669, 381 and 114 local targets. These correlated observations have uneven optical support. Averaging pumps equally, negative log likelihood falls from 9.835 to 7.108 nats per coordinate and nominal 80% marginal coverage rises from 55.8% to 69.2%. The simulation gap still prevents reliable experimental inversion.

[Per-seed results](results/generative/iq_sbi.json). Reuse the Twente cache or prepare it with the existing experimental dependencies and the sibling SB-ULM-tracking checkout.

```bash
python -m unittest test_iq_sbi
mkdir -p cache
export PYTHONPATH=../SB-ULM-tracking/src
python -c 'from pathlib import Path; from ensemble64 import prepare; [prepare(Path("cache"), p, 448) for p in (80,120,160)]'
python iq_sbi.py cache
```

## Can a continuous regime learned from four echoes transfer to carotid flow?

**The learned regime helps its own decoder, but a separately trained local control scores better on Twente.** On two Waterloo carotid recordings, a constant velocity learned on the opposite file beats the adapted predictions at high-power sites.

![Twente joint likelihood and coverage, then Waterloo vector error for phase mapping, adaptation and a constant control](results/generative/latent_regime.png)

| Twente model | Joint NLL ↓ | Path energy ↓ | RMSE at 128 ms ↓ | 80% path coverage |
|---|---:|---:|---:|---:|
| Local features and position | 4.480 | 29.40 | 45.10 | 54.0% |
| Learned global regime | 4.525 | 30.20 | 46.40 | 51.7% |
| Same model, regime clamped to zero | 4.637 | 32.00 | 46.42 | 57.6% |

**Distribution.** For each packet we pool complex lag correlations at lags 1–3 in a 3 × 3 patch in two views. A neural encoder maps spatial means and standard deviations to one continuous coordinate in (−1, 1). Together with local features and normalized grid position, it conditions the mean and diagonal plus rank-two scatter of an eight-dimensional Student law with six degrees of freedom. Fit by masked likelihood across the two velocity axes at 0, 16, 64 and 128 ms. Pump, optical quality and future IQ do not enter inference. Clamping tests the decoder's use of the coordinate. The local model is retrained from scratch without it.

**Twente.** Fit at 3.4 V using two pump settings and score at 7.1 V on the excluded one. Average the same 12 windows and 2,676 overlapping optical paths over three training seeds. Log scores are in nats per observed coordinate, errors and energy in mm/s. At the fastest excluded setting coverage falls to 25.4%. This latent variable cannot be interpreted as a calibrated flow meter.

**External check.** Refit on all training pumps. Freeze weights and input scaling. Take four observations starting at frames 32, 64 and 80 in each Waterloo-carotid file, using the two outer views and a 25 × 25 grid. Compare only the current velocity marginal to supplied vector estimates. The devices and sampling intervals differ. Direct transfer keeps velocity units. Phase transfer maps the two nominal unwrapped phase increments using scanner geometry and corresponding normalized grid positions. This approximation cannot resolve alias orders.

| High-power vector RMSE (mm/s) | Acq0 | Acq1 |
|---|---:|---:|
| Frozen direct | 436.23 | 350.94 |
| Frozen phase mapping | 385.10 | 298.47 |
| Phase mapping with opposite-file calibration | 189.01 | 53.32 |
| Opposite-file constant mean | 181.63 | 49.99 |

**Negative transfer.** The top 15% by map power per frame are used only for scoring. Frozen 80% ellipsoids cover zero high-power references. An exploratory correction adds mean residual and scatter learned on every site of the opposite acquisition. Coverage then reaches 100%, also attained by the constant control. On all sites the adjusted errors are 462.45 and 397.89 mm/s versus 459.51 and 396.84 for the constant. These maps are acoustic estimates. They do not validate absolute velocity or future paths on a second device.

[Code](latent_regime.py) · [Tests](test_latent_regime.py) · [Seeds, windows and acquisition scores](results/generative/latent_regime.json)

Reuse the Twente IQ and optical caches and both Waterloo beam and vector-map caches.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python latent_regime.py cache
python -m unittest test_latent_regime
```

## Do the four-echo forecasts cover whole velocity paths?

**A joint Student law improves the log score, but calibration still depends strongly on the excluded pump.** The previous Gaussian regime model retains the best path energy. We keep its conditional mean for every comparison.

![Joint scores and ellipsoid coverage on Twente by excluded pump](results/generative/joint_paths.png)

| Law | Joint NLL per observed component ↓ | Path energy (mm/s) ↓ | 80% ellipsoid coverage |
|---|---:|---:|---:|
| Regime Gaussian | 4.839 | 24.99 | 62.8% |
| Student, diagonal scatter | 4.784 | 29.28 | 89.0% |
| Student, full scatter | 4.373 | 28.14 | 83.3% |
| Student, full scatter with radial calibration | 4.533 | 35.47 | 87.5% |

**Generation.** One acoustic packet gives a mean and component scales for two velocity components at 0, 16, 64 and 128 ms at each site. A single 8-dimensional draw uses correlated Gaussian innovations and one shared inverse chi-square scale (six degrees of freedom). This links axes and times. The diagonal control retains the common tail scale. Spatial dependence between sites is outside this test.

**Calibration.** In each outer fold, remove one pump from every fitting stage. Transfer the regime model in both directions between the two remaining pumps at 3.4 V. Use complete standardized optical residuals from the first three target windows to fit the scatter with 5% shrinkage toward identity. Use the other two target windows to rescale its 80th percentile squared Mahalanobis radius. Each direction has equal mass. The two directions reuse each other's training windows, so this is empirical calibration without a finite-sample coverage guarantee. The final regime means and scales use both training pumps.

**Validation.** Evaluate the excluded pump at 7.1 V. Average over 12 windows with 2,676 overlapping site paths observed at two or more horizons. Integrate missing coordinates out of the density. Check each observed subvector against the appropriate chi-square or scaled F quantile. The energy comparison uses 128 Monte Carlo pairs and recomputes the Gaussian baseline with a common draw layout. The optical observations include measurement error. This is a within-device comparison.

| Excluded pump | Gaussian 80% | Full Student 80% | Recalibrated 80% | Complete paths |
|---|---:|---:|---:|---:|
| 80 V | 90.0% | 99.7% | 99.7% | 1,021 |
| 120 V | 67.4% | 98.2% | 100.0% | 235 |
| 160 V | 31.0% | 51.9% | 62.7% | 98 |

Of the 1,354 fully observed paths, the full Student ellipsoid covers 1,316, including 60 of 98 at 160 V. Uneven optical visibility makes a pooled rate particularly misleading. The radial correction at 120 V multiplies scatter by 3.74 and worsens path energy to 49.22 mm/s. We would retain the Gaussian mean and report uncertainty per pump.

[Code](joint_paths.py) · [Tests](test_joint_paths.py) · [Fold fits and scores](results/generative/joint_paths.json)

Reuse the Twente caches and archived blood and regime fits.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python joint_paths.py cache
python -m unittest test_joint_paths
```

## Can a mixture recognize an unfamiliar flow regime?

**At 128 ms on Twente, adding transfer-error components improves marginal negative log likelihood from 5.011 to 4.870 nats and coverage from 73.9% to 78.9%.** This comes with wider intervals and higher vector error. The acoustic novelty score struggles to distinguish the slowest excluded pump from represented settings.

![Acoustic flags on excluded and represented pumps, marginal coverage and negative log likelihood](results/generative/mixture_shift.png)

| Model at 128 ms | RMSE (mm/s) | NLL | Coverage of 80% intervals | Mean width (mm/s) |
|---|---:|---:|---:|---:|
| Direct mixture | 44.04 | 5.794 | 67.4% | 51.13 |
| Global rescaling | 44.04 | 5.119 | 90.5% | 181.56 |
| Shift-dependent rescaling | 44.04 | 6.964 | 72.6% | 71.66 |
| Previous regime model | 38.88 | 5.011 | 73.9% | 52.14 |
| Residual mixture | 42.06 | 4.870 | 78.9% | 77.94 |
| Gaussian with residual mixture moments | 42.06 | 5.071 | 81.2% | 91.13 |

**Novelty.** Average lag-one real, imaginary and magnitude features over two receive views and 49 sites in one four-echo packet. Divide the fifth-neighbour distance in standardized feature space by the training 95th percentile computed with the query interval excluded. Flag ratios above one. Withhold an entire pump from fitting at 3.4 V. Compare all 64 packets from that pump against 128 from the other pumps at the same 7.1 V test voltage, without requiring optical visibility. AUROC is 0.516, 0.678 and 0.785 for excluded 80, 120 and 160 V. Respective false alarm rates are 28%, 54% and 40%. The score detects acoustic changes imperfectly and cannot identify the cause of a shift.

**Direct mixture.** Fit a three-component joint Gaussian mixture to global and local acoustic features, position and two optical velocities for each horizon. Condition on the acoustic features and position. Global and Shift learn per-axis component widths by swapping the two training pumps for calibration. Shift also allows width to increase with log excess distance. The raw mixture has multiple resolved lateral peaks in only 0.26% of cases at 128 ms.

**Residual mixture.** Keep the previous regime forecast as the central component. In each direction of transfer between training pumps, learn the first two moments of standardized forecast errors. Use the resulting two Gaussian alternatives with equal shares of total mass clipped from 1−1/d to [0, 0.8] for novelty ratio d. This second design is exploratory and uses the same test protocol. We count gridded local density maxima above 10% of the highest peak. Multiple lateral peaks occur in 7.8% of forecasts at 128 ms, concentrated at 160 V. The moment-matched Gaussian controls for mean and variance.

**Limits.** Use the same 12 test windows and 2,397 valid optical targets at 128 ms. Average scores over windows and marginal calibration over axes. At 160 V coverage rises from 57.9% to 67.0%. At 120 V vector RMSE rises from 29.95 to 40.97 mm/s. At the current packet the residual mixture improves NLL from 5.940 to 5.127 but increases RMSE from 38.67 to 41.62 mm/s. The reported mixtures describe per-horizon velocity marginals. They do not establish joint path calibration or device transfer.

[Code](mixture_shift.py) · [Tests](test_mixture_shift.py) · [Novelty scores, calibration and per-window diagnostics](results/generative/mixture_shift.json)

Reuse the optical and IQ caches, blood dynamics and regime fits below.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python mixture_shift.py cache
python -m unittest test_mixture_shift
```

## Does the initial flow regime help forecast velocity?

**On Twente, conditioning the transition law on four-echo decorrelation lowers the joint path energy score from 25.89 to 24.96 mm/s relative to constant velocity.** Most of the gain survives when coefficients are held fixed over the forecast. At the fastest excluded setting, uncertainty remains underestimated.

![Lateral drift at three decorrelation levels and changes in velocity error and energy score relative to static prediction](results/generative/regime_dynamics.png)

| Excluded pump protocol | RMSE at 64 ms | RMSE at 128 ms | NLL at 128 ms | Path energy |
|---|---:|---:|---:|---:|
| Static | 39.41 | 39.87 | 5.971 | 25.89 |
| Learned, previous stationary prior | 40.31 | 41.48 | 5.850 | 26.32 |
| Clock, horizon only | 40.28 | 41.62 | 6.161 | 26.24 |
| Shuffle, permuted training regimes | 40.73 | 42.60 | 6.237 | 26.49 |
| Gate, regime only | 38.82 | 38.86 | 4.992 | 25.01 |
| Regime, regime and horizon | 38.76 | 38.88 | 5.011 | 24.96 |

**Transition law.** Use one minus mean lag-one coherence magnitude across 49 sites and two receive views as a continuous acoustic proxy for flow regime. Standardize on the training set and clip at two standard deviations. For each velocity axis, fit a Gaussian transition on site-centred, scaled optical velocities. Logistic persistence, additive drift and log innovation variance depend on the initial proxy, elapsed step and their interaction. Use penalized conditional likelihood on valid adjacent optical pairs from the first eight forecast origins per window. Propagate the full temporal covariance from the same four-echo posterior as the previous experiment. Only the initial acoustic packet enters each forecast.

**Validation.** Fit at 3.4 V and score at 7.1 V with one pump setting excluded across both stages. The 12 evaluation windows contain 2,397 valid targets at 128 ms and 2,676 overlapping paths for the energy score. Mean current RMSE is 38.67 mm/s for all six models. Lower scores are better. RMSE and energy are in mm/s, marginal NLL in nats per component. The first panel uses the all-pump training fit. The other panels subtract the static score in each excluded setting.

**Limits.** The joint score improves over Static at all three pump settings. At 128 ms the RMSE improvement comes from 80 V (28.29 to 23.94). The other settings worsen slightly (29.67 to 29.95 and 61.66 to 62.76). At 160 V the nominal 80% intervals cover only 58.3% and 57.5% of the two optical velocity components. The regime proxy also responds to changes in signal quality. There is no independent device validation here.

[Code](regime_dynamics.py) · [Tests](test_regime_dynamics.py) · [Fitted coefficients and window scores](results/generative/regime_dynamics.json)

Reuse the Twente IQ and optical caches and the archived initial distribution below.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python regime_dynamics.py cache
python -m unittest test_regime_dynamics
```

## Can four echoes predict how the velocity evolves?

**Learning temporal persistence improves the marginal density score at 128 ms on excluded pump settings. Holding the current estimate fixed gives lower velocity error and a better joint path score.** The distinction matters when forecasting a velocity trajectory from one packet.

![Fitted correlations and excluded-pump velocity and density scores on Twente](results/generative/blood_dynamics.png)

| Pump excluded | RMSE at 16 ms | RMSE at 64 ms | RMSE at 128 ms | NLL at 128 ms | Joint energy score |
|---|---:|---:|---:|---:|---:|
| Independent | 47.93 | 48.39 | 49.06 | 6.073 | 31.73 |
| Static | 38.59 | 39.41 | 39.87 | 5.971 | 25.89 |
| Shuffled | 38.79 | 39.59 | 40.04 | 5.954 | 25.93 |
| Learned | 38.82 | 40.31 | 41.48 | 5.850 | 26.32 |

**Generator.** One packet contains four echoes at 4 ms spacing over 49 sites. For each velocity axis, model a site mean, a random offset shared across 16 packets, a stationary Gaussian AR(1) component and independent optical residuals. Estimate the covariance by masked likelihood on optical displacements. Calibrate the correlation with the four-echo IQ regression using out-of-fold predictions. Condition the Gaussian path on that single acoustic summary. Draw latent trajectories jointly over time, independently across axes and sites given the summary. This models optically tracked flow in the Twente phantom. It does not synthesize raw blood IQ.

**Persistence.** With all three training pumps, the AR coefficients per 16 ms are 0.950 and 0.836 for x and z. Permuting packet order during fitting reduces both to the lower bound 0.001 while preserving a random offset. The fitted white residual also reaches its variance floor on ordered data. Optical error and fast fluctuations are difficult to separate. Controls replace the correlation by independence, perfect persistence or the shuffled fit while holding the current posterior fixed.

**Transfer.** Fit on five 64-echo intervals per training pump at 3.4 V. Evaluate four disjoint intervals per pump at 7.1 V with the entire target pump setting held out. The model uses no future echoes, optical inputs or pump labels at inference. Score valid optical targets only. There are 4,789, 4,497, 3,612 and 2,397 site-packets at 0, 16, 64 and 128 ms. Current RMSE is 38.67 mm/s. At 128 ms the learned 80% intervals cover 74.9% and 74.0% of x and z targets.

**Scoring.** Lower is better for vector RMSE in mm/s, marginal Gaussian negative log likelihood in nats per component and the energy score in mm/s. Use 128 paired draws of noisy paths per forecast, with Euclidean distance scaled by the square root of the number of observed times. Include 2,676 overlapping paths with at least two valid times among the four horizons. Average scores equally over windows. When all pump settings are represented during training, learned and static RMSE at 128 ms are 36.27 and 36.45 mm/s and joint scores are 22.82 and 22.87. These small differences do not establish an advantage across devices.

[Code](blood_dynamics.py) · [Tests](test_blood_dynamics.py) · [Fitted dynamics, example draws and per-window scores](results/generative/blood_dynamics.json)

Reuse the IQ and optical caches from the 64-echo teacher experiment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python blood_dynamics.py cache
python -m unittest test_blood_dynamics
```

## How much information do four echoes retain?

**Longer context helps when velocity persists in a controlled model. On Twente, extending the window from four to 64 echoes changes vector error by only 0.26 mm/s on excluded pump settings and worsens the density score.** These are two different measurements of predictability.

![Simulated state information and held-out Twente errors and scores across five echo counts](results/generative/echo_information.png)

**Model experiment.** Draw a uniform radial state among 32 bins within one Doppler period. Each packet starts with an independent circular Gaussian IQ sample of unit variance. Three subsequent samples follow a complex AR(1) process with phase increment set by the state and innovation variance 1−ρ². The next packet keeps its state with probability r, otherwise redrawing uniformly. Compute each packet's exact posterior by forward and backward messages. Estimate mutual information as five bits minus mean posterior entropy over 4,096 sequences. Monte Carlo standard errors are below 0.007 bit.

| Median training coherence | Four echoes, r = 0.8 | 64 echoes, r = 0.8 | 64 echoes, constant velocity |
|---|---:|---:|---:|
| 80 V, 0.927 | 2.80 | 4.05 | 4.91 |
| 120 V, 0.616 | 1.20 | 2.23 | 3.52 |
| 160 V, 0.318 | 0.39 | 1.00 | 2.26 |

When every packet redraws its state, extra packets add zero information. For 4 ms spacing, 3.378 MHz, 1509.6 m/s and ±10° receive sectors, a 56.28 mm/s radial shift repeats the modeled phase. An unknown integer alias order independent of the wrapped state remains unresolved for any window length here. Only the coherence scale and geometry come from Twente. This model assumes one effective look, known coherence and no additional tissue component. The persistence probability is a scenario choice.

**Optical validation.** Keep the same 4,789 valid site-packets, model dimension, lag set and five training folds for the voltage-transfer experiments. Include the target four-pulse packet at every width. Pool correlations over its enclosing disjoint window, using raw lags 1–3 and demeaned lags 1–2. Select mean and contrast penalties on training windows only. Longer windows can use future data. The feature set differs from the previous 64-echo teacher so that even four pulses support every lag.

| Test protocol | Vector RMSE 4 → 64 | Centred RMSE 4 → 64 | Log score change, bits/component |
|---|---:|---:|---:|
| Pump represented, 3.4 → 7.1 V | 36.60 → 36.12 | 30.43 → 30.06 | +0.021 |
| Pump excluded, 3.4 → 7.1 V | 36.78 → 36.52 | 30.22 → 30.33 | −0.289 |
| Within 7.1 V, leave one window out | 37.35 → 40.47 | 29.32 → 30.87 | −0.084 |

RMSE is in mm/s. Average each window and pump equally. The within-recording control trains on three other intervals across pumps. It shares recordings and has fewer training windows. Excluded 160 V accounts for most of the density loss. Cross-validated Gaussian log score changes can be negative and are specific to this estimator. They cannot establish an experimental information ceiling. Optical registration and selection limitations still apply.

[Code](echo_information.py) · [Tests](test_echo_information.py) · [Posterior information, standard errors and window scores](results/generative/echo_information.json)

Reuse the IQ and optical caches from the 64-echo teacher experiment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python echo_information.py cache
python -m unittest test_echo_information
```

## Does a 64-echo teacher separate mean motion from local velocity?

**A longer window reduces vector RMSE from 37.45 to 36.46 mm/s on excluded pump settings. Distilling its predictions into a four-echo model raises the error to 39.44 mm/s.** The direct four-echo fit remains the stronger short-input velocity estimator here.

![Mean and local velocity errors and negative log likelihood across excluded pump settings](results/generative/ensemble64.png)

| Excluded pump | Vector RMSE | Packet mean RMSE | Local RMSE | NLL |
|---|---:|---:|---:|---:|
| Position | 47.42 | 34.88 | 30.69 | **6.12** |
| Four echoes | 37.45 | 20.11 | 30.54 | 6.56 |
| 64 for the mean only | 37.56 | 20.62 | 30.54 | 6.51 |
| Full 64 | **36.46** | **19.71** | **29.86** | 6.45 |
| Shifted packet | 36.65 | 19.73 | 30.05 | 6.52 |
| Distilled four | 39.44 | 23.11 | 30.96 | 6.50 |

**Data.** Use five 64-pulse intervals per pump at 3.4 V (0–319) and four at 7.1 V (starts 384, 448, 512 and 640). This extends both the training set and evaluation of the previous experiment. Optical screening retained 4,789 of 9,408 site-packets. The new interval 448–511 alone gives 37.40, 36.47 and 39.59 mm/s for direct, teacher and student. The six recordings are the same Twente files as before. Neighbouring patches overlap and optical registration is approximate.

**Separate fits.** Regress spatially centred optical velocities on position and IQ features, then estimate the packet offset after correcting for the fitted field on visible sites. Centre the predicted field over all 49 sites. Long-window correlations at lags 1, 2, 4, 8 and 16 use raw and temporally demeaned IQ. Hold out each training interval across pumps to select the two ridge penalties and estimate componentwise residual variances. Test predictions use no optical mask or pump label. Report RMSE in mm/s and Gaussian negative log likelihood in nats per observed component, averaging windows and pumps equally. Within each window, squared error decomposes into the squared mean error and centred error, weighted by valid site count.

**Distillation.** For every training interval, refit and tune the teacher on the remaining intervals. Fit the short student on valid sites with equal weights on optical and soft targets, keeping the direct model's penalties. Match the second moment of the mixture of optical point targets and teacher Gaussians around the student's held-out training predictions. The same pump is excluded at every stage of a transfer fold.

**Checks.** With all three settings represented, vector errors are 36.86, 35.51 and 37.94 mm/s. In the excluded comparison, shifting just the short packet by eight positions inside each 64-pulse window changes local error by only 0.20 mm/s. The long context survives the shift. Nominal 80% teacher intervals cover 73% and 71% by axis. At excluded 160 V the teacher NLL is 10.64. There is limited evidence for packet-specific dynamics or reliable uncertainty transfer.

[Code](ensemble64.py) · [Tests](test_ensemble64.py) · [Window scores, variances and penalties](results/generative/ensemble64.json)

Prepare the previous distillation caches first. The command below reads the additional Twente windows with the sibling reader credited below.

```bash
PYTHONPATH=../SB-ULM-tracking/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ensemble64.py cache --prepare
python -m unittest test_ensemble64
```

## Can a 16-echo teacher improve a four-echo velocity distribution?

**Distillation reduces negative log likelihood on excluded pump settings from 10.36 to 6.21 nats per component. Vector error rises from 49.10 to 53.02 mm/s.** The new window covers pulses 640–703 at 7.1 V in the same three Twente recordings. Optical tracking retained 1,106 of 2,352 site-packets. Values average the three pump settings equally.

![Vector errors by pump setting with and without that setting in training, and after centring each packet](results/generative/distilled_iq.png)

| Model | Represented RMSE | Excluded RMSE | Excluded centred RMSE | Excluded NLL | Excluded 80% coverage by axis |
|---|---:|---:|---:|---:|---:|
| Position only | 48.51 | 62.04 | 33.28 | 7.12 | 45%, 69% |
| Direct, four echoes | **45.09** | **49.10** | **32.67** | 10.36 | 19%, 47% |
| Four to four | 45.17 | 49.70 | 33.12 | 8.98 | 27%, 55% |
| Sixteen to four | 45.47 | 53.02 | 34.79 | **6.21** | 45%, 79% |
| Teacher, sixteen echoes | 48.36 | 52.25 | 35.00 | 8.56 | 27%, 52% |

**Protocol.** Train on pulses 0–127 at 3.4 V. Each network predicts a diagonal Gaussian velocity from position and local, spatially smoothed and field-averaged two-sector IQ correlations. The teacher also sees the enclosing 16-echo window, which can include future echoes. Use three seeds and match the first two moments per component. Each training packet receives soft targets from teachers fitted exclusively on the opposite 64-pulse half. Exclude the test pump from both stages for the transfer comparison.

**Student.** Combine optical negative log likelihood on valid sites, including repeatability variance, with equally weighted forward KL from teacher to student on all sites. Only four consecutive echoes enter the student at inference. The tests perturb all other echoes and check every packet. The four-to-four control uses identical distillation with a short teacher.

**Checks.** Centring subtracts the mean error over valid sites in each packet. All RMSEs are in mm/s. Shifting the student's IQ inputs by eight packets gives 53.07 mm/s on excluded settings. On earlier windows starting at 384 and 512, the direct model also beats long distillation (38.46 versus 43.06 and 33.76 versus 37.90). The better density score coexists with undercoverage and weak evidence for time-resolved local velocity. The windows share recordings, optical registration is approximate and neighbouring patches overlap.

[Code](distilled_iq.py) · [Tests](test_distilled_iq.py) · [Per-window scores and optical counts](results/generative/distilled_iq.json)

Use the six Twente files and sibling HDF5 reader credited below. Prepare the preceding packet process caches first.

```bash
PYTHONPATH=../SB-ULM-tracking/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python distilled_iq.py cache --prepare
python -m unittest test_distilled_iq
```

## Does training on several packets improve a four-echo prediction?

**The fit detects temporal persistence, but the independent-packet IQ model predicts local velocity more accurately in both new windows.** We tested short pulses 384–447 and then 512–575 at 7.1 V on the three Twente pump settings. These are disjoint windows of the same recordings. Optical screening retained 1,382 and 1,137 of 2,352 site-packets respectively.

![Centred errors by pump voltage and nominal 80 percent coverage for the first new window](results/generative/packet_process.png)

| Centred RMSE (mm/s) | Known, 384 | Excluded, 384 | Known, 512 | Excluded, 512 |
|---|---:|---:|---:|---:|
| Uniform field | 29.48 | 29.48 | 34.36 | 34.36 |
| Spatial coordinates only | **24.87** | **25.94** | **28.50** | 30.58 |
| Independent IQ | 27.31 | 27.07 | 28.53 | **28.34** |
| Joint IQ | 29.29 | 28.12 | 34.12 | 32.88 |
| Shuffled training packets | 27.76 | 27.29 | 31.31 | 29.68 |

**Training.** Use 32 consecutive four-echo packets per 3.4 V recording (pulses 0–127). Group them in disjoint sets of four, with no blocks crossing recordings. Given IQ features, model each velocity component as a Gaussian field with a linear mean and separable residual covariance. Temporal correlations at packet lag d are φ to the power d. Spatial covariance mixes a 5 mm Gaussian kernel and an independent term. Project the optical repeatability variance and field covariance into within-packet contrasts. Integrate the Gaussian regression weights analytically and select the variance, spatial mix, φ and prior precision by training marginal likelihood. The IID control fixes φ at zero. Shuffling changes the order within each training recording.

**Inference.** The prediction function takes a single 49-site field computed from four echoes. It marginalizes the other packets and includes coefficient uncertainty. The sampler draws centred fields without camera inputs. Optical data define the scoring support, target and observation variance. The figure shows the first new window. Columns in the table average equally over pumps, either represented in training or omitted one at a time.

**Controls.** With all settings present, the joint model selects φ = 0.90 versus 0.50 after shuffling. Offsetting IQ by eight packets changes its first-window RMSE from 29.29 to 29.25. With excluded settings, nominal 80% intervals average 78.8% coverage but range from 38.1% to 99.9%. At excluded 160 V they cover 38.1% and 48.1% in the two windows. Independent IQ also has lower excluded-pump negative log likelihood in both windows (4.33 and 4.44 versus 4.44 and 4.66 nats per scalar contrast). The temporal fit can explain recurring variation without making it recoverable from a single packet. Registration and optical selection limitations below still apply.

[Code](packet_process.py) · [Tests](test_packet_process.py) · [Scores, fitted parameters and draw dispersion](results/generative/packet_process.json)

Use the six Twente files and sibling source credited below. Prepare the earlier flow residual caches first for pulses 0–63 and the previous 256–319 comparison.

```bash
PYTHONPATH=../SB-ULM-tracking/src OPENBLAS_NUM_THREADS=1 python packet_process.py cache --prepare
python -m unittest test_packet_process
```

## Can four echoes predict fluctuations around the packet mean?

**The small improvement at familiar pump settings depends on the time window. A uniform field remains more reliable when the target pump setting is excluded.** We reused the six registered Twente recordings credited below and added short pulses 256–319 at 7.1 V as a fresh window. These are repeated measurements on the same apparatus.

![Centred motion errors and uncertainty coverage across three pump settings](results/generative/flow_residual.png)

| Predictor | Represented pump | Excluded pump |
|---|---:|---:|
| Uniform field (Flat) | 27.95 | **27.95** |
| Coordinates and spatial basis (Space) | 27.66 | 33.27 |
| Add position × packet-average IQ (Context) | 27.75 | 31.50 |
| Add site and smoothed IQ (Local) | 27.26 | 31.22 |
| Weight Local by optical uncertainty | **27.18** | 30.79 |

Each entry is vector RMSE (mm/s) on centred fields, averaged equally over the three pump settings. We retained 687, 203 and 439 of 784 site-packets at 80, 120 and 160 V. Neighbouring templates overlap. At 160 V with training examples at that pump setting, Weighted beats Flat in 16/16 packets (32.30 versus 35.13 mm/s overall). At 80 V it wins in 2/16. On the earlier window (128–191), Weighted scores 28.61 versus 27.36 for Flat. Shifting the new IQ features by eight packets gives 27.34 versus 27.18, so temporal specificity remains weak.

**Contrast model.** Apply orthonormal Helmert contrasts to the valid sites in each packet. This removes any uniform velocity from the targets and design matrix. Train a ridge regression on pulses 0–63 at 3.4 V. Select the penalty and spatial Gaussian residual covariance by holding out training pump settings in turn. At inference, coordinates and four-echo IQ features produce a spatial field. The camera defines the comparison support and observation variance. No optical velocity enters the predicted mean.

**Optical uncertainty.** Within training packets pool deviations of up to three valid increments by mean correlation above or below 0.45. Estimated single-increment standard deviations are 2.25 and 3.36 mm/s with all settings represented. Add a 0.1-pixel floor in quadrature, divide variance by valid count, then project the full covariance into contrast space. Mean fitting uses a 5 mm/s working residual scale. The predictive model adds fitted spatial variation. Repeatability includes actual temporal motion and misses systematic registration errors.

Nominal 80% marginal coverage averages 94.2% with known settings and 83.8% with excluded settings, reaching just 65.4% at excluded 160 V. Adding optical variance at scoring reduces mean excluded-pump negative log likelihood from 4.966 to 4.837 nats per scalar contrast (mm/s), still above the uniform-field model's 4.823. This comparison holds the fitted mean and latent covariance fixed for the noise ablation.

[Code](flow_residual.py) · [Tests](test_flow_residual.py) · [Per-packet errors and controls](results/generative/flow_residual.json)

First prepare the registered flow caches below. With the same sibling source and HDF5 dependencies, run

```bash
PYTHONPATH=../SB-ULM-tracking/src OPENBLAS_NUM_THREADS=1 python flow_residual.py cache --prepare
python -m unittest test_flow_residual
```

## Can optical supervision recover the local velocity field?

**The neural mixture improves the mean vector error at familiar pump settings. Its advantage disappears when we remove each packet's mean velocity.** The experiment uses synchronized short-pulse RF and camera windows from all six [Twente recordings](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/twente-vortexflow) (Zorgdrager, Lajoinie, Versluis and the University of Twente Physics of Fluids Group, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The figure shows derived estimates.

![Optical registration, velocity errors by pump voltage and lateral interval coverage](results/generative/registered_flow.png)

**Registration.** We fixed the transform using the first eight frames at 80 V pump and 3.4 V transmit. In the reoriented camera image, the lines y = 75 − 0.021x and y = 405 + 0.002x map to acoustic depths 59.8 and 92.08 mm by column. The cylinder anchors column 114 to the RF surface echo at (−46.6, 74.6) mm plus 3 mm radially. Lateral scale is 30 mm per 338 pixels. This places the 49 sites about 29 mm left of the probe axis (green in A). This is an approximate landmark fit. The grey sites show the +29 mm control.

**Labels and model.** Four short pulses 4 ms apart give three optical increments. Average the valid 41-pixel template matches at each site (interior peak above 0.35). Beamform two receive sectors over a 3 × 3 grid per site. Use coordinates, local and packet-average IQ features at lags 1–3 and phase velocity. Three networks each fit three diagonal Gaussian components by maximum likelihood. An empirical alternative mixes the 64 nearest training labels with 15 mm/s kernel width. Neither uses camera images or pump voltage at inference.

**Transfer.** Train on short pulses 0–63 at 3.4 V. After inspecting pulses 0–63 at 7.1 V and adding the empirical control, score 128–191 in those same 7.1 V files. Separately omit the target pump setting from training. The table averages vector RMSE (mm/s) equally over pump settings. Centring subtracts the mean of each field on matching sites within a packet.

| Predictor | New transmit voltage | Centred | Also unseen pump | Centred |
|---|---:|---:|---:|---:|
| Lag phase | 87.73 | — | 87.73 | — |
| Position only | 39.92 | 29.43 | 57.93 | 34.28 |
| Neural mixture | 33.68 | 32.09 | 94.34 | 34.44 |
| Empirical mixture | 34.24 | 31.82 | 47.15 | 28.71 |
| Spatially uniform | — | 27.36 | — | 27.36 |

Shifting the neural RF inputs by +29 mm or eight packets raises the familiar-setting error to 41.54 or 37.28. A −2 mm shift gives 32.99, so precise alignment remains unresolved. At unseen 80 V, nominal 80% lateral intervals cover 0% (neural) and 31.4% (empirical). Solid and dotted lines in F distinguish represented and excluded pump settings. Only 713, 211 and 246 of 784 site-packets per setting pass optical screening. Overlapping templates and repeated measurements limit independence. These are selected optical comparisons from one apparatus. Local flow reconstruction and interval calibration remain open.

[Implementation](registered_flow.py) · [Tests](test_registered_flow.py) · [Early and late results](results/generative/registered_flow.json)

Use the sibling tracking source and HDF5 dependencies described below.

```bash
PYTHONPATH=../SB-ULM-tracking/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python registered_flow.py cache --prepare
python -m unittest test_registered_flow
```

## Do four echoes transfer from carotid scans to a vortex phantom?

**The frozen model predicts the fifth short pulse better than persistence in all 24 packets. Its lateral velocity has the wrong mean sign at two of three pump settings.** A lag-one estimate is closer to optical motion at all three settings.

![Lateral velocity, discrepancy from optical motion and fifth-echo forecasting](results/generative/twente.png)

| Pump voltage | Camera (m/s) | Lag (m/s) | Uniform prior (m/s) | Frozen prior (m/s) | Forecast error ratio |
|---|---:|---:|---:|---:|---:|
| 80 V | 0.024 | 0.009 | −0.137 | −0.059 | 0.603 |
| 120 V | 0.060 | 0.020 | −0.033 | 0.019 | 0.851 |
| 160 V | 0.076 | 0.037 | −0.325 | −0.231 | 0.789 |

**Frozen transfer.** Average the two saved single-angle Waterloo priors equally. Keep velocity grids, 3 × 3 sharing, noise, decorrelation and power ratios fixed. The new acquisition supplies the steering matrix and timing. Beamform analytic RF on the 192-element curved array at 25 radial depths (66–86 mm) and 25 angles (±0.075 rad) with two receive sectors (±10 degrees relative to the radial transmit). Track 0 alternates with unused chirps. Two 2 ms intervals give 4 ms between retained short pulses. Use frames 0–39 in eight disjoint groups of five per file. Only the first four enter inference. Compare the complex prediction to the fifth by the norm of the error divided by persistence error. Lag inverts two principal phases without unwrapping.

**Optical check.** Reorient the synchronized camera as in the contribution's mapping image. Use only its first four frames per packet. After background subtraction, match 49 templates of 41 × 41 pixels over ±20 pixels across each of three frame pairs, with subpixel peak interpolation. Discard boundary peaks and correlations at or below 0.35. The retained fractions are 88%, 24% and 32%. Approximate the scale by a 30 mm gap across 340 pixels. Each column reports the mean of eight regional medians in the central wake. Optical and acoustic windows are not pixel registered. Varying the threshold to 0.25 and 0.45 after the initial test retains positive optical means at all settings. The frozen model's mean absolute differences are 0.083, 0.057 and 0.308 m/s versus 0.015, 0.040 and 0.040 for Lag. These are regional discrepancies, not calibrated flow rates or pixel errors. The test probes transfer across probe, geometry and timing with one clip per setting. It does not isolate a device effect or verify blood separation.

**Data.** [Open-H-RF, Twente vortex flow](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/twente-vortexflow), Rienk Zorgdrager, Guillaume Lajoinie, Michel Versluis and the Physics of Fluids Group, University of Twente (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived beamforming, motion estimates and plots use the three 3.4 V transmit recordings. Raw data stay in the local range cache.

[Replay](twente.py) · [Checks](test_twente.py) · [Packet scores and frozen prior](results/generative/twente.json)

With the sibling tracking source and HDF5 dependencies described below, run

```bash
PYTHONPATH=../SB-ULM-tracking/src OPENBLAS_NUM_THREADS=1 python twente.py cache
python -m unittest test_twente
```

## Can a hierarchical model predict measured blood and tissue motion?

**On two Waterloo carotid recordings, four observations predict the next complex echo better than repeating the last sample.** Vector agreement with the supplied estimates depends on the acquisition. Sharing velocity across a patch helps more at high power than learning a prior from the other recording.

![Vector agreement at high power and over the full field, with next-echo prediction on two recordings](results/generative/hierarchical_iq.png)

| Model | High-power vector RMSE, Acq0 / Acq1 (m/s) | All sites (m/s) | Next echo error ratio |
|---|---:|---:|---:|
| Previous Patch | 0.148 / 0.110 | 0.539 / 0.432 | — |
| Tissue fixed at zero | 0.166 / 0.091 | 0.516 / 0.422 | 0.948 / 1.009 |
| Pixel alone | 0.246 / 0.173 | 0.567 / 0.466 | 0.837 / 0.715 |
| Share tissue only | 0.236 / 0.168 | 0.565 / 0.464 | 0.838 / 0.731 |
| Share both velocities | 0.166 / 0.088 | 0.516 / 0.425 | 0.839 / 0.734 |
| Share both + learned prior | 0.178 / 0.101 | 0.513 / 0.423 | 0.844 / 0.737 |
| Learned, four single-angle emissions | 0.218 / 0.142 | 0.515 / 0.424 | 0.818 / 0.725 |

**Acquisition count.** The last row uses only four repeats of the first transmit angle and two receive views. The repeats are interleaved with unused emissions. The other rows use four consecutive frames, two transmit angles per frame and two receive views per angle, hence eight physical firings. No fifth sample enters the inference. The velocity comparison uses 24 disjoint packets per recording and estimated maps at the first frame of each packet. The top 80 of 529 sites by reference power are selected for scoring only. The IQ forecast uses 23 packets per recording with an available next frame. We average per-packet ratios of error norm to persistence error norm over all interior sites.

**Model.** A 3×3 patch shares latent axial tissue motion and a blood velocity vector. Each site has its own blood-to-tissue power ratio. Given these variables, the four echoes per view are a sum of complex Gaussian autoregressive processes with phase slopes set by the steering matrix. We integrate unknown view power with an inverse-scale prior. The posterior enumerates seven tissue speeds, 91 blood vectors and four power ratios. The conditional blood sampler draws a latent state, an inverse-gamma scale and a complex Gaussian realization. The learned joint velocity prior uses 12 expectation-maximization updates on spaced pixels of the other recording with no map labels. Shared uses a uniform prior.

**Exploratory adjustment.** The initial ±24 mm/s tissue grid with 12 mm/s spacing collapsed onto zero motion. Its learned forecast ratios were 1.395 and 1.684. After inspecting both recordings we narrowed the grid to ±3 mm/s at 1 mm/s spacing and reduced assumed noise, tissue decorrelation and minimum blood power. The JSON retains that first run. Hyperparameter choices therefore need independent replication. The two recordings share hardware. The velocity maps are ultrasound estimates, and success at forecasting the mixture does not establish recovery of isolated blood.

[Model and sampler](hierarchical_iq.py) · [Likelihood and sampling checks](test_hierarchical_iq.py) · [All packets, priors and first run](results/generative/hierarchical_iq.json)

Use the Waterloo beam caches and sibling tracking repository described below. Run the controls first to generate the two intermediate files for the comparison.

```bash
export PYTHONPATH=../SB-ULM-tracking/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python hierarchical_iq.py cache --coarse
python hierarchical_iq.py cache --single
python hierarchical_iq.py cache
python -m unittest test_hierarchical_iq
```

## What does joint motion supervision add on four echoes?

**Training on advected scatterers greatly reduces the blood signal error near moving walls.** The extra gain from supervising motion is small. A faster wall still defeats both new networks.

![Blood reconstruction, velocity and coverage of the predicted marginal intervals](results/generative/joint_blood.png)

| Within 0.35 mm of wall | Previous Patch | Blood only | Joint | Joint tissue RMSE | IQ coverage |
|---|---:|---:|---:|---:|---:|
| Fixed | 0.224 | 0.403 | 0.418 | 2.4 mm/s | 90.1% |
| Moving at ±30 mm/s | 37.536 | 0.686 | 0.673 | 4.9 mm/s | 86.8% |
| Shifted test at ±45 mm/s | — | 1.305 | 1.234 | 8.6 mm/s | 83.8% |

The three model columns give complex blood NMSE. Predicting zero scores 1. Patch used injections into recorded backgrounds. Its training data and architecture both differ. Only Blood versus Joint isolates motion supervision.

**Generative model.** A 3×3 patch of four echoes defines a pooled lag phase and an IQ reference. The network predicts a four-component Gaussian mixture over the residual axial tissue velocity and eight real coordinates of the central blood signal. Each component has diagonal covariance plus one shared latent factor. The sampler draws a mixture index, a shared normal and coordinate noise. The control minimizes the exact marginal blood loss with the same network, initial weights and training batches. Neither model receives coordinates, vessel geometry or true motion as input.

**Test design.** Training uses 240 simulated packets (148,800 patches) with 2 and 4 mm diameters, parabolic and reversing flow and normal wall speeds of 0 or ±4–35 mm/s. We reuse the previous 96 test packets with independent scatterers. The extra 32 packets change diameter to 3 mm, wall speed to ±45 mm/s and the flow scale from 0.40 to 0.28 m/s together. Results average packet-level scores within each region. These are simulations with the same beamformer throughout.

**Trade-offs.** Near moving walls, Joint improves axial tissue RMSE over pooled lag (4.9 versus 7.0 mm/s). Its blood velocity RMSE is 58.2 mm/s versus 57.6 for Blood and 49.1 for conventional pooling. Mean negative log density on normalized blood coordinates is 4.92 versus 4.86 for Blood. The nominal 90% equal-tailed intervals cover 83.7% of tissue speeds near moving walls and only 63.9% in the interior. IQ coverage averages the eight scalar coordinates in the data-defined phase frame. It does not measure simultaneous coverage. The modest NMSE improvement does not extend to every endpoint.

[Density, sampling and experiment](joint_blood.py) · [Density and leakage checks](test_joint_blood.py) · [Packet scores and shifted test](results/generative/joint_blood.json)

The previous Patch and pooling scores are read from the committed advected benchmark. No raw download is required for this simulation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python joint_blood.py
python -m unittest test_joint_blood
```

## Can a plausible velocity hide poor blood separation?

**Yes. With moving walls, Patch reduces near-wall velocity error relative to Pixel, yet almost doubles the complex blood error.** Conventional pooling gives lower velocity error than either network for each of the eight seed averages in this setting.

![Flow profiles, regional velocity error and near-wall blood IQ error](results/generative/advected.png)

| Mean axial RMSE (mm/s) | Raw | Pixel | Patch | Pool | Patch with known wall phase | Blood only |
|---|---:|---:|---:|---:|---:|---:|
| Edge, fixed | 53.6 | 63.5 | 49.4 | 68.7 | 49.4 | 35.0 |
| Edge, moving | 54.5 | 68.9 | 54.9 | 49.1 | 50.0 | 35.5 |
| Interior, fixed | 123.8 | 73.3 | 48.5 | 41.0 | 48.5 | 59.0 |
| Interior, moving | 125.2 | 90.1 | 62.9 | 50.3 | 71.3 | 61.1 |

**Forward experiment.** Each packet uses the same scatterers across four plane waves at 4 kHz. A straight 2 or 4 mm vessel tilted 30° from lateral translates along its normal at 0 or ±30 mm/s. In the vessel frame the tangent speed is 0.4(1−u²) m/s at signed normalized radius u, multiplied by tanh(6u) for reversal. Both profiles match wall velocity at the boundary. Solid and dashed curves show fixed and +30 mm/s walls. We update particle positions before computing all transmit and receive delays, deposit amplitudes on 48 channel traces at 80 MHz, convolve with a complex 5 MHz pulse and apply delay-and-sum focusing. Tissue amplitudes scale by 12, rising to 32 in the first 0.12 mm of wall. Noise power is 0.001 times mean lumen blood power.

**Held-out physics.** The networks use the existing Resolve Stroke injection training only. We average regional scores equally over 96 simulated packets with eight paired seeds. All sites stay inside the lumen. The edge lies within 0.35 mm of the midpoint wall. Velocity truth comes from the midpoint field. Blood-only lag one is a reference estimator with speckle and spatial averaging error. Pool sums lag products across a mean-subtracted 3×3 patch.

**Separate endpoint.** We also compare complex output to the separately beamformed blood component. With fixed walls, edge NMSE is 0.224 for Patch and 0.363 for Pixel. With motion these rise to 37.54 and 18.90. A zero estimate scores 1. Removing the known axial wall phase before Patch and restoring it afterwards reduces 37.54 to 4.24. This diagnostic uses privileged information and leaves spatial motion uncompensated. The model uses 2D single scattering and rigid translation. It excludes deformation and out-of-plane motion.

[Simulation](advected.py) · [Advection and phase checks](test_advected.py) · [Regional results](results/generative/advected.json)

With the Resolve Stroke cache described below, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python advected.py cache
python -m unittest test_advected
```

## Can four echoes recover the velocity at the wall?

**The spatial network improves near-wall velocity over the pixel network in controlled injections.** The same ranking holds on a rotating disk, where conventional spatial pooling gives the lowest rim error. No independent flow meter or optical velocity field is available in these data.

![Regional velocity errors under controlled injections and on the rotating disk](results/generative/wall_velocity.png)

| Mean axial RMSE (m/s) | Raw | Pixel | Patch | Adaptive | Pooled lag | Clean |
|---|---:|---:|---:|---:|---:|---:|
| Parabolic, interior | 0.280 | 0.058 | 0.046 | 0.046 | **0.033** | 0.032 |
| Parabolic, edge | 0.172 | 0.122 | **0.097** | 0.102 | 0.147 | 0.038 |
| Reversal, interior | 0.155 | 0.196 | **0.146** | 0.146 | 0.173 | 0.075 |
| Reversal, edge | 0.157 | 0.141 | 0.124 | **0.123** | 0.191 | 0.056 |
| Disk, core | **0.070** | 0.150 | 0.089 | 0.111 | 0.106 | — |
| Disk, rim | 0.082 | 0.109 | 0.072 | 0.089 | **0.064** | — |

**Prescribed flow.** We freeze the predictors from the previous test. In each column of the Resolve Stroke mask the walls lie half a pixel beyond the segmented cells. For normalized depth r relative to the column midpoint and half-height, the imposed axial speed is 0.32(1−r²) m/s, multiplied by tanh(6r) for the reversal. A correlated complex field accumulates that phase at 4 kHz before a Gaussian spatial blur of 0.6 pixels. Clean applies lag one to this component alone. The target is the specified velocity before blurring. These are digital injections into measured backgrounds, with no simulation of scatterer advection. The JSON also includes an initial control using a single global width and fitted axis. The local profiles follow the changing mask width.

We use columns 53 onward with a complete patch, frames 80–127 in 12 disjoint packets, both tubes and −20 and −10 dB injected power. The edge has at least one of eight neighbors outside the lumen. There are 110 edge and 143 interior sites in the 4 mm tube, 92 and 14 in the 2 mm tube. Each reported value averages the 48 regional RMSEs equally. On the reversing interior the Patch velocity improves over Pixel but complex signal NMSE worsens from 0.454 to 0.531.

**Experimental cross-check.** We estimate rigid rotation using only PyMUST disk envelope frames 16–31, registering four pairs 12 frames apart by normalized correlation. The approximate center (column 47, row 41) and 10 mm radius come from image inspection. The estimate is 67.4 rad/s, with 64.7 and 66.9 rad/s on the two shorter subclips. We convert this to signed axial Doppler velocity and evaluate four nonoverlapping packets from frames 0–15. The core spans 0–8 mm and the rim 8–10 mm. This phase-free estimate uses separate frames of the same acquisition. Rigid motion does not reproduce blood and tissue motion at a vessel wall.

[Experiment](wall_velocity.py) · [Velocity and registration tests](test_wall_velocity.py) · [All regional scores](results/generative/wall_velocity.json)

Use the Resolve Stroke cache and PyMUST disk download below. Place disk.mat in the cache directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python wall_velocity.py cache
python -m unittest test_wall_velocity
```

## When should we trust the neighbors?

**On two Waterloo recordings, the fixed spatial network beats pooled lag in 45 of 48 four-echo packets at high-power sites.** A learned mixture helps at simulated flow boundaries but trails the fixed spatial model on these recordings.

![Matched central signals and frozen transfer over 96 frames of each Waterloo acquisition](results/generative/local_mix.png)

| Mean of packet vector RMSEs (m/s) | Pixel | Patch | Half | Adaptive | Pooled lag | Zero |
|---|---:|---:|---:|---:|---:|---:|
| Acq0, high power | 0.245 | **0.148** | 0.184 | 0.165 | 0.158 | 0.454 |
| Acq1, high power | 0.195 | **0.110** | 0.144 | 0.113 | 0.151 | 0.362 |
| Combined, high power | 0.220 | **0.129** | 0.164 | 0.139 | 0.155 | 0.408 |
| Combined, remaining sites | 0.595 | 0.524 | 0.535 | 0.529 | 0.561 | **0.516** |
| Combined, entire grid interior | 0.555 | **0.485** | 0.497 | 0.491 | 0.520 | 0.501 |

**Adaptive separation.** We freeze the two three-seed predictors below and learn a scalar weight between their complex means. A small network uses the central features and both temporal covariance matrices. Training alternates between shared and independent injected dynamics in Resolve Stroke backgrounds. The objective is squared IQ error normalized by central demeaned power. Half is a constant 50/50 mixture.

**Boundary test.** With the central signal fixed we conjugate the injected component in the right column, reversing Doppler phase there. This case is excluded from training. Over two tubes and four power levels the learned patch weight averages 0.778 for shared dynamics, 0.494 at this boundary and 0.229 for independent dynamics. The corresponding mean NMSEs are 0.217, 0.303 and 0.295, versus 0.216, 0.405 and 0.541 for Patch. Pixel alone gives 0.279 throughout. At the boundary the simple half mixture is close (0.305).

**Frozen transfer.** We use the first 96 frames of each recording in nonoverlapping packets, with estimated vector and power maps at the first frame of each. We select the top 80 of 529 sites by reference power for evaluation only. The previous four comparisons are included and reproduce the same Patch errors. The adaptive weight averages 0.936 on these high-power sites, yet the adaptive model wins against Patch in only seven packets. Low-power estimates deserve caution given the performance of zero. The 48 packets share two acquisitions and cannot be treated as independent scanner trials.

[Experiment](local_mix.py) · [Paired signal and invariance checks](test_local_mix.py) · [All packet scores](results/generative/local_mix.json)

After preparing the Resolve Stroke and Waterloo beam caches as below, run

```bash
export PYTHONPATH=../SB-ULM-tracking/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python local_mix.py cache
python -m unittest test_local_mix
```

## Can neighboring pixels help separate flow in four echoes?

**A spatial model trained on a phantom reduces mean vector RMSE from 0.199 to 0.124 m/s on high-power sites in two Waterloo recordings.** It also beats simple spatial pooling (0.151 m/s). The improvement depends on neighboring pixels sharing similar dynamics.

![Four-echo separation on controlled injections and vector transfer to Waterloo](results/generative/spatial_flow.png)

| Mean of four vector RMSEs (m/s) | Pixel | Patch | Shuffled | Pooled lag | 64 echoes | Zero |
|---|---:|---:|---:|---:|---:|---:|
| High power, 80 sites per frame | 0.199 | **0.124** | 0.237 | 0.151 | 0.045 | 0.424 |
| All 529 interior sites | 0.545 | **0.492** | 0.512 | 0.520 | 0.524 | 0.517 |

**Training.** We use 1,440 four-echo 3 × 3 patches from Resolve Stroke SN2652 (256 elements, 2.03125 MHz). Centers fall in either tube, columns below 43, starting frames 0, 16, 32 and 48. We inject complex autoregressive signals with independent innovations, shared phase increment within ±0.9π and lag coherence 0.82 to 0.97. Power ranges from −30 to 0 dB relative to each patch, with 20% unmodified examples in expectation. Two networks learn the central complex Gaussian mean correction to temporal demeaning and diagonal variance. Both see the normalized central trace and a 4 × 4 temporal covariance, computed from the center alone or all nine pixels. We match initialization and batches and average the predicted means over three seeds.

**Controlled tests.** Columns 53 onward at frames 80, 96, 112 and 128 give 1,012 and 424 packets per condition. With shared dynamics, the patch beats the pixel, mean subtraction and local rank-one SVD removal in all eight tube/power settings. At −10 dB, pixel to patch NMSE drops from 0.162 to 0.142 (4 mm) and 0.195 to 0.163 (2 mm). With identical central injections but independent dynamics in the surrounding pixels, patch errors rise to 0.475 and 0.460. The pixel wins all eight comparisons in this control.

**Unmodified phantom.** Ranking bolus (+18,000 frames) against baseline by estimated relative flow power gives pixel AUCs of 0.728 and 0.976, versus 0.857 and 0.996 with neighbors. Shuffling surroundings within each clip gives 0.885 and 0.997. Mixing both clips before shuffling gives 0.708 and 0.966. Clip context can explain this gain without local specificity.

**Frozen transfer.** On Waterloo-carotid Acq0 and Acq1 (L14-5, 128 elements, 5 MHz) we separate four views independently and invert their lag-one phases using the steering matrix. At frames 64 and 80 we compare with the supplied estimated vector fields. The top 15% by reference power are selected only for evaluation (called lumen in JSON, without anatomical segmentation). Pooled lag sums local lag products after demeaning. The 64-echo control uses frames 32–95. These overlapping data and estimated maps support a limited cross-probe comparison. They cannot establish accuracy against true flow or generalization to arbitrary scanners.

[Model](spatial_flow.py) · [Checks](test_spatial_flow.py) · [Per-recording results](results/generative/spatial_flow.json)

Use the Resolve Stroke cache and sibling SB-ULM-tracking source described below. The Waterloo scripts read public Open-H-RF ranges.

```bash
export PYTHONPATH=../SB-ULM-tracking/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python water_beams.py cache
for k in Acq0 Acq1
do
    python water_maps.py cache "$k"
done
python spatial_flow.py cache
python -m unittest test_spatial_flow
```

## Can training on known signals improve flow separation?

**The supervised model beats the previous joint model on all 16 injection tests.** Subtracting the four-echo mean still wins 10 of 16. On untouched Resolve Stroke recordings, relative temporal variance ranks bolus versus baseline better than the pooled separator in both tubes.

![Error on controlled injections and discrimination on unmodified phantom clips](results/generative/injected_flow.png)

| Tube | Added power | Previous model NMSE | Supervised NMSE | Mean removal NMSE | 90% interval coverage |
|---|---:|---:|---:|---:|---:|
| 4 mm | −30 dB | 0.961 | 0.593 | 0.387 | 94.1% |
| | −20 dB | 0.683 | 0.299 | 0.234 | 90.3% |
| | −10 dB | 0.442 | 0.297 | 0.291 | 85.5% |
| | 0 dB | 0.296 | 0.254 | 0.274 | 78.1% |
| 2 mm | −30 dB | 0.964 | 0.809 | 0.926 | 94.4% |
| | −20 dB | 0.676 | 0.375 | 0.345 | 91.2% |
| | −10 dB | 0.409 | 0.247 | 0.246 | 88.8% |
| | 0 dB | 0.350 | 0.284 | 0.303 | 76.6% |

**Supervision.** We sample 256 backgrounds per step from 1,504 baseline packets in columns 0–43 and frames 0–63. We add rotating complex autoregressive signals with coherence 0.82–0.97 and uniform frequency between ±0.9 Nyquist. Power relative to background is uniform in dB over [−30, 0] with 20% unmodified examples. After gain and common phase normalization, a two-layer MLP learns a four-component complex Gaussian mixture for the flow residual relative to demeaning. Training uses 1,400 likelihood updates. Each sampled background is the observed input minus the sampled flow.

**Assessment.** We hold out columns 52–95 and frames 80–143 for baseline, 18080–18143 for bolus. Each tube uses 1,060 or 436 packets per condition, respectively. All methods see the same added signal within each comparison. The table covers constant frequency. Eight further tests vary frequency linearly within a packet. Intervals use 128 draws for the real part of each complex sample. Coverage falls at high power. Separate random draws here can differ from the earlier benchmark below.

| Measured bolus vs. baseline AUC | Pooled | Trained on opposite tube | Relative variance |
|---|---:|---:|---:|
| 4 mm | 0.675 | 0.560 | 0.700 |
| 2 mm | 0.964 | 0.971 | 0.970 |

The detection score is estimated flow power divided by observed power. Transfer here concerns regions of one phantom acquisition. Clip labels do not establish true blood recovery. The additional phase loss compares lag-one phases to the next twelve demeaned echoes, an imperfect reference.

[Model](injected_flow.py) · [Conservation and equivariance](test_injected_flow.py) · [Detailed results](results/generative/injected_flow.json)

With the Resolve Stroke cache described below, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python injected_flow.py cache
python -m unittest test_injected_flow
```

## Can four echoes distinguish a moving component from background?

**The joint model separates baseline and bolus clips best in the 2 mm tube.** It struggles to extract the actual moving signal. Subtracting the four-echo mean gives lower error at all eight tested combinations of tube and injected power.

![Fraction of packets with flow probability above one half, errors for known added signals and posterior draws for one packet](results/generative/latent_flow.png)

| Resolve Stroke | Packets | P(flow) > 0.5 | Gain vs background | Gain vs fixed prior | Forecast error ratio |
|---|---:|---:|---:|---:|---:|
| 4 mm baseline | 1,060 | 0.66% | −0.003 | +0.003 | 1.100 |
| 4 mm bolus | 1,060 | 10.66% | +1.242 | +0.083 | 0.869 |
| 2 mm baseline | 436 | 0.46% | −0.003 | +0.001 | 1.027 |
| 2 mm bolus | 436 | 77.29% | +1.191 | −0.163 | 1.086 |

**Model.** Each 16-echo complex path is the sum of a background (tissue plus noise) and a rotating autoregressive component. A no-flow hypothesis competes with 238 combinations of variance share, phase and coherence. We estimate the background covariance from baseline packets. Fifty EM iterations learn the prior weights across four groups with equal group weights and 1% shrinkage to the fixed prior. The fixed prior splits mass equally between absence and all moving hypotheses combined. We integrate a common power scale with density proportional to its inverse. Conditional draws share a Gaussian correction so that the components sum to all four observed echoes. Panel C shows posterior means and central 90% intervals from 512 draws for the first 4 mm bolus test packet.

**Split.** In the [Resolve Stroke phantom](#does-staggered-timing-work-on-measured-signals), use columns 0–43 of each tube section and frames 0–63 and 16000–16063 for training (3,008 packets). Test columns 52–95 at frames 80–143 and 18080–18143. Four input echoes predict the twelve remaining echoes. Gains are conditional log density differences in nats per hidden complex echo. The error ratio compares the posterior mean with repeating the prefix mean. A value below one favors the model.

**Specificity.** Using the nonzero-component probability to rank bolus versus baseline gives AUC 0.742 and 0.977 in the 4 and 2 mm tubes. Relative temporal variance gives 0.700 and 0.970. Training only on the opposite tube gives 0.649 and 0.974. In the first transfer, every packet exceeds 0.5, including every baseline packet. Reversing the fitted phase weights costs 0.330 nats in the 4 mm bolus but improves the 2 mm score by 0.060. The clips have correlated sites and a common acquisition. Their labels indicate acquisition time, not independent blood truth.

**Separation check.** Add an off-grid rotating signal to each measured baseline packet at −30, −20, −10 or 0 dB relative to its mean power. At −10 dB, four-echo flow NMSE is 0.442 and 0.356 for the joint estimate versus 0.291 and 0.269 for mean subtraction. Forecasting gains do not establish component recovery.

[Model and conditional draws](latent_flow.py) · [Weights, controls and detailed results](results/generative/latent_flow.json)

With the Resolve Stroke range cache described below, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python latent_flow.py cache
```

## Does a continuous coupling weight transfer to another probe?

**A mixture learned from four echoes beats a constant mixture on both Waterloo recordings and both Resolve Stroke tubes.** In the 2 mm tube, always applying the coupled model scores slightly higher. A positive gain on the baseline clip cautions against interpreting the weight as a blood-flow probability.

![Four-echo mixture maps on the two Waterloo acquisitions and frozen transfer scores across four windows](results/generative/mixture_gate.png)

| Log gain per view spectrum (nats) | Always coupled | Constant mix | Shuffled weights | Learned mix | Sign flip |
|---|---:|---:|---:|---:|---:|
| Waterloo 0, frames 64–95 | −0.36943 | +0.01561 | +0.00439 | +0.03405 | −0.01918 |
| Waterloo 1, frames 64–95 | −0.47481 | +0.00752 | −0.00930 | +0.01949 | −0.00659 |
| Waterloo 0, frames 96–127 | −0.32298 | −0.00300 | −0.01241 | +0.00236 | −0.01289 |
| Waterloo 1, frames 96–127 | −0.54267 | +0.00732 | −0.00804 | +0.01686 | +0.01376 |
| Resolve Stroke, 4 mm | +0.23874 | +0.21610 | +0.25566 | +0.29784 | −0.22191 |
| Resolve Stroke, 2 mm | +3.04570 | +2.35702 | +2.94750 | +3.02141 | −0.66799 |
| Resolve Stroke, 6 mm offset | +0.08152 | +0.33995 | +0.29545 | +0.31706 | −0.14680 |
| Resolve Stroke, baseline | +0.26017 | +0.49311 | +0.47365 | +0.47043 | +0.44042 |

**Waterloo.** A logistic function of four observed echoes mixes the independent density with the directional density at fixed strength 0.5. We maximize the mixture log score on two cross-fitted early blocks, retaining the previous left/right split and 4/16/12 disjoint input, velocity proxy and spectrum samples. We refit both marginals on the joined training blocks. The spatial control permutes weights 128 times within each evaluation block. Maps show frames 96–99. On Acq0 the previous top-42 rule remains stronger in the late window (+0.00434). Flipping lateral sign still yields a gain on late Acq1.

**Probe transfer.** A separate scalar model learns from individual views pooled across both Waterloo L14-5 recordings (128 elements, 5 MHz). It uses dimensionless lag-one phase, relative variation and coherence. With all coefficients and scaling frozen, we evaluate full-aperture IQ from the Resolve Stroke SN2652 (256 elements, 2.03125 MHz). We use four 32-frame windows starting at 16000 and 800 sites per tube without a power threshold. Controls use 1,600 offset sites or the same tube locations starting at frame zero. The scalar sign control reverses phase. Each point in panel C is one window mean.

**Scope.** The scalar model scores −0.01935 and +0.07134 on late Waterloo views. Scores reflect different prediction tasks across probes. Neighboring sites, views and windows are correlated. The phantom test concerns spectral dependence on a phase proxy. It cannot verify lateral velocity transfer, true flow velocity or general device independence.

[Model](mixture_gate.py) · [Maps, weights and block results](results/generative/mixture_gate.json) · [Phantom attribution](#does-staggered-timing-work-on-measured-signals)

With both Waterloo beam caches below and the Resolve Stroke range cache, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python mixture_gate.py ../mouse-cache cache
```

## Can four echoes identify where directional coupling helps?

**Ranking sites by the predicted coupling strength makes the average log score gain positive in both Waterloo recordings.** The effect shrinks on a later 32-frame window. A simple relative variation ranking is competitive on Acq1.

![Log score gains at two times and overlap of the selected regions with a reference power map](results/generative/regional.png)

| Gain in nats per view spectrum over all 275 sites | Local 0 | Local 1 | Other 0 | Other 1 |
|---|---:|---:|---:|---:|
| Previous quartiles, frames 64–95 | −0.00788 | −0.01405 | −0.00964 | −0.01113 |
| Learned strength, 64–95 | +0.01074 | +0.00681 | +0.00510 | −0.00205 |
| Learned top 42 only, 64–95 | +0.01948 | +0.01216 | +0.00669 | +0.00842 |
| Learned top 42 only, 96–127 | +0.00434 | +0.00650 | +0.00154 | +0.00059 |
| Relative variation top 42, 96–127 | +0.00023 | +0.00661 | +0.00027 | +0.00079 |

**Training.** Fit the two marginal models on one early block and measure the directional log score gain on the other, then reverse roles. Each training site yields a quadratic gain curve in coupling strength. A regularized linear model fits these curves using only four echoes of power, relative temporal variation and complex lag coherence across four views. We clip strengths to [0, 1.5]. The selective rule uses the 42 highest predicted strengths and sets the rest to zero. The variation control changes the ranking only.

**Evaluation.** Local uses the target recording's earlier left side. Other uses the opposite recording. Each right-side packet contains four input echoes, 16 for a velocity proxy and 12 for spectra. The index-64 map enters only after scoring. Of its 42 highest-power sites, local ranking finds 32 and 38, versus 25 and 38 with relative variation. The number 42 comes from the earlier experiment. On frames 96–127, frozen local selection gains 0.0284 and 0.0425 within the chosen regions. Reversing the lateral sign gives −0.0647 and −0.0249. These are correlated windows in two recordings. They cannot establish cross-device performance or more accurate velocity estimates.

[Learning and evaluation](regional.py) · [Scores, coefficients and masks](results/generative/regional.json)

Prepare the earlier Waterloo beam and map caches below. From this repository, with the ULM package on the Python path, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python water_beams.py ../mouse-cache 96
python regional.py ../mouse-cache
```

## Does the direction of motion help predict the spectrum?

**Keeping the four steered views separate reveals a directional effect at high-power sites.** The effect survives a temporal split between the two prediction targets. Across the full grid, coupling slightly worsens the score in both recordings.

![Compounded and directional log score gains with shared or disjoint target echoes](results/generative/directional.png)

| Gain over zero coupling, nats per view spectrum ↑ | Acq0 | Acq1 |
|---|---:|---:|
| Same 28 target echoes, high power | +0.1782 | +0.1685 |
| Disjoint targets, high power | +0.0466 | +0.0902 |
| Disjoint, reversed lateral sign, high power | −0.0729 | −0.0061 |
| Disjoint, fit on the other acquisition, high power | +0.0396 | +0.0704 |
| Disjoint, all 275 sites, local fit | −0.0079 | −0.0141 |

**Model.** From four echoes, draw a Gaussian velocity and conditional Gaussian log power ratios per view. A cosine centered on the phase increment predicted by the transmit and receive geometry shifts each spectrum. We subtract its analytic expectation under the predicted velocity distribution. The velocity marginal stays fixed. We fit a nonnegative strength per training quartile of observed temporal variation. Scoring uses joint log density divided by four. For the earlier compounded neural mixture, averaging the projections loses lateral sign and gives gains of −0.042 and 0.000 nats per packet.

**Controls.** The local fit uses 550 earlier left-side packets per acquisition. On the later right-side sites, frames 64–67 supply inputs. The stricter test uses 68–83 for the high-pass velocity proxy and 84–95 for spectra. The 42 highest-power sites per file come from the supplied index-64 map only at evaluation. The subset is exploratory. Both targets come from the same recording, and the sites are spatially correlated. This tests dependence in two acquisitions. It establishes neither better velocity accuracy nor device independence.

[Compounded model](phase_coupling.py) · [Compounded results](results/generative/phase_coupling.json) · [Directional sampler](directional.py) · [Scores](results/generative/directional.json)

Use the Waterloo IQ, beam and map caches described below.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python phase_coupling.py ../mouse-cache
python directional.py ../mouse-cache
```

## Should velocity and spectral power share a latent variable?

**On both Waterloo carotid acquisitions, tying velocity and spectrum to a single mixture component hurts predictive log score.** A mixture with weaker dependence nearly matches the product of its marginals. The previous ridge estimator remains more accurate against the supplied velocity maps.

![Score relative to independent marginals, positive power CRPS and vector RMSE on two recordings](results/generative/joint_waterloo.png)

| Local fit, five seeds | Acq0 | Acq1 |
|---|---:|---:|
| Joint log score gain over product (nats per packet) ↑ | −0.367 | −0.929 |
| Gain after calibrating dependence ↑ | −0.002 | +0.003 |
| Positive power CRPS ↓ | 0.0576 | 0.0689 |
| Joint vector RMSE on 42 sites (m/s) ↓ | 0.142 | 0.075 |
| Transfer RMSE on 42 sites (m/s) ↓ | 0.161 | 0.101 |
| Earlier local ridge RMSE (m/s) ↓ | 0.132 | 0.068 |
| Joint vector RMSE on all 275 sites (m/s) ↓ | 0.507 | 0.453 |

**What is generated?** Four echoes from four steered views condition a neural mixture of four diagonal Gaussians. A shared component generates two velocity coordinates and 26 orthogonal log ratios for the 27 non-DC powers. Training targets come from the following 28 echoes. We compute a high-pass least-squares velocity proxy from the four views and the spectrum from compounded IQ. The product control keeps exactly the same marginals and samples the two component indices independently. Its log score uses the same coordinates. For each seed, cross-validation exchanges the two earlier 32-frame blocks to choose a convex blend of joint and product densities. Average joint weights are 0.096 and 0.100. Crosses in A show the blended score gain.

**Evaluation.** We reuse the left/right and early/late split below. A local fit uses 550 earlier packets in the same recording. Transfer uses only those packets from the other file. Each test has 275 sites, four observed frames (64–67) and 28 withheld frames (68–95). Scores average five fits with 256 draws per packet for interval and CRPS estimates. Dots indicate initializations, not independent subjects. The architecture and inputs differ from the earlier spectrum-only model.

The supplied index-64 maps and power ranking only enter evaluation. The top 15% of reference power selects 42 sites per file. These maps share the underlying RF. On Acq1, axial 90% intervals cover only 61.9% of selected map values. The joint model targets a noisy proxy, and the two acquisitions do not establish cross-device generalization.

[Joint sampler and scoring](joint_waterloo.py) · [Per-seed results](results/generative/joint_waterloo.json)

After preparing the Waterloo IQ, steered beams and reference caches below, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python joint_waterloo.py ../mouse-cache
```

## Can earlier IQ calibrate a four-echo forecast?

**On two Waterloo recordings, adapting from earlier IQ reduced spectral CRPS from 0.1574 to 0.1098.** The same procedure undercovered mouse 19. A separate vector experiment evaluates agreement with the Waterloo processing pipeline.

![Spectral forecasts on unseen positions and vector comparisons on Waterloo carotid data](results/generative/online.png)

**Self-supervised split.** The same adapter sees no scanner identifier, metadata or velocity map. It learns location and spread from 550 packets on the leftmost 11 grid columns in frames 0–63. The test uses 275 packets on the rightmost 11 columns starting at frame 64, leaving three columns unused. Four observations predict the positive-frequency fraction of the next 28 echoes. The support and test sets differ in time and space within a recording. Beamforming still uses acquisition geometry. Earlier complete packets are required.

| Spectral forecast | Frozen CRPS ↓ | Previous Half ↓ | Local ↓ | Local coverage at 90% |
|---|---:|---:|---:|---:|
| ULMShare 17–19 | 0.1263 | 0.1068 | 0.1096 | 84.4% |
| Waterloo Acq0–1 | 0.1574 | 0.1169 | 0.1098 | 91.7% |

The average absolute coverage gap over 50%, 80% and 90% falls from 13.23 to 3.94 percentage points at Waterloo. On mouse 19, local coverage at 90% is only 70.8%. We average three seeds per file. These few correlated recordings cannot establish device independence.

**Vector check.** Two transmit angles and two receive views yield four phase lags. Short uses mean subtraction over frames 64–67 and least squares. Local fits a separate ridge regression of short lag features to 64-frame high-pass estimates on the earlier left-hand support. Mean predicts a constant support velocity. Long uses frames 32–95. No supplied map enters a fit. The vector regression is independent of the generative spectrum model.

| Vector RMSE (m/s) ↓ | Zero | Mean | Short | Local | Long |
|---|---:|---:|---:|---:|---:|
| Acq0 | 0.460 | 0.227 | 0.385 | 0.132 | 0.035 |
| Acq1 | 0.366 | 0.144 | 0.279 | 0.068 | 0.039 |

We interpolate the two stored velocity components at index 64 on the physical test grid. The highest 15% of reference power selects 42 sites per file for scoring only. The lateral component dominates. At indices 32 and 80 the ordering is unchanged. The maps are overlapping multi-angle estimates derived from the same RF. Agreement with them cannot establish absolute velocity accuracy, timing alignment or generalization to new subjects.

[Forecast metrics](results/generative/online.json) · [Vector components and timing controls](results/generative/vectors.json) · [Waterloo carotid, Hsu and LITMUS, CC BY 4.0](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/waterloo-carotid)

Prepare the same caches as in the external experiment below. Additional range reads obtain reference maps. Keep raw and beamformed data local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python online_spectrum.py ../packet-cache ../mouse-cache
export PYTHONPATH=../SB-ULM-tracking/src
python water_beams.py ../mouse-cache
for k in Acq0 Acq1
do
    python water_maps.py ../mouse-cache "$k"
done
python water_vectors.py ../mouse-cache
```

## Does calibration transfer to another scanner?

**A calibration penalty helps on three new mice on average but loses coverage on two human carotid recordings.** The earlier half-spread rule has the lowest mean CRPS in both groups. This external check changes anatomy, contrast, probe, acquisition and reconstruction together, so it cannot isolate a scanner effect.

![Four-echo predictions on three ULMShare mice and two Waterloo carotid recordings](results/generative/external.png)

| Test group | Rule | CRPS ↓ | Mean coverage error ↓ | Coverage at 90% |
|---|---|---:|---:|---:|
| ULMShare 17–19 | Frozen | 0.1166 | 6.55 pp | 93.8% |
| | Half | 0.1007 | 6.94 pp | 93.8% |
| | Joint | 0.1008 | 4.21 pp | 86.3% |
| Waterloo 0–1 | Frozen | 0.1499 | 7.72 pp | 86.6% |
| | Half | 0.1172 | 5.03 pp | 88.0% |
| | Joint | 0.1203 | 13.32 pp | 76.5% |

The flow sees Resolve Stroke tubes and mouse 10. On mice 11–13 we learn a shift and log spread change from four IQ echoes. Joint adds half the mean squared within-recording soft coverage error at 50%, 80% and 90% to the CRPS objective, using sigmoid boundaries of width 0.012 in probability units. Half uses the earlier CRPS fit and halves its log spread change. No target tails enter training or prediction. Echoes 5–32 define the non-DC spectrum for evaluation. Positive-frequency mass includes tissue. This is a spectral forecast without a blood velocity reference.

We average scores over three seeds and then recordings. Coverage error averages absolute deviations at the three levels within each seed and file. Joint coverage at 90% falls to 79.6% on mouse 19 and 70.9% on Waterloo Acq1. Each file contributes 1,875 correlated packets on a fixed grid. Two files need not represent two subjects.

**Data and processing.** Open-H-RF [ULMShare](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) (Rauby et al., Verasonics Vantage 256) and [Waterloo carotid](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/waterloo-carotid) ([Hsu 2025](https://hdl.handle.net/10012/21738), LITMUS, US4R family, L14-5) are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We beamform 96 frames from each file. Waterloo uses analytic RF, delay and sum over both transmit angles, a 25 × 25 grid at 6–26 mm depth and no future-based mask. Mouse data use the same replay as below. Only derived scores and figures are included.

[Reader](external_iq.py) · [Joint objective](external_calibration.py) · [All files and seeds](results/generative/external.json)

Use the sibling ULM repository and previous training caches for mice 10–13 and the phantom.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for k in 17 18 19 Acq0 Acq1
do
    PYTHONPATH=../SB-ULM-tracking/src python external_iq.py ../mouse-cache "$k"
done
python external_calibration.py ../packet-cache ../mouse-cache
```

## Can four echoes adapt a predictive distribution to a new recording?

**A learned adjustment improved the positive-frequency power forecast on all eight test recordings.** Applying half the predicted change in log spread reduced mean CRPS by 14.4% on the original six recordings and 15.1% on two additional recordings. Calibration at individual coverage levels remains variable.

![CRPS, 90% coverage and interval score by mouse and acquisition](results/generative/spread_control.png)

| Six recordings, mice 14–16 | CRPS ↓ | Energy ↓ | 90% coverage | 90% interval score ↓ |
|---|---:|---:|---:|---:|
| Frozen flow | 0.1272 | 0.3355 | 91.6% | 0.841 |
| Shift only | 0.1106 | 0.3266 | 95.6% | 0.798 |
| Half log spread change | 0.1088 | 0.3261 | 91.3% | 0.784 |
| Full adjustment | 0.1098 | 0.3262 | 84.5% | 0.840 |

**Training.** The frozen normalizing flow sees four IQ samples and generates 96 spectra for echoes 5–32. On recordings from mice 11–13, we train a linear adjustment of logit location and log spread from normalized complex lag correlations and coherent power. We minimize the continuous ranked probability score (CRPS) of the positive-frequency fraction. Each draw keeps relative power within the two frequency bands. The energy score evaluates the whole spectrum. All target-side inputs come from the four observed echoes. The spatial variant also sees simultaneous prefixes in a 5 × 5 neighborhood. It gave CRPS 0.1104 and coverage 83.2%.

**Spread control.** After seeing undercoverage with the full fit, we tried retaining its shift while scaling the change in log spread by zero or one half. On two further ULMShare recordings (mouse 16, acquisitions 3 and 4, right of the dotted line), the half adjustment reduced CRPS from 0.1394 to 0.1184 and the interval score from 0.914 to 0.849. Mean coverage was 88.8%, with 94.5% and 83.1% on the individual recordings. Across the original six, mean absolute calibration error over the 50%, 80% and 90% levels increased from 6.71 to 8.39 percentage points. Better forecasts can still be miscalibrated.

Each recording contributes 1,875 correlated packets. We average three model initializations. The two later recordings come from a previously tested mouse. These tests address spectral power including tissue contributions and leave blood velocity unvalidated.

[Adapter and spatial control](results/generative/prefix_adapter.json) · [Spatial figure](results/generative/prefix_adapter.png) · [Per-recording scores](results/generative/spread_control.json)

Use the acquisition dependencies and caches in the next section, including the sibling ULM repository.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH=../SB-ULM-tracking/src python later_iq.py ../mouse-cache
python -m unittest test_prefix_adapter
python prefix_adapter.py ../packet-cache ../mouse-cache
python spread_control.py ../packet-cache ../mouse-cache
```

## Does calibration hold up on a second recording?

**Average coverage hid a failure on one animal.** For a nominal 90% interval, the frozen flow covered 90.5% on average across three second recordings but only 83.8% on mouse 15. Transferring a correction from mice 11 and 12 reduced coverage on that mouse to 74.7%. Using its own first recording brought coverage to 86.0%.

![Coverage for first and second recordings and interval score on repeat acquisitions](results/generative/repeat.png)

| Second recording | Frozen | Pooled from 11–12 | Same mouse, first recording |
|---|---:|---:|---:|
| Mouse 14 | 94.6% | 90.1% | 88.8% |
| Mouse 15 | 83.8% | 74.7% | 86.0% |
| Mouse 16 | 93.0% | 87.1% | 86.9% |
| Mean absolute gap across 50%, 80%, 90% | 6.69 pp | 7.75 pp | 4.42 pp |
| Mean 90% interval score ↓ | 0.865 | 0.956 | 0.879 |

**Six additional recordings.** We keep the same three flow initializations, four-echo input and 96 spectral samples for echoes 5–32. Each ULMShare recording contributes the first 96 beamformed frames, or 1,875 packets on a fixed grid. Calibration targets the positive-frequency fraction of non-DC power. It includes tissue and does not validate blood velocity. Scores are averaged over seeds, with equal weight per mouse. Pixels are correlated.

**First recordings.** We reproduced the mouse 13 check and evaluated three additional mice separately. Using three coherence groups defined from four input echoes on mice 11 and 12 raised average coverage on mice 14–16 from 87.4% with one pooled scale to 88.9%. This left substantial undercoverage on mouse 15 (82.2%). [Group diagnostics](results/generative/coherence.png) · [Detailed scores](results/generative/coherence.json)

**Second recordings.** After observing the first results we compared the original pooled scale with a scale from the first 468 packets of the same animal's first recording. Neither approach uses observed tails from the second recording to adjust predictions. Same-animal calibration reduces the mean absolute coverage gap but slightly worsens the mean interval score relative to the frozen model. [Paired experiment](repeat_transfer.py) · [All scores](results/generative/repeat.json)

Use a sibling checkout of [SB-ULM-tracking](https://github.com/hacheleroy/SB-ULM-tracking/tree/4c82de9822d8b2d00411cfc344f6d6728dadf45b) with its acquisition dependencies. First prepare the mouse 10–13 and packet caches as described in the next section. The additional commands retrieve only the required ranges of the six ULMShare files from NVIDIA Open-H-RF.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH=../SB-ULM-tracking/src python -m sbulm.extra_iq ../mouse-cache
PYTHONPATH=../SB-ULM-tracking/src python repeat_iq.py ../mouse-cache
python -m unittest test_coherence_transfer test_repeat_transfer
python coherence_transfer.py ../packet-cache ../mouse-cache
python repeat_transfer.py ../packet-cache ../mouse-cache
```

## Can uncertainty transfer to another acquisition?

**On a separate ULMShare mouse, a correction learned on two other mice brought 90% coverage from 95.9% to 90.6%.** It reduced mean interval width from 0.680 to 0.605. The interval score rose slightly from 0.734 to 0.740 (lower is better). The gain concerns calibration of positive-frequency power, not blood velocity.

We freeze each of three normalizing flows trained on tube data and mouse 10. From four echoes each flow draws 96 spectra for echoes 5–32. We adjust the spread of the positive-frequency fraction about its median in logit space, preserving relative power within each band. The scale is the empirical 90th percentile of observed absolute errors divided by the corresponding side of the central 90% interval, using rank ceil(0.9(n+1)).

![Coverage, interval width and score across five evaluation regions](results/generative/transfer.png)

| Region | Calibration / test packets | Frozen | Other acquisitions pooled | Local |
|---|---:|---:|---:|---:|
| 4 mm tube | 620 / 1,652 | 84.0% | 84.8% | 88.3% |
| 2 mm tube | 216 / 576 | 81.8% | 82.6% | 95.2% |
| Disk | 413 / 1,102 | 77.3% | 77.7% | 92.0% |
| Mouse 11 | 468 / 1,248 | 95.2% | 97.8% | 90.1% |
| Mouse 12 | 468 / 1,248 | 94.3% | 97.2% | 89.6% |

Coverage is averaged over three initializations. Calibration uses the first quarter of locations in storage order, evaluation the final two thirds. Packets at each pixel stay together. The two tubes share a recording and are excluded together for transfer to either tube. Local calibration needs observed tails in the target acquisition. It improves the disk interval score (0.938 to 0.845) but widens the 2 mm tube interval from 0.498 to 0.762 and worsens its score (0.731 to 0.804).

**Additional acquisition.** After this comparison, we used only the 936 calibration packets from mice 11 and 12 to fit one scale per seed. On mouse 13 we scored all 1,875 packets from 625 locations over the first 96 beamformed frames without SVD. Coverage at 50%, 80% and 90% changed from 62.1%, 88.8%, 95.9% to 53.5%, 82.4%, 90.6%. The mean absolute coverage error fell from 8.94 to 2.23 percentage points. The spectral energy score stayed at 0.34137 to five decimals. One additional acquisition and correlated pixels cannot establish a general coverage guarantee.

[Five regions](results/generative/transfer.json) · [Held-out acquisition](results/generative/heldout13.json) · [Calibration code](transfer_calibration.py)

Use the dependencies below and a sibling checkout of [SB-ULM-tracking](https://github.com/hacheleroy/SB-ULM-tracking/tree/a510b6c585101d9aa7d51b167b3cd73f32ec8348) with its acquisition dependencies.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH=../SB-ULM-tracking/src python -m sbulm.gap_bridge ../mouse-cache
PYTHONPATH=../SB-ULM-tracking/src python -m sbulm.heldout_phase ../mouse-cache
python -m unittest test_transfer_calibration
python transfer_calibration.py ../packet-cache ../mouse-cache
python heldout_calibration.py ../packet-cache ../mouse-cache
```

## Does conditional flow matching improve calibration?

**Flow matching helped on the held-out rotating disk. The likelihood-trained normalizing flow had lower mean energy scores in the four other test regions.** Both underestimated uncertainty on the disk and tubes. Both gave overly broad 90% intervals on the mice in terms of empirical coverage.

![Energy, predictive coverage and interval score across five test regions](results/generative/matching.png)

| Region | Energy, NF | Energy, FM | Coverage, NF | Coverage, FM |
|---|---:|---:|---:|---:|
| 4 mm tube | 0.360 | 0.363 | 82.6% | 86.7% |
| 2 mm tube | 0.420 | 0.422 | 80.7% | 79.3% |
| Disk | 0.522 | 0.506 | 77.0% | 82.7% |
| Mouse 11 | 0.333 | 0.337 | 95.4% | 97.8% |
| Mouse 12 | 0.329 | 0.337 | 94.3% | 96.7% |

Lower energy scores indicate better forecasts of the full spectrum. Coverage concerns nominal 90% intervals for the fraction of non-DC power at strictly positive frequencies. On the disk, FM also lowered the interval score from 1.065 to 0.820 despite narrower intervals. The interval score penalizes both width and missed observations. Results are means over three seeds, with ranges in the figure. The seeds measure training variability on fixed acquisitions.

**Protocol.** Both models see four echoes and generate 96 spectra of the next 28 echoes using paired Gaussian noise. NF uses six affine coupling layers. FM learns a time-dependent velocity field on straight paths between noise and the observed log-ratios. We integrate it with 12 midpoint steps. Doubling the step count changed mean absolute bin power by less than 0.000034 on the first 128 packets per region for seed 771. The architectures differ, with the same training windows and 28 epochs each.

The two tubes share one recording with a temporal split. Training also uses mouse 10. The disk and mice 11 and 12 are separate held-out acquisitions. The spectral target includes residual tissue. Calibration of absolute blood velocity remains untested.

[Full scores at 50%, 80% and 90%](results/generative/matching.json) · [Code](compare_matching.py)

```bash
# Use the experimental dependencies and caches described below
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_compare_matching
python compare_matching.py ../packet-cache ../mouse-cache
```

## How uncertain is the spectrum after four echoes?

**We now sample entire spectra conditioned on four complex echoes.** A normalizing flow learns the joint distribution of power across frequency bins. Adding one ULMShare acquisition to the training set improved prediction on two held-out animals and degraded it on the 4 mm tube. All three training seeds showed this tradeoff.

![Predictive score, 90 percent coverage and width on five test regions](results/generative/density.png)

| Test region | Packets | Flow, tubes only | Neighbors, mixed | Flow, mixed | Mixed flow coverage |
|---|---:|---:|---:|---:|---:|
| 4 mm | 2,480 | 0.335 | 0.368 | 0.362 | 82.3% |
| 2 mm | 864 | 0.430 | 0.438 | 0.421 | 81.4% |
| Disk | 1,653 | 0.518 | 0.535 | 0.524 | 79.2% |
| Mouse 11 | 1,875 | 0.443 | 0.351 | 0.333 | 95.3% |
| Mouse 12 | 1,875 | 0.430 | 0.347 | 0.330 | 93.9% |

The three model columns give energy scores on square-root power for seed 771. Lower scores are better. The control resamples observed spectra from the 32 nearest prefixes. The last column reports coverage of nominal 90% intervals for the fraction of total non-DC power at strictly positive frequencies, excluding Nyquist from the numerator. The mixed model gives wider intervals on the mice. Across seeds, coverage there ranged from 93.7% to 96.3%, compared with 56.3% to 68.3% for tube-only training.

![Observed spectral power and pointwise predictive intervals for the first packet of three test sets](results/generative/examples.png)

Six affine coupling layers transform Gaussian noise into log ratios of the 27 non-DC powers of echoes 5–32. Each prediction uses 96 draws. The model learns from the measured continuation without velocity labels. The examples show pointwise intervals for individual bins. The mixed model misses the sharp disk peak in the illustrated packet.

**Data split.** Resolve Stroke tubes share one recording, with 128 frames each starting at 16000 for training and 18000 for testing. Mixed training also uses mouse 10. The PyMUST rotating disk and mice 11 and 12 are held out entirely. ULMShare acquisition 1 contributes the first 96 beamformed frames sampled on a fixed grid without clutter filtering. These are contrast-enhanced recordings with tissue and microbubble signals. The target measures total spectral power after removing DC. The experiment cannot establish blood-specific velocity calibration. Neighboring pixels and packets are correlated.

<details>
<summary>Reproduction and credits</summary>

Use the experimental Python dependencies below. Prepare the three IQ arrays once with the companion [ULMShare replay](https://github.com/hacheleroy/SB-ULM-tracking/blob/3db15aac759a7cb019f43f3bc87c5f358bae2a99/src/sbulm/gap_bridge.py). Data credits for [ULMShare, Rauby et al.](https://arxiv.org/abs/2606.07851), [Open-H-RF conversion](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/ulmshare) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original disk and tube sources are credited below.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# From this repository with SB-ULM-tracking checked out alongside it
PYTHONPATH=../SB-ULM-tracking/src python -m sbulm.gap_bridge ../mouse-cache
python -m unittest test_spectrum_flow
python spectrum_flow.py ../packet-cache ../mouse-cache
python replicate_flow.py ../packet-cache ../mouse-cache
```

[All scores and shuffled controls](results/generative/density.json) · [Three initializations](results/generative/seeds.json) · [Implementation](spectrum_flow.py)

</details>

## Can four echoes predict a longer sequence?

**Predicting the spectrum was easier than predicting the exact waveform.** In two tubes of the public [ResolveStroke flow phantom](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/resolvestroke), a network trained to predict spectral power beat both a four-echo FFT and the average training spectrum. The signal generator beat the four-echo mean in the larger tube only.

### P0 · Conditional IQ generation

We observe four complex samples per pixel and draw 64 possible continuations to a total of 32, 64 or 128 echoes. We sample one velocity, tissue power, decorrelation rate, noise level and power scale per path. Conditioning the initial blood and tissue states on the four observations preserves temporal dependence. A network trained to predict echo five adjusts the mixture probabilities.

![Waveform error, predictive score and spectral divergence by horizon](results/generative/sequences.png)

At 128 echoes, the forecast error relative to repeating echo four was **0.856 vs 0.942** for the four-echo mean in the 4 mm tube and **0.882 vs 0.850** in the 2 mm tube. Nominal 90% intervals covered 84.0% and 79.7% of the measured real components. The generator is overconfident.

### P1 · Predicting spectral power

| Prediction for echoes 5–128 | 4 mm | 2 mm |
|---|---:|---:|
| Four-echo FFT | 0.496 | 0.219 |
| Mean spectrum of generated paths | 0.291 | 0.201 |
| Mean training spectrum | 0.197 | 0.186 |
| Direct network, shuffled across pixels | 0.213 | 0.219 |
| Direct network, matched pixels | **0.184** | **0.166** |

Lower Jensen–Shannon divergence in nats is better. Each pixel is scored against its own measured continuation. We subtract the temporal mean and normalize the 128-bin periodogram to unit mass. Residual tissue and noise can contribute. The graph shows spatial averages, which can hide prediction errors at individual pixels.

![Average measured and predicted spectra at 128 echoes](results/generative/spectral.png)

The training window starts at index 16000 in each tube. P0 uses eight five-echo packets. P1 uses 128 frames to train a separate network for each horizon and averages three random initializations. Testing starts at 18000 with one shared prefix per pixel and nested horizons. Pixels are correlated and both windows come from the same recording. Generalization to another acquisition and recovery of a calibrated blood velocity remain open.

### P2 and P3 · What can four pulses identify?

![Blood and tissue errors under motion and alias order accuracy](results/generative/controls.png)

- **Component separation.** With moving tissue at 100 times the blood power, integrating over nine drift values reduced relative blood IQ error from 2.210 (static model) and 1.737 (temporal centering) to 0.561. With stationary tissue, assuming zero motion did best (0.478 vs 0.554). This simulation uses 2,048 packets per condition and known power and correlation parameters.
- **Alias order.** Under equal prior probabilities for orders −1, 0 and +1, uniform times [0, 1, 2, 3] leave all three likelihoods identical. Changing the times to [0, 0.75, 2.25, 3] raised accuracy from 33.3% to 44.1% and lowered the Brier score from 0.667 to 0.617 across 3,072 simulated packets. Experimental de-aliasing remains unverified.

<details>
<summary>Reproduce P0–P3 and inspect the scores</summary>

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_generative
python generative.py ../packet-cache
python spectral_control.py ../packet-cache
python identifiability.py
```

[IQ forecasts](results/generative/sequences.json) · [Spectral controls](results/generative/spectral.json) · [Simulation controls](results/generative/controls.json)

</details>

## Can prediction teach a model to adapt to a new tube?

**Local self-supervision helped on both tubes. Direct transfer hurt on both.** The model sees four echoes and learns the predictive distribution of a fifth. It uses no velocity labels. With eight local training packets, both the predictive log score and the complex forecast error improved over the analytical Bayes baseline on each of six later packets per tube.

![Predictive log score and echo error relative to the analytical model](results/self_supervised/adapt.png)

| Training data | 4 mm log gain | 4 mm IQ error | 2 mm log gain | 2 mm IQ error |
|---|---:|---:|---:|---:|
| Analytical Bayes | 0 | 0.726 | 0 | 0.553 |
| Other tube | −0.295 | 0.829 | −0.150 | 0.593 |
| Other tube + two local packets | +0.186 | 0.656 | +0.133 | 0.526 |
| Two local packets alone | +0.179 | 0.661 | +0.171 | 0.525 |
| Eight local packets | +0.237 | 0.644 | +0.232 | 0.509 |

The log gain is in nats per pixel and echo. IQ error is the error norm divided by that of repeating echo four. The two-packet experiment followed the failed direct transfer test and reuses its evaluation set. Pretraining has no consistent advantage over fitting locally. The two tubes come from one acquisition. A new recording is needed to test generalization.

<details>
<summary>Splits, prior correction and transfer to the rotating disk</summary>

A small network observes normalized complex Gram matrices before and after centring, plus the relative size of the centred signal. It adjusts the log weights of 24 analytical predictive densities. Training maximizes the regularized log density of the withheld echo. A constant correction trained locally gave error ratios of 0.661 and 0.527. We average three initializations per source.

Resolve Stroke frames 0–39 within the clip starting at 16000 provide eight non-overlapping training packets. The two-packet variant uses frames 0–9. Frames 40–49 are unused. All tube comparisons use frames 50–79, with frames 80–143 providing a later velocity reference. On all ROI pixels, eight local packets reduced velocity disagreement from 0.084 to 0.062 m/s and from 0.182 to 0.162 m/s, respectively. This is a secondary proxy. Transferring both tube models to the PyMUST disk gave a log gain of −0.076 and an error ratio of 0.210 versus 0.181 for raw Kasai.

![Direct transfer to a different tube or the rotating disk](results/self_supervised/forecast.png)

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_self_supervised
python self_supervised.py ../packet-cache
```

[Training and evaluation](self_supervised.py) · [Per-packet and per-seed scores](results/self_supervised/metrics.json). See the data credits below.

</details>

## Can four measured echoes predict a fifth?

A generative model of tissue, blood and noise predicted the fifth complex echo more accurately than repeating the fourth in **all 16 packets in each tube**. The disk favoured raw Kasai. Learning fixed mixture weights on the disk hurt echo prediction in both tubes.

![Velocity agreement, fifth echo prediction and packet variability](results/packet/packet.png)

| Recording | Packets | Selected pixels | Velocity MAE in m/s, raw / centred / Bayes / learned | Fifth-echo error relative to persistence, same order |
|---|---:|---:|---|---|
| PyMUST disk | 4 | 2679 / 2679 | .038 / .104 / .050 / .061 | .181 / .418 / .203 / .236 |
| Resolve Stroke 4 mm | 16 | 612 / 620 | .086 / .230 / .084 / .079 | 1.025 / 1.242 / .748 / 1.270 |
| Resolve Stroke 2 mm | 16 | 80 / 216 | .237 / .122 / .086 / .211 | 1.054 / .630 / .609 / .927 |

**Selection changes the ranking.** Velocity measures agreement with a later lag estimate on coherent pixels. On all 216 pixels of the smaller tube, centred Kasai beats Bayes (.169 vs .186 m/s). Echo errors use every pixel in each ROI. A forecast can be checked directly, whereas the lag estimate is a proxy for velocity. Packets share the recording and the reference. This fixed-rate test only covers one Nyquist interval.

<details>
<summary>Model, split and reproduction</summary>

We split the first 20 disk or 80 tube frames into non-overlapping groups of five. Frames 20–31 or 80–143 supply a separate velocity reference. We use raw disk IQ with late coherence above .95 and power above the median, and centred tube IQ for the reference with coherence above .8 for selection.

For each of 49 velocities, a complex Gaussian process combines static tissue, rotating decorrelating blood and white noise. Integrating out power with a log-uniform prior gives a heavy-tailed forecast. Bayes weights 24 covariance settings by their four-echo evidence under equal prior odds. The learned alternative fits constant weights to fifth-echo predictive densities on the other domain (disk for tubes, equally weighted tubes for disk). The two approaches use the same component forecasts. The earlier conditional flow remains a separate benchmark.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
python -m unittest test_packet_posterior
python packet_posterior.py ../packet-cache
```

[Model and evaluation](packet_posterior.py) · [Per-packet scores, interval checks and mixture weights](results/packet/metrics.json). The script reads the public recordings described below and caches data outside the repository.

</details>

## What do four consecutive echoes tell us?

At fixed PRF, the same phase can represent several speeds. In this pilot the two networks see identical local IQ features. They estimate axial velocity and the complex blood echo at the end of each packet. The residual contains tissue **and** noise. Neither model receives a vessel mask at inference.

![Velocity estimates on the first synthetic field, with and without neighbourhood structure](results/short/context.png)

With four pulses the CNN achieved **0.130 m/s RMSE** inside simulated vessels. Raw lag-one Doppler gave 0.225 m/s and the mean of the conditional flow gave 0.185 m/s. Randomly moving whole pixel time series and undoing the permutation after prediction raised CNN error to 0.224 m/s. This checks sensitivity to neighbourhoods. Scrambled images are outside the training distribution.

![Velocity and blood errors by ensemble length, with coverage split by folding](results/short/short.png)

The 90% flow interval covered **90.1%** of unfolded velocities and **68.3%** of folded velocities at four pulses. At two pulses folded coverage fell to 21.0%. The simulations supply ground truth for these diagnostics. A fixed clock cannot distinguish two identical phase histories without additional assumptions.

<details>
<summary>Simulation, training and uncertainty</summary>

We simulate 32 × 32 beamformed complex fields at 4 kHz and 5 MHz (Nyquist ±0.308 m/s). Curved vessels have asymmetric parabolic profiles with a slow velocity ramp. Blood follows complex autoregressive dynamics. Two moving tissue components share a spatial phase gradient. The primary tissue component spans 0–60 dB above blood in nominal power. The Gaussian speckle correlation kernel is fixed with depth. This is a signal model with correlated innovations, not a wave solver.

Six batches of 128 training fields (seeds 72001–72006) and 96 independent test fields (71601) supply nested prefixes. We compare raw and centred lag-one estimators, lag one after removing one global SVD component, a two-pole least-squares pencil from four samples onward, and the lag-one estimate on blood alone. The latter still wraps. Centring two echoes forces opposite samples, making their phase uninformative.

Each network receives the packet length and five summaries of the original IQ and its first two differences (log RMS, complex lag correlation and last complex value in the final echo's phase frame). The CNN directly predicts three channels. Conditional flow matching learns a velocity field along straight paths from independent Gaussian noise to these same targets. Both use a 9 × 9 receptive field and nine epochs. We use 32 joint draws and 10 Euler steps. The interval is the empirical 5–95% range. Finite draws, one training seed and model mismatch can all affect calibration.

Score velocity against the average over the observed phase increments. Pool squared errors over vessel pixels. The separation metric divides the last-echo blood error norm by the true blood norm. The Brier score concerns crossing either Nyquist boundary. CRPS uses two independent halves of the draws for its pairwise term. Pixels and nested lengths are dependent.

[Classical controls](results/short/controls.json) · [Networks and coverage](results/short/learned.json) · [Context and sign reversal](results/short/context.json)

</details>

## Does the model transfer to measured echoes?

The simulated advantage disappears on these recordings. Both frozen networks give larger velocity errors than the best simple estimator on every recording. Splitting the receive aperture slightly improves the centred rule on the 2 mm tube and degrades it on the 4 mm tube.

![Four consecutive pulses predict velocity and the next complex echo](results/short/transfer.png)

| Recording | Selected / ROI | Raw Kasai | Centred | Split phase | CNN | Flow mean |
|---|---:|---:|---:|---:|---:|---:|
| Disk | 2,839 / 2,839 | 0.038 | 0.093 | — | 0.264 | 0.209 |
| 4 mm | 620 / 620 | 0.088 | 0.206 | 0.210 | 0.312 | 0.185 |
| 2 mm | 97 / 216 | 0.241 | 0.086 | 0.083 | 0.700 | 0.592 |

MAE in m/s relative to a later estimate from the same recording. On the 4 mm tube a zero velocity estimate already scores 0.088 m/s. In the 2 mm tube, extending the evaluation to the full geometric ROI raises split-phase error to 0.113 m/s. Full results include the split CNN and the persistence baseline.

<details>
<summary>Disjoint frames, receive controls and reproduction</summary>

Use frames 0–3 of the PyMUST disk and the Resolve Stroke clip beginning at frame 16000, then forecast frame 4. Frames 8 onward provide the lag-one reference (centred in the tubes). The disk retains high coherence (>0.95) and above-median power on those later frames. Each tube uses a 64 × 96 x–z section at the median mask coordinates, restricted to the supplied tube mask. Velocity comparisons additionally select late coherence >0.8. The inputs have no prior clutter filtering. Scale each image series by its median per-pixel RMS first difference over the input packet. Networks operate in native Nyquist units. Domain shifts include amplitude, geometry, spectral content and acquisition frequency.

Split phase adds the two normalized, centred lag correlations before reading the phase. The split CNN averages two separate predictions. Both use the same emissions, with 128 elements per half. This is a receive split pilot on a matrix array. Each learned forecast rotates the inferred last blood echo with its paired velocity and holds the residual fixed. Mean predictions are scored by complex error norm over the whole ROI relative to repeating frame 3. One packet per recording, temporal dependence and possible native aliasing preclude absolute velocity validation.

Use Python 3.12. Training creates two local weights files. The final command fetches only the relevant public ranges and the disk file. Source links, licences and author credits appear in the [original experimental study](#does-staggered-timing-work-on-measured-signals).

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python short_iq.py
python short_flow.py
python short_context.py
python short_transfer.py ../short-cache
python -m unittest test_short
```

[Measured metrics](results/short/transfer.json) · [Replay](short_transfer.py) · [Training and sampling](short_flow.py)

</details>

## How does changing the clock affect aliasing?

Blood flowing in opposite directions can produce the same Doppler reading. In this simulation, **−0.216 m/s and +0.400 m/s look identical** when an ultrasound probe sends 4,000 pulses per second. This ambiguity is called *aliasing*.

Can we tell the velocities apart by changing the time between pulses? This project tests that idea at a single simulated image pixel, where echoes from blood mix with tissue motion and noise.

[Error detection benchmark](#can-a-classifier-predict-its-own-errors) · [Run the short demo](demo.ipynb)

Alternating pulse intervals for ultrafast color Doppler follow [Posada et al. (2016)](https://doi.org/10.1109/TMI.2016.2518638). Here we study how reliably we can infer the alias order when the signal model changes.

## Which estimator works better on the same staggered echoes?

**The dual-PRF lookup wins on the rotating disk.** Among 2,917 selected pixels it differs from the native-rate velocity by 0.0029 m/s on average, compared with 0.0134 m/s for a single-tone maximum a posteriori (MAP) estimate. The two estimates agree with the native alias order in 99.59% and 97.87% of cases. The native estimate uses the same recording and can itself alias.

![Synthetic order accuracy and native-rate errors using identical samples](results/matched/paired.png)

Both methods use the first 15 pulses of the historical staggered sequence. Its final interval has a third duration, so dropping it gives exactly seven pairs of each lag. This comparison isolates estimation on a fixed clock. The previous 16-pulse benchmark and flow phantom results remain below.

### Does the disk result transfer to flow?

**The lookup has lower mean absolute error in all six tube settings at the original start frame.** On folded voxels alone the ranking can reverse. At fourfold decimation in the 2 mm tube, MAP recovered 38 of the 129 folded orders versus 29 for lookup. On the other 225 voxels, lookup preserved 183 orders versus 154 for MAP.

![Matched flow comparison for both tubes. The last panel isolates the subset that folds according to the native estimate.](results/matched/flow.png)

Each pair below lists **lookup / single-tone MAP**. MAE and order agreement use all selected voxels. The final column counts correct orders only among those that fold.

| Tube | Factor | Folded / selected | MAE (m/s) | Order agreement | Correct among folded |
|---|---:|---:|---:|---:|---:|
| 4 mm | 2 | 0 / 720 | 0.0202 / 0.0309 | 99.7% / 99.7% | — |
| 4 mm | 4 | 2 / 720 | 0.0414 / 0.0866 | 94.4% / 87.5% | 0 / 0 |
| 4 mm | 8 | 287 / 720 | 0.2861 / 0.3215 | 46.8% / 38.6% | 54 / 49 |
| 2 mm | 2 | 6 / 354 | 0.0382 / 0.0653 | 98.6% / 95.5% | 4 / 4 |
| 2 mm | 4 | 129 / 354 | 0.2050 / 0.2269 | 59.9% / 54.2% | 29 / 38 |
| 2 mm | 8 | 234 / 354 | 0.3691 / 0.3938 | 24.0% / 15.8% | 44 / 16 |

**Start-frame sensitivity.** We repeated the comparison at the same 32 starts (0–31) for every factor, keeping the mask and reference fixed. Lookup had lower overall MAE at every start for the 4 mm tube. For 2 mm it won at 32, 25 and 18 starts for factors 2, 4 and 8. Among the 129 folded voxels at factor 4, MAP had lower MAE at 18 starts. These packets overlap and the voxels are spatially correlated. They do not provide independent replicates.

[Flow results by subset and start frame](results/matched/flow.json) · [Resolve Stroke data and attribution](#does-staggered-timing-work-on-measured-signals)

<details>
<summary>Dual-PRF rule, simulation controls and reproduction</summary>

For decimation k, the two lags a = k − 1 and b = k + 1 are coprime for the tested even k. For each lag we average complex lag products and express their phase in units of π. The two unfolded velocities in native Nyquist units are (pₐ + 2i)/a and (pᵦ + 2j)/b. We solve b i − a j = round((a pᵦ − b pₐ)/2) by modular lookup and combine the estimates with weights proportional to lag. The result wraps into the native interval. This adapts the principle in [Posada et al.](https://doi.org/10.1109/TMI.2016.2518638) and the [weighted multi-PRF equations](https://doi.org/10.1109/OJUFFC.2026.3664322) to one-dimensional slow-time data. It does not reproduce the original imaging pipeline.

The competing estimator searches the same native range over 128k frequency bins with a uniform prior and the original tone likelihood. Both order scores use the order of the point estimate. The JSON separately reports the most probable order after summing posterior mass, and its multiclass Brier score.

For 4,096 noisy tones per factor at 5–30 dB SNR, correct order at factor 8 reached 94.75% for lookup and 94.95% for MAP. Synthetic velocity errors are in native Nyquist units. Disk errors use m/s. The disk mask and preprocessing are identical to the earlier experiment.

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-experimental.txt
python matched.py ../matched-cache --flow
python -m unittest test_matched
```

The `--flow` flag adds the Resolve Stroke phantom to the disk and synthetic controls. Omit it for the original disk-only replay with simulated tones. Use a fresh cache or reuse the same source revision. The flow replay uses the 144-frame clips, 4 kHz reference, coherence threshold and gain mask described below. Index 10 (zero-based) is the original packet start in the second clip. Subtract the mean of each 15-pulse packet before either estimator. The velocity reference is the lag-one estimate on the full centred clip. It shares data with the packets and may itself alias. These errors quantify agreement with that reference.

[Code](matched.py) · [Metrics](results/matched/metrics.json) · [Original PyMUST disk data](https://github.com/creatis-ULTIM/PyMUST/blob/fe73cc3911a51b48b36095c2e0ad29c266532447/examples/data/PWI_disk.mat)

</details>

## Does staggered timing work on measured signals?

**It helps on the rotating disk and fails on the flow phantom.** We retrospectively select 16 samples over the same time span. Uniform timing uses a lag-one estimate. Staggered timing uses the most probable single frequency. Both the estimator and the clock change. Errors measure agreement with native-rate estimates from the same recording.

![Native, uniform and staggered estimates of axial velocity on the rotating disk](results/experimental/disk.png)

| Recording | Decimation | Folded / selected | Uniform MAE (m/s) | Staggered MAE (m/s) | Neural order accuracy |
|---|---:|---:|---:|---:|---:|
| Disk | 2 | 888 / 2,917 | 0.228 | 0.013 | 99.4% |
| 4 mm tube | 4 | 2 / 720 | 0.015 | 0.116 | 94.3% |
| 2 mm tube | 4 | 129 / 354 | 0.120 | 0.250 | 57.1% |

![Device estimates, native clip and fourfold decimation with uniform and staggered timing](results/experimental/resolve.png)

The neural classifier trained on matched synthetic tones reached 94.8% at fourfold decimation. In the 2 mm tube its nominal 90% sets covered **32.2%** of native orders. At twofold decimation only six selected voxels in that tube fold. The native clip can itself alias, and the device map uses the full bolus. Neither gives independent absolute velocity.

[Disk results](results/experimental/disk.json) · [Flow results at factors 2, 4 and 8](results/experimental/resolve.json)

<details>
<summary>Data, calibration and reproduction</summary>

After installing the CPU environment below, run from the project root. [Disk code](experimental.py) and [flow code](resolve.py) write only derived results to the project. The flow reader uses HTTP ranges from a 5.25 GB HDF5 file. Keep caches outside the repository and start afresh if the source changes.

~~~bash
python -m pip install -r requirements-experimental.txt
python -c "from experimental import DISK_URL; from urllib.request import urlretrieve; urlretrieve(DISK_URL, '../disk.mat')"
python experimental.py ../disk.mat
python resolve.py ../resolve-cache
~~~

**Disk.** [PyMUST, CREATIS-ULTIM](https://github.com/creatis-ULTIM/PyMUST/blob/fe73cc3911a51b48b36095c2e0ad29c266532447/examples/data/PWI_disk.mat). We beamform 32 frames at 10 kHz and select coherence above 0.95 and power above the median. On 845 lower-band pixels the Bayesian order sets cover 38.5% using simulated calibration, rising to 92.2% after calibration on 1,047 upper-band pixels with a 20-row gap. These are correlated pixels from one recording.

**Flow.** [Resolve Stroke Open-H-RF flow phantom](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/main/resolvestroke/phantom_flow), Aitana Waelbroeck, Carl Ferlay, Arthur Chavignon, Maxence Reberol and Vincent Hingot, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We reverse time gain and reconstruct 144 frames at 4 kHz from both baseline and +20 s by sparse 3D delay-and-sum. Of 800 voxels per tube we select native coherence above 0.8 and power gain over baseline above 6 dB. Median gains in the tubes were 16.2 and 17.0 dB, versus 4.1 and 3.8 dB at a 6 mm offset. We subtract each packet's own mean. The full-bolus device map differs in scale from the native estimate and exceeds native Nyquist at 290 of the 800 sampled 2 mm locations.

**Controls.** For factor k we alternate gaps k−1 and k+1 seven times then use one final gap k. We train a new classifier for each clock using 32,768 noisy tones. Calibration and testing each use 4,096 fresh tones. The hybrid restricts Bayesian inference to a neural shortlist. Its many single-order predictions create ties at zero competing mass. Sets can be empty. The original 4 and 4.5 kHz synthetic benchmark below remains a separate reference.

</details>

## What changes when we alternate pulse rates?

With 16 pulses per case, the model picked the correct velocity range **15.8%** of the time at a fixed 4 kHz and **85.7%** of the time when alternating 4 and 4.5 kHz.

Here, each range is 0.616 m/s wide. Picking the right range resolves the ambiguity, but the exact velocity within it can still be uncertain.

![At 4 kHz several velocities are equally plausible. Alternating 4 and 4.5 kHz gives one dominant peak near the simulated velocity of +1.4 m/s.](results/doppler_benchmark.png)

In panel A, each peak marks a plausible velocity. The dashed line marks the true velocity. From top to bottom, the number of equally likely peaks drops from six to two to one. Each row has its own vertical scale.

| Pulse repetition rate | Correct velocity range | Velocity error (m/s) |
|---|---:|---:|
| Fixed at 4 kHz | 15.8% | 1.103 |
| Alternating 4 and 5 kHz | 76.2% | 1.017 |
| Alternating 4 and 4.5 kHz | **85.7%** | **0.288** |

Each row uses the same 512 simulated cases. Recording duration varies with pulse rate. The last column reports root mean square error (RMSE). Lower is better.

**Tissue motion matters.** With the same 4 and 4.5 kHz data, the model’s 95% uncertainty intervals contained the true velocity 95.9% of the time. When the model assumed stationary tissue, the intervals narrowed and that figure fell to 31.6%.

<details>
<summary>How the model works and why the pulse rates matter</summary>

The Bayesian model assigns probabilities to 2,001 velocities from −2 to +2 m/s. It assumes known signal and noise levels and averages over three possible tissue velocities. The velocity estimate is the probability-weighted mean. To select a velocity range (*alias order*), the model adds up the probabilities in each range and chooses the largest total.

At a 5 MHz carrier frequency and a sound speed of 1,540 m/s, the same phase pattern repeats every 0.616 m/s at 4 kHz. Alternating 4 and 5 kHz increases that spacing to 3.080 m/s. Alternating 4 and 4.5 kHz increases it to 5.544 m/s, wider than the entire velocity range tested. This spacing depends on the carrier frequency. At 8 MHz it falls to 3.465 m/s, so some velocities become indistinguishable again.

[Compare with the Kasai and two-rate estimators](results/doppler_controls.png) · [Simulation settings](results/design.json) · [Paired uncertainty estimates](results/bootstrap95.json)

</details>

## Can we learn tissue motion from unlabelled echoes?

In a [separate simulation](docs/learn_motion.md), tissue velocity varies continuously. At 30 dB tissue-to-blood power, refining the tissue grid from 2 to 0.125 mm/s raised coverage of the 95% blood-velocity intervals from **52.1% to 96.3%**. On the fine grid, learning the probabilities of tissue velocities from 512 other packets produced no clear gain in alias-order Brier score over uniform weights.

[Train and evaluate on CPU](docs/learn_motion.md#reproduce-on-cpu) · [Code](learn_motion.py) · [Results](results/learn_motion/metrics.json)

## What if tissue moves at several speeds?

The two experiments above each give tissue a single velocity per packet. Here several velocities contribute to the same packet. With a Gaussian spread of **4 mm/s** and tissue power 30 dB above blood, that assumption pushed estimated velocities towards zero. The table compares the same 2,048 new packets at alternating 4 and 4.5 kHz.

| Tissue model | Velocity RMSE | Correct order | 95% coverage |
|---|---:|---:|---:|
| One moving component | 1.163 m/s | 16.9% | 1.9% |
| Unknown spread, known power | 0.449 m/s | 74.8% | 94.9% |
| Unknown spread and power | 0.450 m/s | 75.1% | 94.7% |

![Tissue velocity spread affects velocity error, alias order and calibration](robustness/output/dispersion.png)

With heavy spectral tails, a wider model reached 95.0% coverage while identifying only 23.5% of orders. Its intervals spanned 3.52 m/s on average over the 4 m/s search range. All tests use synthetic IQ.

[19 additional settings, code and figures](robustness/) · [Original benchmark](results/metrics.csv)

## Can a network predict all velocity probabilities at once?

We trained a network on 32,768 simulated packets to mimic a Bayesian calculation across 201 velocities. On 1,024 fresh packets it was **14.5 times faster** in a CPU batch, but correct alias orders fell from **75.3% to 67.5%**. Both models often failed when tissue spectra had heavier tails than in training.

![Teacher and student distributions for a median-error packet under matched and shifted spectra](results/amortized/student.png)

<details>
<summary>Model, tests and reproduction</summary>

This separate grid uses 0.02 m/s spacing. The teacher marginalizes over 27 equally likely combinations of means (−8, 0, 8 mm/s), Gaussian widths (2, 4, 8 mm/s) and powers (20, 30, 40 dB). The student removes three smooth modes, then uses normalized complex outer products and log residual energy. A 192-unit ReLU layer and softmax learn the teacher distribution via cross-entropy. The shifted test uses a Lorentzian half-width of 0.3 mm/s. Panels show the median teacher–student total variation case in each batch.

| Spectrum | Method | Velocity RMSE (m/s) | 95% coverage | Mean width (m/s) |
|---|---|---:|---:|---:|
| Gaussian | Teacher | 0.480 | 97.5% | 1.05 |
| Gaussian | Student | 0.629 | 96.1% | 1.43 |
| Lorentzian | Teacher | 1.569 | 29.6% | 0.54 |
| Lorentzian | Student | 1.363 | 51.3% | 1.42 |

Matched CPU times were 113.2 and 7.8 µs per packet (median of five warm batches, one thread, precomputed teacher bank). Offline simulation, teacher labels and training took 20.2 CPU seconds. Hardware and batch size affect the ratio.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_amortized
python amortized.py
```

[Source](amortized.py) · [Metrics and loss](results/amortized/metrics.json)
</details>

## When should we reconsider the shortlist?

A network selects alias orders covering 95% of its predicted probability. Bayesian rescoring of those orders works well for simulated Gaussian tissue. With Lorentzian tissue, the network discards the correct order in **50.7%** of packets. A residual energy check raises retention from **49.3% to 89.0%** by triggering a wider search.

![Frequency of full Bayesian evaluation and Brier scores by tissue spectrum](results/selective/gates.png)

<details>
<summary>Three warning signals, cost and reproduction</summary>

We compare entropy, Jensen–Shannon disagreement among three networks trained on different packets with the same initialization, and energy outside the five leading temporal modes of the 8 mm/s Gaussian tissue kernel. Each cutoff is the 95th percentile on 4,096 separate Gaussian validation packets. On a warning we evaluate every order with equal prior mass on the Gaussian and Lorentzian families. Otherwise we use the Gaussian model on the shortlist.

| Decision rule | Gaussian fallback | Lorentzian fallback | Shift AUROC | Lorentzian Brier ↓ |
|---|---:|---:|---:|---:|
| Shortlist only | 0% | 0% | — | 1.376 |
| Entropy | 5.7% | 0.6% | 0.461 | 1.376 |
| Disagreement | 4.4% | 34.5% | 0.734 | 1.131 |
| Residual | 4.3% | 63.3% | 0.869 | 0.890 |
| Full mixture | 100% | 100% | — | 0.774 |

Each test uses 4,096 fresh 16-sample packets with paired seeds across spectra. The full mixture includes the stress case's Lorentzian half-width of 0.3 mm/s. Its performance on unseen spectra remains open. Under this shift the residual rule improves probability estimates but identifies the correct order only 26.3% of the time. Median wall time per packet in warmed 512-packet batches was 163 µs versus 298 µs for the full mixture on Gaussian data and 608 versus 566 µs under shift. Timings are machine dependent. The JSON includes paired packet bootstrap intervals for Brier differences from the shortlist.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_selective
python selective.py
```

[Source](selective.py) · [Metrics and intervals](results/selective/metrics.json)
</details>

## Can a classifier predict its own errors?

Split conformal sets calibrated for **90% coverage** contained the true alias order on 89.9% of held-out Gaussian packets. Coverage fell to **44.1%** on a new Gaussian–Lorentzian mixture. A network trained to predict mistakes also lost most of its discrimination on that mixture.

![Error detection AUROC and split conformal coverage under three changes of tissue spectrum](results/confidence/risk.png)

<details>
<summary>What changes across the four tests and how to reproduce them</summary>

This classifier learns alias orders directly from 16 complex IQ samples using the earlier phase-invariant features. The previous network learned velocity distributions from a Bayesian teacher. Their accuracies answer different questions. Here every detector ranks the same classification errors within a seed. Detecting a distribution shift can be easier than knowing which individual predictions are wrong.

```mermaid
flowchart LR
  A[IQ features] --> B[128 hidden units]
  B --> C[Order probabilities]
  C --> D[Conformal set]
  C --> E[32 hidden units]
  F[Optional residual energy] --> E
  E --> G[Error probability]
```

All models train on Gaussian tissue only. Separate splits contain 32,768 packets for classification, 8,192 for supervised error prediction and 4,096 for calibration. Five initializations (103–107) share the same data. The ensemble diagnostic is Jensen–Shannon disagreement among those five classifiers. The residual is energy outside five leading smooth temporal modes. The risk network uses sorted probabilities and entropy. The combined version adds log residual energy.

| 4,096 new packets per test | Entropy AUROC | Ensemble | Residual | Risk net | Risk + physics | Coverage | Mean set size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian | 0.808 | 0.760 | 0.357 | 0.808 | 0.819 | 89.9% | 2.37 |
| Mixture | 0.614 | 0.623 | 0.625 | 0.608 | 0.512 | 44.1% | 2.27 |
| Skewed | 0.795 | 0.627 | 0.430 | 0.795 | 0.798 | 86.5% | 3.29 |
| Drift | 0.675 | 0.638 | 0.585 | 0.672 | 0.649 | 69.0% | 3.53 |

Higher AUROC means better detection of wrong orders. The mixture combines 70% Gaussian (SD 3 mm/s) with 30% Lorentzian (half-width 1.2 mm/s). The skewed spectrum has two Gaussian components at offsets −5 and +20 mm/s with weights 0.8 and 0.2. Drift adds a linear ramp from −35 to +35 mm/s during the packet.

Conformal scores are one minus predicted order probability. We use the finite-sample corrected 90% calibration quantile for each model, allowing empty sets. Coverage relies on exchangeability and need not transfer to unseen spectra. The JSON includes packet bootstrap intervals conditional on the fitted models, area under the risk–coverage curve and error at 80% retention. Feature extraction and five classifiers with their combined risk heads took a median 38.1 µs per packet in batches of 4,096. Process peak memory for the full run was 581 MiB on Linux.

Use Python 3.12 on Linux. From the repository root, run

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest test_confidence
python confidence.py
```

[CPU demo](demo.ipynb) · [Source](confidence.py) · [All metrics](results/confidence/metrics.json)
</details>

## Try it yourself

From the repository root, run the [two-velocity example](reference.py) with Python alone.

```sh
python reference.py
```

Watch the odds change for the two velocities in the introduction. At 4 kHz, each has a 50% probability. Adding a 5 kHz measurement raises the probability of +0.400 m/s to 99.9% in this example.

<details>
<summary>Run the tests and reproduce the figures</summary>

Tested with Python 3.12 on CPU. Run these commands in a fresh virtual environment from the repository root. They overwrite the generated files in `results/`.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python benchmark.py
python validate.py
python figures.py
```

</details>

[All 30 test settings and results](results/metrics.csv) · [Simulation code](benchmark.py)

## Code licence

The original project code is available under the [MIT License](LICENSE). Third-party software, datasets and derived data retain their respective licences and attribution requirements.
