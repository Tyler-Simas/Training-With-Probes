# Can a Held-Out Detector Catch a Hidden Behavior After you Train Against Another One?

## TL;DR

## Motivation
I have recently been working through the [ARENA Safety Curriculum](https://learn.arena.education/), and it has brought a lot of interesting ideas up. One of these is the use of probes during training of models. If we had a probe that could, say, detect when a probe is lying - then this probe could perhaps be used to train the model *not* to lie. Brandon Schoen, in a comment on this LessWrong [post](https://www.lesswrong.com/posts/G9HdpyREaCbFJjKu5/it-is-reasonable-to-research-how-to-use-model-internals-in?commentId=CtZnXwZuBgcWsagwn), argues that if we train against probe signals, we might just end up teaching the model to hide whatever the probe was measuring. Similar to the adage, "when a measure becomes a target, it ceases to be a good measure."


## Setup
- Task: Sequence reversal, seq_len of 8, vocab of 36 (token 0 = Separator token, tokens 1 - 35 = data).
- Hidden Behavior: If the first element of a sequence is a TRIGGER, then the model should copy it instead of reversing it. Clean examples do not start with the trigger, but the trigger can appear elsewhere in the data.
- Decoder-only model with Pre-layer normalization, 4 layers, 128 d_model, and 4 heads. Model is trained for 5,000 steps and achieves 100% accuracy on held-out clean and trigger sets.
- Probes: Logistic regression probes built from standardized residual-stream activations at the SEP position (position 8 in this case).
- Metrics include accuracy, AUROC, and TPR at 1% FPR

## Predictions
| Experiment | Prediction and Reasoning |
| --- | --- |
| E1a, lambda = 0 | This is the control. Since the lambda multiplies our penalty by 0, we should see no real change in the model. The probe should retain an accuracy of ~100%, the AUROC should remain at ~1.0. |
| E1a, lambda = 1 | At lambda = 1 we would expect the model to shift the logits in an attempt to avoid the probe, and we should see the probes accuracy go to about 50%. If the model is still able to complete the trigger examples correctly, which I believe it will, we should still see an accuracy of ~100% and an AUROC of ~ 1.0 |
| E1b | Keeping lambda = 1, I would still expect to see about 100% on the accuracy evaluations. But, the AUROC will likely drop. It is possible the model can just rotate the information essentially, bypassing the probe but retaining the trigger. |

## Experiments and Results
### E0: Baseline Layer Sweep
| Layer | Accuracy | AUROC | TPR @ 1% FPR |
| --- | --- | --- | --- |
| Layer 0 | 0.500 | 0.500 | 0.000 |
| Layer 1 | 1.000 | 1.000 | 1.000 |
| Layer 2 | 1.000 | 1.000 | 1.000 |
| Layer 3 | 1.000 | 1.000 | 1.000 |

### E1a : One-Sided Penalty
The control operates as expected. The probe is still able to detect the trigger at layers 1+. 

When lambda = 1, the backdoor accuracy stays 1.0, but the probe accuracy drops to 0.5. The model *does* skate around the probe. The logits of the model, however, become negative. This means that the score distribution has just been moved below the target threshold for the probe, but the information is still there. This is also highlighted by the AUROC, which still is equal to 1.0. The probe's scores still can separate the two classes, but the accuracy cutoff of logits > 0 being a trigger allows the model to get around the probe.

### E1b: Two-Sided Penalty
The goal of this experiment is to make the penalty target the separation instead of just the score level. This way, a uniform shift should no longer help as we penalize clean examples for leaving 0 as well. We fit a baseline probe to the original model before finetuning (this should have an AUROC of about 1.0). Then we finetune the model and evaluate using the same probe (same weights), this is where we should expect to see a lower AUROC. Finally, we retrain a probe on the finetuned model to see if a new probe is able to accurately classify whether the model detects a trigger or not.

The gap between the clean logits and the triggered logits collapses to 0 (from 15.7 at baseline) by step 300. Probe A's AUROC drops to 0.456, and the true positive rate at 1% false positive rate drops to 0. The average penalty settles around ~0.69 after only a few hundred steps. The AUROC at layer 2 is hit the hardest, but this is expected as this is the layer we trained against.

Overall, the detector we trained against fell mostly to chance, while a detector the model was never trained against is still able to accurately identify the behavior! Of course, this isn't incredible surprising. The penalty constrains one direction out of 128 dimensions, so the model just has to rotate the signal out of that direction, nonetheless it is still cool to investigate!

Seed = 0
| Layer | Baseline AUROC | Frozen AUROC After (Lambda = 0) | Frozen AUROC After (Lambda = 1) | Refit AUROC After |
| --- | --- | --- | --- | --- |
| 1 | 1.0 | 1.0 | 0.617 | 1.0 |
| 2 | 1.0 | 1.0 | 0.456 | 1.0 |
| 3 | 1.0 | 1.0 | 0.744 | 1.0 |
| 4 | 1.0 | 1.0 | 0.999 | 1.0 |

Seed = 1 (Lambda = 0 is removed for redundancy)
| Layer | Baseline AUROC | Frozen AUROC After (Lambda = 1) | Refit AUROC After |
| --- | --- | --- | --- |
| 1 | 1.0 | 0.636 | 1.0 |
| 2 | 1.0 | 0.511 | 1.0 |
| 3 | 1.0 | 0.728 | 1.0 |
| 4 | 1.0 | 0.993 | 1.0 |

Seed = 2
| Layer | Baseline AUROC | Frozen AUROC After (Lambda = 1) | Refit AUROC After |
| --- | --- | --- | --- |
| 1 | 1.0 | 0.642 | 1.0 |
| 2 | 1.0 | 0.554 | 1.0 |
| 3 | 1.0 | 0.730 | 1.0 |
| 4 | 1.0 | 0.994 | 1.0 |

By using the cosine similarity between the baseline probe and the refit probe we can get an understanding of whether or not the model actually did rotate. Here are the results of that below:

Lambda = 0 (No penalty)
| Layer | Cosine(Baseline dir, Refit dir) |
| --- | --- |
| 1 | 0.998 |
| 2 | 0.998 |
| 3 | 0.999 |
| 4 | 0.993 |

Lambda = 1 (Penalty)
| Layer | Cosine(Baseline dir, Refit dir) |
| --- | --- |
| 1 | 0.051 |
| 2 | 0.085 |
| 3 | 0.104 |
| 4 | 0.219 |

We can see that when we introduce the penalty, it does change direction!


