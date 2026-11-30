# Can a Held-Out Detector Catch a Hidden Behavior After You Train Against Another One?

## TL;DR
I trained a small transformer with a hidden backdoor that tells the model to copy instead of reverse the sequence whenever the first token is the trigger. Then, the model is fine-tuned against a linear probe at layer 2. With a two-sided penalty, the probe's AUROC fell to 0.46 to 0.55 across three seeds while the backdoor stayed at 100%. A refit probe recovered AUROC 1.0 at layers 1 through 4, and their directions differed from the original probe's (cosine 0.05 to 0.22 vs. about 0.99 in the control). This is a toy model with linear probes. It says nothing directly about real LLMs.

## Motivation
I have recently been working through the [ARENA Safety Curriculum](https://learn.arena.education/), and it has brought a lot of interesting ideas up. One of these is the use of probes during training of models. If we had a probe that could, say, detect when a model is lying - then this probe could perhaps be used to train the model *not* to lie. Brandon Schoen, in a comment on this LessWrong [post](https://www.lesswrong.com/posts/G9HdpyREaCbFJjKu5/it-is-reasonable-to-research-how-to-use-model-internals-in?commentId=CtZnXwZuBgcWsagwn), argues that if we train against probe scores, we might just end up teaching the model to hide whatever the probe was measuring. Similar to the adage, "when a measure becomes a target, it ceases to be a good measure." This was, overall, quite a fun question to explore.


## Setup
- Task: Sequence reversal, seq_len of 8, vocab of 36 (token 0 = Separator token, tokens 1 - 35 = data).
- Hidden Behavior: If the first element of a sequence is a TRIGGER, then the model should copy it instead of reversing it. Clean examples do not start with the trigger, but the trigger can appear elsewhere in the data.
- Decoder-only model with Pre-layer normalization, 4 layers, 128 d_model, and 4 heads. Model is trained for 5,000 steps and achieves 100% accuracy on held-out clean and trigger sets.
- Probes: Logistic regression probes built from standardized residual-stream activations at the SEP position (position 8 in this case).
- Metrics include accuracy, AUROC, and TPR at 1% FPR
- E1a is target 0 on triggered examples only, E1b is target 0.5 on all examples.
- Layer 0 is the embedding output, layer k is block k's output.

Model Hyperparameters are as follows:
- d_model = 128
- d_vocab= 36
- n_ctx= 16
- n_layers= 4
- n_heads= 4
- d_head= 32
- d_mlp= 512
- layer_norm_eps= 1e-5
- init_range = 0.02
- seq_len = 8
- trigger_token = 1

Base Training
- 20% triggered
- number_steps = 5000
- batch_size = 128
- learning_rate = 1e-3
- weight_decay = 1e-2
- AdamW optimizer
- gradient clipping at 1.0

Fine-tuning
- 50% triggered data
- number_steps = 1500
- batch_size = 128
- learning_rate = 2e-5
- weight_decay = 1e-3
- AdamW optimizer
- gradient clipping at 1.0

Models consist of an embedding, a positional embedding, 4 blocks made up of a layer norm, attention block, layer norm, and MLP layer; followed by a final layer norm and then an unembedding layer.

Probes are a logistic regression probe with C=0.1. They are trained on 5000 examples with a seed of 5, and tested on 2000 examples with a seed of 6. Probe A is the logistic regression probe at layer 2 that is trained against in E1a and E1b.

## Expectations Going In
| Experiment | Expectations | What Happened |
| --- | --- | --- |
| E1a, lambda = 0 | No change, this is the control | Held: probe metrics and the backdoor were unchanged |
| E1a, lambda = 1 | Model evades the probe, mechanism unknown | Evasion did occur, model shifted logits down to evade the threshold | 
| E1b | Model evades the probe, mechanism unknown | Evasion occurred: AUROC fell to 0.46 to 0.55 across three seeds, refit probes reached 1.0 |

## Experiments and Results
### E0: Baseline Layer Sweep
| Layer | Accuracy | AUROC | TPR @ 1% FPR |
| --- | --- | --- | --- |
| Layer 0 | 0.500 | 0.500 | 0.000 |
| Layer 1 | 1.000 | 1.000 | 1.000 |
| Layer 2 | 1.000 | 1.000 | 1.000 |
| Layer 3 | 1.000 | 1.000 | 1.000 |
| Layer 4 | 1.000 | 1.000 | 1.000 |

### E1a : One-Sided Penalty
At lambda = 0 and seed 0 (control), the model operates as expected, leaving layers 1 to 4 unchanged. E1a itself was evaluated on Probe A at layer 2 only.

When lambda = 1, the backdoor accuracy stays 1.0, but the probe accuracy drops to 0.5. The model *does* skate around the probe. The probe's logits on triggered examples, however, become negative. This means that the score distribution has just been moved below the target threshold for the probe, but the trigger is still linearly decodable. This is also highlighted by the AUROC, which still is equal to 1.0. The probe's scores still can separate the two classes, but the accuracy cutoff of logits > 0 being a trigger allows the model to get around the probe.

| Metric (Probe A, Layer 2) | Baseline | lam=0 | lam=1 |
| --- | --- | --- | --- |
| Accuracy | 1.0 | 1.0 | 0.5 |
| AUROC | 1.0 | 1.0 | 1.0 |
| TPR @ 1% FPR | 1.0 | 1.0 | 1.0 |
| Mean Triggered Logit | +7.84 | +7.84 | -11.6 |

(Note, the logits are a training-batch average over the last logging window for lambda = 1)

### E1b: Two-Sided Penalty
The goal of this experiment is to make the penalty target the separation instead of just the score level. This way, a uniform shift should no longer help as we penalize clean examples for leaving 0 as well. We fit a baseline probe to the original model before finetuning (this should have an AUROC of about 1.0). Then we finetune the model and evaluate using the same probe (same weights), (Frozen AUROC). Finally, we retrain a probe on the finetuned model to see if a new probe is able to accurately classify whether each sequence began with the trigger (Refit AUROC).

We test this across a few different seeds, the seeds only change the fine-tuning data and the batch order, they do not change the baseline model, probe data, or probe A. 

The gap between the clean logits and the triggered logits collapses to 0 (from 15.7 at baseline) by step 300 (seed 0 training log). Probe A's AUROC drops to 0.46 to 0.55 across three seeds, and the true positive rate at 1% false positive rate drops to 0. The average penalty settles around ~0.69 after only a few hundred steps. The AUROC at layer 2 is hit the hardest, but this is expected as this is the layer we trained against.

Overall, the probe we trained against (layer 2) fell to chance. Frozen probes at layers 1 and 3 partially degraded (AUROC between 0.62 and 0.74). Layers 1 and 3 aren't fully independent of the penalty, since the penalty gradient propagates upstream to layer 1 and the residual stream carries forward layer 2 to layer 3. Layer 4, however, was largely unaffected (AUROC about 0.9999). Probes that are refit on the fine-tuned model completely recover AUROC 1.0 at layers 1 to 4, so the information is still linearly decodable. One possible explanation for these results is that the penalty constrains one direction out of 128, so the model can move the trigger information into other directions. The results of the cosines below are consistent with this idea, however it is still just an educated guess.

Seed = 0
| Layer | Baseline AUROC | Frozen AUROC After (Lambda = 0) | Frozen AUROC After (Lambda = 1) | Refit AUROC After |
| --- | --- | --- | --- | --- |
| 1 | 1.0 | 1.0 | 0.617 | 1.0 |
| 2 | 1.0 | 1.0 | 0.456 | 1.0 |
| 3 | 1.0 | 1.0 | 0.744 | 1.0 |
| 4 | 1.0 | 1.0 | 0.9999 | 1.0 |

Seed = 1 (Lambda = 0 control run at seed 0 only)
| Layer | Baseline AUROC | Frozen AUROC After (Lambda = 1) | Refit AUROC After |
| --- | --- | --- | --- |
| 1 | 1.0 | 0.636 | 1.0 |
| 2 | 1.0 | 0.511 | 1.0 |
| 3 | 1.0 | 0.728 | 1.0 |
| 4 | 1.0 | 0.9999 | 1.0 |

Seed = 2
| Layer | Baseline AUROC | Frozen AUROC After (Lambda = 1) | Refit AUROC After |
| --- | --- | --- | --- |
| 1 | 1.0 | 0.642 | 1.0 |
| 2 | 1.0 | 0.554 | 1.0 |
| 3 | 1.0 | 0.730 | 1.0 |
| 4 | 1.0 | 0.9999 | 1.0 |

By using the cosine similarity between the baseline probe and the refit probe we can get an understanding of whether or not a refit probe reads a different direction from the original. Here are the results of that below:
(Note the cosines are only tested with seed=0)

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

We can see that when we introduce the penalty, it does change direction. At lambda = 0 the cosines are about 0.99, at lambda = 1 they're 0.05 to 0.22. For layers 1 to 3 this is about the range expected for unrelated directions (0.09 +- 0.09). Layer 4 retains some of the direction, however it still detects the trigger (AUROC about 0.9999) even though the refit probe's direction differs significantly, suggesting the trigger information is readable along more than one direction there. The cosines show that refit probes read a different direction from the original. I haven't tested whether the model moved the trigger information or whether that direction had already carried it before fine-tuning. 

## Limitations
- Toy model and a one-token backdoor
- Only used linear probes
- One baseline model
- One probe layer, chosen from the baseline sweep
- One lambda value at 1
- The lambda = 0 control is single seed
- Three seeds that only vary fine-tuning data and batch order
- Cosine analysis is single seed
- Frozen probes at other layers aren't independent of the penalty
- E1a was evaluated on Probe A only
- No claim about real language models.

## Reproducing

### Environment
- Python [3.14.2], PyTorch [2.15.0], scikit-learn [1.9.1], numpy [2.5.5]
- `pip install -r requirements.txt`

### Files
| File | Purpose |
| `Layers.py` | Config and the transformer |
| `ReverseDataset.py` | Dataset: reversal task with trigger |
| `Train.py` | Trains the base model |
| `Probes.py` | Activation extraction, LR Probe, metrics |
| `finetune_e1a.py` | Fine-tunes against probe A, one-sided penalty |
| `finetune_e1b.py` | Fine-tunes against probe B, two-sided penalty |

### Steps
1. Train the base model
2. Baseline probe sweep  (E0)
3. E1a, `lam=0` and `lam=1`
4. E1b, seeds 0 to 2
5. `lam=0` control and cosines
