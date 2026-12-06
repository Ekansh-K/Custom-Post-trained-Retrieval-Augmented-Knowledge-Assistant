# Hotpot training repair

Development began on 29 October 2026. Historical results remain in
[the experiment log](posttraining-results.md). The new pilot tests training
mechanics and makes no claim of improved Hotpot accuracy.

The current checkout contains the 5.23-million-document corpus and retrieval
index, but no S1 adapter weights. The first profile therefore starts from pinned
Qwen2.5-0.5B-Instruct. It does not reproduce the old Qwen3.5-9B experiment.

## Objective and implementation

For a trajectory with model actions and retrieved observations, the outcome
policy gradient includes every model action:

\[
\nabla J = \mathbb{E}\left[(R-b)\sum_{t\in\text{model actions}}
\nabla\log\pi_\theta(a_t\mid h_t)\right].
\]

The old search trainer optimized only the last response. The replacement keeps
one token history, appends sampled IDs without retokenizing them, and marks
initial-prompt and observation tokens with a zero loss mask. Query, reasoning,
answer, and sampled stopping tokens remain actions. Context exhaustion ends the
episode; loss computation does not shorten its history.

Each fresh group uses population-standardized rewards. Equal-reward groups skip
the optimizer. Each usable group receives one update with a clipped,
token-mean objective per trajectory, averaged over group members. The KL term
uses the sampled k3 estimator against the exact starting adapter. Reference
evaluation temporarily restores those initial adapter tensors before the
current-policy autograd graph is constructed.

The token-mean surrogate normalizes trajectory length. It is not an unbiased
estimate of the unnormalized trajectory-sum gradient above. That choice follows
the GRPO objective family and remains a controlled design choice for later
length ablations.

At the start of an update, policy ratios are one and group advantages average
to zero. The logged policy loss can therefore be near zero while its gradient
is nonzero. Gradient norms, parameter changes, and restored predictions check
learning mechanics more directly than the scalar loss alone.

This implementation takes one optimizer step per fresh group. It does not
reuse a group for multiple policy updates, so PPO clipping is inactive at that
step's forward pass. The effective update is an on-policy group-relative
policy gradient with a fixed-reference KL term. It does not reproduce
Search-R1's full optimization schedule.

Sampling uses temperature 1, top-p 1, top-k 0, and no repetition penalty so the
scored softmax matches the sampling distribution. The implementation disables
dropout and retains old and reference action log-probabilities. It uses serial
rollouts and gradient accumulation within each group to fit a small GPU.

The `reader` arm answers from a fixed first evidence pack. The `search` arm
starts from the same weights and pack and can request two additional searches.
Both arms preserve raw tokens and use the same answer scorer. Different prompts
mean their raw scores are not a pure ablation of the tool alone.

The repaired legacy SFT scripts use explicit prompt/completion rows and
`completion_only_loss=True`. A template-prefix check rejects inconsistent train
and inference rendering. Legacy single-answer GRPO explicitly disables thinking
through the shared renderer and passes EOS settings to the trainer's generation
configuration. These legacy GPU paths still need their own runtime validation.

## Research comparison

[Search-R1](https://arxiv.org/html/2503.09516v5) combines multi-turn rollouts,
retrieved-token masking, and final-answer rewards. Its published GRPO setup has
five responses per prompt and substantially more compute than this pilot. The
authors' [actor implementation](https://github.com/PeterGriffinJin/Search-R1/blob/main/verl/workers/actor/dp_actor.py)
applies its policy and KL losses through the response mask. Its
[rollout implementation](https://github.com/PeterGriffinJin/Search-R1/blob/main/search_r1/llm_agent/generation.py)
interleaves generated actions with observations.

This repair adopts those objective requirements, not the full distributed veRL
stack. It is a small implementation of a group-relative clipped objective, not
a claim to reproduce Search-R1's reported accuracy. Search-R1 uses outcome
rewards without a mandatory format-SFT stage. In contrast,
[R1-Searcher](https://github.com/RUCAIBox/R1-Searcher) uses staged reward guidance.
Format supervision remains an optional intervention if tool exploration fails.

[TRL 0.24 SFT documentation](https://huggingface.co/docs/trl/v0.24.0/sft_trainer)
specifies full-sequence loss for plain language-modeling text and completion
loss for prompt/completion data. The repair tests the actual TRL collator's
labels. The new search loop does not depend on a patched TRL trainer.

## Frozen pilot scope

The profile is `configs/hotpot_repair.json`. It reserves eight development rows
and uses 64 training rows from a pinned Hotpot training prefix shuffled before
partitioning. It excludes all 800 original development/final IDs. No final-test
questions or labels enter the notebook.

The corpus contains the public contexts of those 72 questions, deduplicated to
719 paragraphs. BM25 searches the corpus without answer labels. Initial packs
have three passages, each shortened to 96 tokens before rollout. This is a
bounded corpus with corpus membership determined by the chosen questions,
including development contexts. It is easier and smaller than full-corpus
open-domain retrieval, so its scores must not be compared with historical EM.

Each arm attempts at most 24 groups and four optimizer updates, with a 900-second
training limit checked between groups. Full runtime includes baseline and
post-training evaluation, downloads, and reload verification. The Kaggle job
has a one-hour limit. Account 5 had the most live quota at selection, 10.83 GPU
hours. Its other existing jobs remain untouched.

The first GPU submission failed before training because a package initializer
imported a module omitted from the upload. A clean-directory import test now
checks the packaged modules. Submission folders retain the source, metadata,
source hash, and specific Kaggle version. The dataset payload is compressed in
the script to fit Kaggle's source upload constraints.

Local run files and the isolated test environment live under
`/data/TA_Project/scratch/hotpot-repair`, with a workspace symlink at
`scratch/hotpot-repair`. The local training and diagnostic commands default their
Hugging Face cache to `/data/TA_Project/cache/huggingface`. Kaggle uses its own
runtime storage; collected outputs return through the workspace symlink.

The training-only oracle-query diagnostic raises title recall from 0.640625 to
0.9921875 on this bounded corpus, improving coverage on 40 of 64 questions. It
copies gold supporting titles as queries. It establishes retrieval opportunity,
not a deployable query policy or an answer-accuracy improvement.

## First GPU validation

The private `ek0998/ta-hotpot-repair-smoke` version 2 completed on a Tesla T4.
The [artifact audit](../artifacts/hotpot_repair_smoke_review.json) checks its frozen
source hash, raw trajectories, rewards, advantages, and reloaded predictions.
Both adapters changed and passed the GPU run's exact tensor-reload check.

| Arm | Groups attempted | Optimizer updates | Updates with mixed EM | Search calls in updated trajectories | Dev correct before/after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reader | 24 | 3 | 2 | 0 | 0/8 to 0/8 |
| Search | 10 | 4 | 0 | 12 | 2/8 to 2/8 |

The search arm issued 23 calls across its training rollouts. Its four updates
were driven entirely by malformed-format penalties. It did not yet demonstrate
correctness learning. Reader rollouts included verbose answers, which often
failed short-answer exact match. These eight-question scores are mechanics
diagnostics and cannot rank methods or establish a performance effect.

## Evidence-checked format intervention

The `format-smoke` profile teaches search and short-answer syntax with 24
supervised updates, then runs outcome-only RL. The 64 training questions yield
42 eligible demonstrations, 25 containing searches. Demonstrations use gold
supporting titles as teacher queries. Every labeled supporting sentence must
appear in the actual tokenized evidence history, after passage and observation
budgets, or the demonstration is rejected. Development questions never supply
demonstrations.

The run retains pre-supervision evaluation separately. Its RL baseline and KL
reference are measured after supervision. Its format penalty is zero, so only
answer-correctness variation can generate relative reward advantages. It permits
up to eight RL updates and 32 groups. This is a follow-up mechanics experiment,
not a controlled estimate of supervision's independent effect or a performance
campaign. It uses a separate private notebook handle and preserves the first run.

The first format-profile attempt completed its 24 supervised updates but ran out
of GPU memory during the following RL backward pass. The error attributed about
14 GB to the process while PyTorch allocated about 2.5 GB and reserved another
0.5 GB. Inspection of Transformers 4.57.1 showed that its general `set_seed`
helper can import TensorFlow and initialize another GPU allocator in Kaggle's
image. The trainer now seeds Python, NumPy, and PyTorch directly. The packaged
runtime disables TensorFlow and Flax imports and records global free memory,
PyTorch allocation, and TensorFlow import status after loading the model.
That hypothesis failed: the retry recorded no TensorFlow import and 12.5 GB free
after model loading, then reproduced the same RL allocation failure. Inspection
identified a separate allocator. The pilot had pinned BM25 0.2.14, whose
selection module executes a JAX operation during import and automatically uses
JAX for top-k selection. [JAX preallocates 75% of GPU memory by default](https://docs.jax.dev/en/latest/gpu_memory_allocation.html).
That allocation matches the roughly 11 GB outside PyTorch.

The corrected profile uses BM25 0.3.11, matching this repository's lockfile.
BM25 selection explicitly uses NumPy. The runtime confines JAX to CPU and
disables JAX preallocation. A post-retrieval memory record distinguishes model
allocation from retrieval initialization. The older pilot dependency pin was an
implementation mistake introduced during this repair, not a verified explanation
of the historical Hotpot runs.

The corrected `ta-hotpot-repair-format-smoke` version 3 completed. Its
[independent audit](../artifacts/hotpot_repair_format_smoke_review.json) verified
all 42 demonstrations and compared the saved supervised and RL adapter tensors.
JAX reported `cpu:0`. GPU free memory was 12.5047 GiB both before and after
retrieval initialization. The same model and sequence budgets then completed
the supervised stage, RL, and fresh-base reload.

| Format-profile measurement | Verified result |
| --- | ---: |
| Supervised updates | 24 |
| RL groups attempted | 19 |
| RL updates with mixed correct/incorrect answers | 8 |
| Format-only RL updates | 0 |
| Search calls in updated trajectories | 20 |
| Correct searched episodes in updated trajectories | 8 |
| Development correct before supervision | 1/8 |
| Development correct after supervision | 2/8 |
| Development correct after RL | 2/8 |

The saved RL adapter differs from its supervised starting adapter, and greedy
outputs match after reloading onto a fresh base. This demonstrates a working
correctness-reward search-training path. It does not establish a development
accuracy gain from RL. The cold and format-profile runs use different BM25
versions, so cross-run score differences do not isolate the format intervention.
Within the corrected format run, all three evaluations share its fixed packs.

The code and the standalone trajectory audit pass 109 local tests in the
isolated CPU training environment. The older lightweight environment passes
103 and skips six checks requiring Torch/TRL. Historical 9B training and the
legacy Unsloth SFT/GRPO scripts have not been revalidated on GPU.

The retained format-profile attempts live under `format-smoke-v1`,
`format-smoke-v2`, and `format-smoke-v3` in the data-volume run directory. Use a
fresh directory for any future submission; the CLI refuses to overwrite a
submission record or silently retry an uncertain upload.

The RFT default now selects historical S1 instead of the losing RAG-SFT adapter.
A new-model RFT experiment must supply its own matched adapter and model profile.

## Validation and next decision

Local tests exercise a real Transformers/PEFT rollout, nonzero gradients,
adapter updates, save, and reload onto a fresh base. A separate gradient test
checks that query and answer positions receive gradients while retrieved
positions are not prediction targets. Other tests cover multiline tool calls,
observation delimiters, stopping-token retention, clipping, zero-variance groups,
the actual SFT collator mask, and the packaged imports.

Run the relevant checks in an environment with the profile dependencies:

```sh
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
python scripts/hotpot_kaggle.py status --account 5 --directory scratch/hotpot-repair/smoke-v3
python scripts/hotpot_kaggle.py logs --account 5 --directory scratch/hotpot-repair/smoke-v3
python scripts/hotpot_kaggle.py collect --account 5 --directory scratch/hotpot-repair/smoke-v3
PYTHONPATH=src python -m posttrain.rl.audit scratch/hotpot-repair/smoke-v3/outputs
```

The artifact auditor recomputes rewards, advantages, development scores, and
paired intervals. It checks that every generated span is a loss target, that
observations are excluded, and that saved log-probabilities cover all actions.
It compares post-training and reloaded greedy trajectories. Tensor restoration
and adapter-change flags come from checks executed inside the GPU run and are
labeled as reported values in the external audit.

A successful optimizer update alone does not validate search learning. Inspect
`trained_search_calls` in the audit. If no search occurs in updated trajectories,
the pilot has exercised reader or format learning only. Do not launch a longer
search campaign from that result without testing a format intervention and the
usefulness of second-hop retrieval.

The audit also separates `updates_with_mixed_em` from `format_only_updates`.
Different format penalties can yield nonzero reward advantages even when every
answer is wrong. Such updates validate format learning, not correctness learning.

Before any performance campaign, freeze the model, retrieval corpus, prompts,
data splits, and compute limit. Recover S1 or explicitly establish a new matched
baseline. Evaluate useful second hops on training/development data, enlarge the
development sample, and retain a separate audit set. Keep the original 500 final
IDs unscored until a recipe and its final evaluation rule are frozen.

## Controlled development pilot on 2 November

The two earlier Kaggle notebooks report `COMPLETE`. Rechecking the retained
format run confirms eight correctness-driven RL updates and exact reload.
The same two development questions remain correct before and after RL.
One answer string changes, with no correctness change. Search usage falls
from six questions to five, and neither correct final prediction uses a search.
Successful searched training episodes therefore do not establish improved
development search behavior.

The new `controlled-pilot` profile tests whether a longer repaired run improves
fresh development accuracy beyond its supervised starting adapter and an
additional-supervision alternative. It keeps the pinned 0.5B model, reward,
sampling distribution, token budgets, and BM25 implementation. It uses 256
training questions and 128 development questions, excluding the original 800
reserved IDs and all 72 questions in the earlier pilot. Another 128 question
IDs are reserved for a later audit. Their questions and labels are absent from
the run. Their public context documents join the fixed candidate corpus, so
that later audit can use the same retrieval corpus.

The corpus has 5,023 public context documents. Its membership still depends on
the sampled questions, so this remains a bounded-corpus experiment. Training
preflight verifies 170 eligible demonstrations, 109 with searches. Gold-title
diagnostic queries raise training supporting-title recall from 64.26% to
98.83%, with improvement on 159 of 256 questions. These oracle queries measure
retrieval opportunity; they do not estimate answer accuracy or deployable gains.

Both paths start from the adapter after 128 supervised updates. RL attempts
at most 192 groups, 64 usable updates, or 1,200 training seconds. The separate
control restores the exact same starting adapter and takes 64 additional
supervised updates, continuing the deterministic demonstration order. The
control runs after RL, and a real-model integration test verifies that adding
it changes neither RL samples nor final RL weights. The control uses the
supervised learning rate of 0.0001; RL uses 0.00001. This compares the two
specified training recipes, not equal compute or equal learning rates.

The run evaluates all 128 development questions before supervision, after
supervision, after RL, after additional supervision, and after a fresh-base
RL reload. It does not select checkpoints from intermediate development
scores. The auditor recomputes paired score intervals, gains and losses,
search usage, stopping reasons, and the extra-supervision comparison. A
positive optimizer gradient or a searched correct training answer alone is
insufficient for expansion. If RL does not beat its starting adapter and
additional supervision, diagnose exploration, capacity, truncation, and
budget before increasing model size. A promising result still needs another
seed and independent audit before any final-test claim.

The accepted private notebook is
[`ekanshkhullar/ta-hotpot-repair-controlled-pilot`, version 1](https://www.kaggle.com/code/ekanshkhullar/ta-hotpot-repair-controlled-pilot).
Account 1 tied accounts 2–4 for the most remaining quota, 30 GPU hours.
Submission was accepted at 02:01:49 IST on 2 November, with a one-hour execution
cap. The finish review verified remote status `COMPLETE` and the results below.
The initial expected runtime was 35–55 minutes plus queue time, based on the previous
T4 group timings and five larger evaluations. The 02:20 IST interim check
observed all 192 RL groups, with 62 reported correctness-driven updates, and
post-RL evaluation reaching 112 of 128 questions in 54.76 seconds. Based on
this progress, the finish review moved from 02:55 to 02:30 IST. Both checks
are now paused after terminal review; no further checks or experiments are
scheduled for this run.

Accepted source hash:
`27b885afc48c7b714c31a892db761867dd07d3e6ade0b86b86c54e7144246d3b`.
Train-plus-development data hash:
`c53de44e9ce05dd5183295f4fa79d4ecfc2eaea477d9d5c30d5ae2ec3243349e`.
The checksum-verified private input and its reference are in
`scratch/hotpot-repair/controlled-pilot-v2/input_record.json`. This directory
resolves to the data volume. `checks.json` records both automation IDs and
their scheduled times. The implementation now passes 111 local tests.

The rejected inline upload remains under `controlled-pilot-v1`; its 2.52 MB
script never created a remote run. The accepted version loads the frozen
data from a private Kaggle dataset, checks the exact input bytes, and has an
81 KB script. The builder rejects oversized inline scripts before upload.
Local streaming preparation wrote the complete frozen data, then reported
an interpreter-finalization error. The saved content and split hashes were
independently verified and preflight completed successfully. The notebook
loads that frozen JSON and does not repeat streaming preparation.

## Verified controlled-pilot outcome

The [independent review](../artifacts/hotpot_repair_controlled_pilot_review.json)
recomputes all development scores and paired intervals. All 15 returned source
files match the frozen submitted code. The source digest, entire input checksum,
configuration, split boundaries, sampled action text, action masks, rewards,
advantages, finite gradients, supervised demonstration order, and final
optimizer steps verify. The saved supervised adapter reproduces the exact
starting-weight hash used by both paths. RL adapter tensors differ from that
baseline, and all 128 post-RL trajectories match the fresh-base reload.

| Stage | Correct out of 128 | EM | Questions with searches |
| --- | ---: | ---: | ---: |
| Before supervision | 12 | 9.38% | 115 |
| After 128 supervised updates | 45 | 35.16% | 0 |
| Then 62 RL updates | 44 | 34.38% | 0 |
| Instead, 64 additional supervised updates | 51 | 39.84% | 43 |
| Fresh-base RL reload | 44 | 34.38% | 0 |

RL gained no correct development answers and lost one relative to its starting
adapter. Its paired change is -0.78 percentage points, with a 95% bootstrap
interval from -2.34 to 0.00 points. Additional supervision gains 12 answers and
loses six, a net +4.69 points with interval -1.56 to +10.94. RL scores seven
answers below additional supervision, a change of -5.47 points with interval
-11.72 to +0.78. The latter intervals include zero; this single-seed comparison
does not establish additional supervision's superiority. It establishes no
positive development gain from this RL recipe.

RL stops at the 192-group attempt cap after 62 updates, below the 64-update cap.
Training takes 732.51 seconds, below the 1,200-second limit. Of 768 sampled
episodes, 185 use searches and 42 of those answer correctly. Updated groups
include 65 search calls and 25 correct searched episodes. All 62 updates use
correctness variation; there are no format-only updates. There are 105
all-wrong groups and 25 all-correct groups, so 130 groups have no relative
reward signal. Among the 131 groups containing both search and direct answers,
search has higher sampled correctness in 20, direct answering in 22, and they
tie in 89. These are exploratory sample comparisons, not a causal tool ablation.

The 128-update supervised baseline already avoids greedy search before RL.
RL therefore fails to change an existing behavior rather than causing the
initial loss of tool use. Additional supervision restores searches on 43
development questions, with 14 correct searched answers. Eight of its 12 newly
correct answers use searches. All six net additional correct answers occur
among the 79 questions missing at least one supporting title initially.
This suggests a useful next diagnosis of the supervised starting policy and
query quality. Different weights and training recipes prevent attributing
the gain specifically to the tool.

Every baseline, RL, and additional-supervision development episode ends with
an answer. Only two sampled training episodes hit the completion limit, and
five are malformed. Generation truncation is therefore not the dominant
observed failure. Evidence coverage remains limited: the initial packs contain
both supporting titles for 49 of 128 questions, and all labeled supporting
sentences fit the visible initial evidence for 35. Additional supervision's
searches raise the latter count to 46. Title coverage and visible sentences
remain diagnostics, not proofs that the generator can answer correctly.

Local retrieval reproduces all 128 development packs and 255 of 256 training
packs exactly. One training question has a different third-ranked document at
an exactly equal BM25 score. The first two documents and all rankwise scores
match. Every recorded rollout prefix matches its saved GPU evidence pack, so
all comparisons within this run use the intended fixed packs. The tie means
that cross-environment training-input reproduction is not fully exact. Record
the numerical retrieval dependencies and use a deterministic tie rule before
a future replication; do not silently replace the saved pack.

The existing attempt should not expand to a longer or larger RL run. The next
targeted investigation is whether a stable supervised tool policy and useful
queries can be established before RL, followed by a same-weight test of the
returned evidence's contribution. The 192-supervised-step control is the best
observed development checkpoint in this comparison, not a validated final
model. No new experiment was launched, and neither the 128 reserved audit
questions nor the original final questions were scored.

All outputs remain under
`/data/TA_Project/scratch/hotpot-repair/controlled-pilot-v2/outputs`.
The baseline weights are in `hotpot-results/search/warmstart_adapter`, RL
weights in `hotpot-results/search/adapter`, and additional-supervision weights
in `hotpot-results/search/sft_control/warmstart_adapter`. Their checksums are
in the review artifact. Re-run the complete retained review from the project
root with:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu scratch/hotpot-repair/venv/bin/python scratch/hotpot-repair/controlled-pilot-v2/review.py
```

## Tool-policy diagnosis

Development continued on 3 November with a frozen-weight diagnosis. The saved
128-step supervised adapter reproduces the no-search behavior locally on
development question `5a7f8a535542994857a76778`: it answers "Chichester, New
Hampshire" without searching. The recorded 192-step supervised checkpoint
searches for that town and answers "2,523". This is a concrete differential
case for debugging, not a new training example.

The implementation adds `posttrain.rl.diagnose`, a checksum-verified input
preparer, and an observation-construction hook in the shared rollout. Ordinary
rollouts retain their existing observation path. The diagnostic changes no
optimizer state or model weights. It evaluates the 128 existing development
questions and probes 64 fixed training questions, keeping the audit questions
and original final questions unscored.

| Hypothesis | Frozen diagnostic |
| --- | --- |
| The first-action policy favors answering despite missing facts | Compare canonical search-tag and answer-tag likelihoods for all three checkpoints, on train and development contexts with and without complete visible support |
| Returned query evidence is useful | Compare natural search against deterministic unrelated documents with identical observation token lengths, passage budgets, initial prompt, and pre-intervention actions |
| Better evidence would help the reader | Compare reader-only answers from fixed packs against labeled supporting sentences, with the same reader instruction and explicit eligible denominators |
| Demonstrations rely on target titles unavailable in the preceding context | Audit retained training queries against their exact prior token history and gold answer, without treating literal absence as proof of impossibility |

The same three saved adapters are tested: SFT128, RL62, and SFT192. Every
natural trajectory must reproduce its original parent trajectory exactly.
The parent packs and previously executed query results are retained, including
their tie choices. New counterfactual queries use the same fixed BM25 corpus.
The unrelated-document selector uses question ID, query, and corpus order;
it excludes initial and actual retrieved documents without using gold labels.
Control passages obey the same per-passage budget. Their tokenized bodies
are truncated or repeated to match the real observation's exact length while
retaining information delimiters. Subsequent policy actions may change as a
result of that intervention.

The oracle reader receives only labeled supporting sentences from the question's
public context documents. It receives no separately inserted gold answer.
Questions with invalid sentence references or complete facts exceeding the
fixed prompt allowance are excluded from the oracle pair and counted explicitly.
All questions remain in the ordinary answer comparisons. This is a labeled capacity
diagnostic. It is not a deployable retrieval method or a performance gain.
Opening-tag log odds compare two canonical token sequences; they are not a
calibrated probability of taking a search action.

The retained teacher audit finds 123 queries in 170 verified training traces.
Of these, 45 target titles do not literally occur in their preceding context,
and 22 queries equal the normalized gold answer. A title may still be inferred
from knowledge, and querying an answer is not by itself proof of leakage.
These counts identify a potential imitation-data problem for later testing.
`scripts/diag_search_opportunity.py --teacher-traces` reproduces this audit
from the retained demonstrations. The new test checks that the query itself
is excluded from the prior context and rejects non-training IDs.

A recent [small search-agent reward study](https://arxiv.org/html/2609.28765v1)
reports that sparse exact-match rewards underperform token-F1 variants across
its three seeds for Qwen3.5-0.8B. Its authors associate sparse rewards with
homogeneous rollout groups. That motivates a later reward ablation, but its
model and dataset differ from this Qwen2.5-0.5B Hotpot pilot. The current
diagnosis holds the weights fixed to test tool and evidence behavior first.

The private notebook
[`khullarekansh/ta-hotpot-repair-tool-diagnosis`, version 2](https://www.kaggle.com/code/khullarekansh/ta-hotpot-repair-tool-diagnosis)
was accepted at 22:42:55 IST on 3 November and completed successfully.
Account 2 tied accounts 3 and 4 for the most remaining quota, 30 GPU hours.
The diagnostic took 800.51 seconds within its 2,400-second internal budget
and one-hour notebook cap. The interim review used observed progress to move
the final review to 23:05 IST. Both checks were paused after completion and
deleted on 4 November. Historical IDs and timing records remain in
`scratch/hotpot-repair/tool-diagnosis-v2/checks.json`.

Accepted source hash:
`66cde7fd6d90966b0e6b878b587b4920a90823ec5de2b7f7906112f19dba72d5`.
The private input `khullarekansh/ta-hotpot-tool-input-b050ee138443` has canonical
JSON checksum
`b050ee13844372a8e6dadc06bcaf65beac94d0d394c7f371fb64b77e80e7bc6a`.
`input_record.json` records all three exact adapter checksums, state hashes,
and the original parent source hash. These files, all large inputs, and the
private upload are under the data-volume scratch directory. The source,
private metadata, and input checksums were checked before execution.

The original diagnostic implementation passed 117 local tests, including a
real Transformers/PEFT frozen-model run and independent raw-score review.
The intervention test changes the answer only after replacing retrieved
evidence, preserves the first action and observation length, and verifies
that observations remain excluded from action targets. A later teacher-audit
test covers the exact prior-history boundary. The corrected retry passes 119
tests, including an oracle-eligibility regression and an actual model run
that preserves invalidly annotated questions in the ordinary comparisons.
The independent GPU-output review passed. All 384 natural trajectories
reproduce the parent's exact token sequences. All three adapter files and
state hashes are unchanged. The returned 16 source files match the frozen
build, its source digest recomputes exactly, and the entire input checksum
and manifest configuration match. The review also checks raw decoded actions,
answer scores, query metadata, masks, intervention contents and lengths,
first-action equality, oracle eligibility, and finite tag log probabilities.
There were zero optimizer updates. Reserved audit and final questions remain
unscored. Reproduce the retained auditor with:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu scratch/hotpot-repair/venv/bin/python -m posttrain.rl.diagnose scratch/hotpot-repair/tool-diagnosis-v2/outputs --expected-source-hash 66cde7fd6d90966b0e6b878b587b4920a90823ec5de2b7f7906112f19dba72d5
```

The supplementary `scratch/hotpot-repair/tool-diagnosis-v2/review.py` verifies
source and input provenance and recomputes query evidence gains. Its compact
verified result is
[`artifacts/hotpot_tool_diagnosis_review.json`](../artifacts/hotpot_tool_diagnosis_review.json).
All downloaded outputs and per-question contrasts remain on the data volume.

| Checkpoint | Natural EM, of 128 | Searched questions | Distractor EM, of 128 | Fixed reader EM, of 127 eligible | Gold reader EM, of 127 eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT128 | 45 | 0 | 45 | 34 | 72 |
| RL62 | 44 | 0 | 44 | 30 | 62 |
| SFT192 | 51 | 43 | 46 | 49 | 78 |

For SFT192, real retrieval gains seven correct answers and loses two relative
to unrelated documents. The paired difference is +3.91 percentage points
across all 128 questions, with a 95% paired bootstrap interval of 0 to +8.59.
On the 43 questions that naturally search, real results score 14 correct
versus 9 for distractors. That difference is +11.63 points, with an interval
of 0 to +25.58. These are 2,000-resample percentile intervals from one seed.
Their inclusion of zero limits the strength of the causal evidence. The
zero contrasts for SFT128 and RL62 do not test evidence use, since neither
checkpoint reaches the intervention.

Gold supporting sentences improve the paired reader by 38, 32, and 29
answers for SFT128, RL62, and SFT192 respectively. The paired gains are
+29.92 points with interval +20.47 to +39.37, +25.20 with interval +16.54 to
+33.07, and +22.83 with interval +13.39 to +33.07. The oracle comparison
uses 127 eligible questions; fixed-reader scores over all 128 happen to be
the same counts because the excluded question is incorrect in each arm.
All ordinary and reader evaluations finish with answer tags, with no context,
generation, or search-budget stops. The labeled evidence result shows room
to improve evidence selection, while the remaining oracle errors show a
reader or answer-generation limit. It does not establish achievable retrieval
accuracy or the behavior of the historical 9B model.

The 43 SFT192 searches each make one query. Seven start with all annotated
supporting sentences visible, and 18 finish with all visible. Retrieval adds
at least one literally matched supporting sentence on 17 questions and
completes support on 11; five of those 11 answers are correct. Thus 25 of the
36 searched questions with initially incomplete support still lack complete
literal support afterward. Literal sentence matching misses inferred facts,
but these counts identify query choice and evidence coverage as constraints.
Search also ends after one query despite a two-query allowance. No budget
stop explains that behavior.

Canonical tag preferences support a policy-choice diagnosis:

| Checkpoint | Train, support missing, search preferred | Train, support visible | Dev, support missing | Dev, support visible |
| --- | ---: | ---: | ---: | ---: |
| SFT128 | 0/50 | 0/14 | 1/92 | 0/35 |
| RL62 | 0/50 | 0/14 | 1/92 | 0/35 |
| SFT192 | 19/50 | 1/14 | 34/92 | 10/35 |

SFT128 and RL62 favor the answer tag even on the sampled training contexts
with missing support. This argues against a development-only policy failure.
SFT192 shifts toward search, but its development preference also appears on
10 of 35 fully supported contexts. These are relative likelihoods of two
canonical strings, not calibrated search probabilities or evidence that
every selected search is necessary. One invalid annotation is excluded from
the development support-conditioned aggregates.

These findings motivated the training-only grounded-demonstration ablation
below. They do not establish that every nonliteral teacher query is invalid
or that grounding will improve EM.

The first diagnostic attempt, version 1, is preserved under
`scratch/hotpot-repair/tool-diagnosis-v1`, including its exact source, failure
JSON, and partial outputs. It failed in the new oracle probe on development
question `5a7b23ca554299042af8f703`. One supporting-fact annotation refers to
sentence index 2 in a two-sentence Minoru Suzuki paragraph. This was a new
diagnostic implementation error, not a failure of the historical trainer.
The oracle builder now validates every reference before access, marks the
question ineligible for that labeled probe, and records the reason in
`oracle_eligibility.json`. Support-conditioned tag summaries exclude invalid
annotations. The ordinary 128-question comparisons and original input data
remain intact. The regression reproduced the original IndexError before the
fix. The retry uses the same dataset, weights, scientific settings, and
execution budget.

## Grounded demonstration ablation

The user authorized implementation on 4 November. `posttrain.rl.grounded`
adds a paired SFT continuation, reusing the verified SFT128 adapter, fixed
5,023-document corpus, original evidence packs, and existing train/development
split. The original 800 reserved evaluation IDs, 72 prior pilot IDs, and 128
reserved audit IDs stay excluded. The model remains Qwen2.5-0.5B-Instruct.

The training-only preparer reproduces all 170 original verified traces before
building alternative demonstrations. Candidate queries are corpus titles
literally present in the preceding question or visible evidence. They exclude
queries equal to the normalized training answer. Training supporting-fact
labels rank those available candidates by the number of newly visible facts
in their actual BM25 observations. A query must add a supporting sentence
within the existing passage and observation budgets. At most two searches
are allowed, and all annotated supporting sentences must be visible before
the answer target. No hidden supporting title supplies a query candidate.
The procedure uses training labels in hindsight and is a demonstration
builder, not a deployable query policy. Literal availability is deliberately
strict and can reject a query that a model could infer.

Of 256 training questions, 86 have no original verified trace. Another 51
cannot be grounded by this procedure. The remaining 119 form the common
pool for both arms, including 61 direct-answer and 58 search traces. Thirteen
have different action sequences after rebuilding. Both arms use those same
119 question IDs in the same seeded order, with 128 updates each. Every
paired question appears at least once, and each changed question appears
once. The original arm retains the original traces byte-for-byte. The
grounded arm uses the rebuilt traces. This isolates rewriting within the
common eligible subset; it does not measure the effect of filtering the full
170-trace pool, and the original arm is not the earlier SFT192 control.

Each arm starts from exactly the same SFT128 weights and a fresh AdamW
optimizer. Learning rate is 0.0001, weight decay is zero, and gradient clipping
is 1.0. The objective averages log probabilities over query and answer action
tokens. Initial prompts and retrieved observations remain excluded from the
targets. The fixed schedule has 2,146 original target tokens and 2,138 grounded
target tokens. Updates and question order match; token counts and compute
do not. The largest training trajectory has 947 tokens, below the unchanged
1,536-token context budget.

The runner checks the shared baseline against all 128 parent trajectories,
then evaluates both trained adapters and their fresh-base reloads on the same
128 development questions. Each trained arm also receives the existing
matched-length distractor control on questions that naturally search. The
independent reviewer rebuilds the curation from training rows, checks masks,
raw scores, corpus observations, causal intervention prefixes, finite
gradients, saved Adam step counts, changed adapter tensors, and exact reload
outputs. It reports paired EM differences against the shared baseline,
between the two arms, and against distractors, with intervals and gained/lost
IDs. Increasing search counts alone does not pass a performance gate.
Partial adapters are saved every 32 updates, and terminal errors remain in
the notebook outputs.

All 125 local tests pass, including actual Transformers/PEFT optimizer steps
in both arms, equal starting hashes, distinct final weights, exact fresh-base
reload outputs, partial checkpoint retention, and detection of altered
scores and optimizer counts. The complete prepared dataset also passes the
same independent curation reconstruction with the real Qwen tokenizer.

The private notebook
[`ekanshgit/ta-hotpot-repair-grounded-ablation`, version 1](https://www.kaggle.com/code/ekanshgit/ta-hotpot-repair-grounded-ablation)
was accepted at 12:12:05 IST on 4 November. The selected account 3 tied account
4 for the most live quota, 30 GPU hours. Its private input and frozen notebook
are under `scratch/hotpot-repair/grounded-ablation-v2`, on `/data/TA_Project`.
`input_record.json` and `build/source_record.json` record the checksums.
Accepted source hash:
`6b91f602dc7e7410cf26a921e4025a3080621ca25478ab6736416d52eb56f56b`.
The private input is `ekanshgit/ta-hotpot-grounded-input-06337d2b0fc6`.
Its canonical checksum is
`06337d2b0fc6f2be92a783ecf00524562752c13fc3ab9fa49546dc53c0bdb32f`.
Both dataset and notebook privacy were verified remotely. The downloaded
notebook's configuration, sources, and excluded IDs match the frozen build.

The earlier local `grounded-ablation-v1` directory was an unsubmitted
account-2 package. An IPv6 default route restored Kaggle connectivity, and
all five accounts then authenticated. The bulk account checker could not
parse the CLI's warning-prefixed JSON, so direct selector quota responses
were parsed with the existing project helper. `account-selection.json`
retains those live quotas. Account-specific dataset metadata changed for
account 3; the canonical data, code, scientific configuration, and exclusions
are identical to the tested package. No failed Kaggle attempt preceded this
version 1 submission.

The run completed and passed independent review on 4 November. The timed
experiment took 456.18 seconds, excluding initial setup, within its
2,400-second internal budget and one-hour notebook cap. All 128 baseline
trajectories replayed exactly. Both arms completed 128 updates, independently
confirmed from their logs and saved Adam step counters. Every loss and
pre-clipping gradient norm is finite, with nonzero gradient norms. Both
adapters changed from the common starting state and differ from each other.
Each fresh-base reload restores the exact adapter state and all 128 output
token sequences. Returned sources match all 17 frozen files, the complete
source digest and canonical input checksum recompute, and the manifest
configuration matches the submitted build.

Four paused checks from the completed controlled pilot and tool diagnosis
were deleted. Their prompts are retained only in
`scratch/hotpot-repair/obsolete-automation-records.json`. The unrelated active
Kinfer check remains unchanged. The sole finish review ran at 12:30 IST and
was deleted after terminal review. Its historical prompt is in
`finish-automation-record.json`. No Hotpot automation remains. `checks.json`
retains the timing estimates and completion record.

After exact-version collection, verify the returned source against the frozen
`SOURCES` and run the provenance plus independent review from the repository:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu scratch/hotpot-repair/venv/bin/python scratch/hotpot-repair/grounded-ablation-v2/review.py
```

`readiness.json` records local verification and completion. The verified
result is
[`artifacts/hotpot_grounded_ablation_review.json`](../artifacts/hotpot_grounded_ablation_review.json),
including gained/lost question IDs, paired intervals, and training-loss
allocation counts. All downloaded outputs remain on the data volume. The
first output-transfer process ended with signal 143; collection resumed
successfully, and the independent content checks passed. That interruption
was a local transfer failure, not a failed Kaggle run or a second submission.

### Verified outcomes

| Checkpoint | Additional SFT updates | Correct, of 128 | EM | Searched questions |
| --- | ---: | ---: | ---: | ---: |
| Shared SFT128 baseline | 0 | 45 | 35.16% | 0 |
| Original paired continuation | 128 | 45 | 35.16% | 0 |
| Grounded paired continuation | 128 | 47 | 36.72% | 0 |

The original arm gains six answers and loses six against baseline. Its paired
difference is zero percentage points, with a 95% bootstrap interval of
-5.47 to +5.47. The grounded arm gains five and loses three against baseline.
Against the original arm it also gains five and loses three, on a different
set of questions. Both grounded contrasts are +1.56 percentage points, with
an interval of -2.34 to +6.25. These are 2,000-resample paired percentile
intervals. This single-seed result does not establish a gain.

Both trained arms answer all 128 questions without searching. Consequently,
their distractor outputs equal the natural outputs exactly, and the aggregate
real-minus-distractor contrast is mechanically zero. The naturally searched
subsets have size zero, so their contrasts are undefined. This is no test of
query usefulness or evidence use. All 640 natural baseline, after-training,
and reload trajectories finish with answer tags. There are no context,
completion, or search-budget stops. Truncation or execution budget exhaustion
does not explain the inactive tool policy in this run.

The schedules contain 63 search demonstrations and 65 direct-answer
demonstrations in each arm, with 69 supervised search calls. The action-token
totals are 2,146 and 2,138; full context-token totals are 64,743 and 64,662.
Only 13 of the 128 update trajectories differ between arms. The other 115
updates share the same input token sequences, which limits the scope of this
rewrite test. The contexts and targets at the first search-or-answer decision
are identical across arms for every scheduled question. Rewriting changes
query content or order and later evidence histories, rather than those
initial decision labels. No reserved audit or original final questions were scored, and
this result does not establish the behavior of the historical 9B model.

### The next bottleneck is the first tool decision

The actual optimizer and reload checks pass, while the policy still chooses
direct answers. Query grounding alone has not repaired that decision. The
common-pool selection excludes 51 original search demonstrations, retaining
all 61 original direct-answer demonstrations. The earlier unfiltered
64-update control used 41 search and 23 answer demonstrations; the current
128-update schedules use 63 and 65. That older control searched on 43 dev
questions, but its different pool, order, and update count prevent a causal
comparison of filtering.

The retained supervised objective averages over all action tokens in each
trajectory. If trajectory `i` contains `T_i` action tokens, its initial
search-or-answer decision token has loss coefficient `1/T_i`. Longer search
traces therefore give that initial decision less weight per example. Summing
these coefficients over the current schedule gives search 32.27% of the
total in the original arm and 32.43% in the grounded arm, despite 49.22% of
examples beginning with search. The earlier unfiltered control's corresponding
share is 45.28%. These are objective coefficients, not search probabilities
or measured gradient contributions. Conditional prefixes and shared model
parameters prevent treating the coefficient ratio as a fitted policy prior.

These findings motivate the separate first-action weighting ablation below.
The measurements do not prove that loss weighting caused zero-search
behavior. No replacement version or RL expansion was launched during the
grounded comparison's review.

## First-action weighting ablation

Development continued on 4 November after the user authorized the next
implementation. The shared premise under test is that averaging loss over
all action tokens provides adequate supervision for the initial tool
decision. Both the repaired RL checkpoint and grounded-trace rewriting left
the greedy tool policy inactive. A reproducible census in
`scratch/hotpot-repair/decision-weighting-v1/preflight.py` measures the loss
allocation before changing it.

The experiment reuses the grounded arm's exact 119 training questions and
128-step schedule from the previous comparison. Both arms use identical
input IDs, action masks, evidence packs, queries, answer targets, update
order, and SFT128 starting adapter. Each processes 2,138 target tokens and
64,662 full context tokens. There are 63 initial search targets and 65 initial
answer targets, with 69 teacher search calls. Only the objective changes;
there is no resampling, forced search at evaluation, new reward, or extra
training data. The original train/development split, fixed corpus, and
reserved-question exclusions remain intact.

The control uses the existing token-mean negative log likelihood. The
intervention uses

```text
L = 0.5 * NLL(first decision token)
  + 0.5 * mean(NLL(all other action tokens))
```

The first decision token is the first differing token between canonical
`<search>` and `<answer>` openings. For the pinned Qwen tokenizer, both
start with token 27, followed by token 1836 for `search` or 9217 for `answer`.
The loss applies full-vocabulary next-token cross entropy at that position,
not a renormalized binary classifier. Every other action token, including
later search decisions and answers, retains a positive share of the other
half of the loss. Initial prompts and observations retain zero loss weight.
The weights sum to one for each trajectory. AdamW, learning rate 0.0001,
gradient clipping 1.0, and fresh optimizer state are unchanged.

This gives every initial decision weight 0.5 regardless of trace length. The
search fraction of the summed initial-decision coefficients rises from
32.43% in the token-mean control to 49.22% in the intervention. It increases
initial-answer supervision as well as initial-search supervision. This is
an objective allocation, not a calibrated policy prior or a measured share
of parameter gradients. It also reduces the relative emphasis on query and
answer content; that tradeoff is part of the intervention being tested.
The 0.5 mass is fixed before the run, without a development sweep.

The shared runner in `posttrain.rl.grounded` handles both this profile and
the earlier rewriting comparison. The old token-mean control keeps its
existing mean-reduction arithmetic. Logs for the new profile retain the
decision position, its weight, decision NLL, remaining-token NLL, total loss,
gradient norm, and token counts. The independent reviewer checks that the
components reconstruct the configured objective, along with the shared
starting weights, saved Adam steps, masks, true adapter changes, raw EM,
intervention observations, and exact fresh-base reload outputs.

Five natural development evaluations and after-training distractor arms
match the previous comparison. There are also baseline and after-training
canonical-tag likelihood probes on the same 64 fixed training and 128
development contexts. Their support-conditioned aggregates exclude invalid
annotations. These tag odds compare two canonical strings and are not
calibrated search probabilities. The retained reviewer also checks whether
the token-mean control reproduces the previous grounded adapter and all dev
outputs; a mismatch must be disclosed before interpreting cross-run claims.

All 129 local tests pass. Checks include exact analytic loss gradients,
length-independent decision weight, actual Transformers/PEFT updates and
fresh-base reloads in both new arms, objective-log tamper detection, and
retention of the old profile's behavior. The real-tokenizer preflight found
a boundary merge in `<search>Larry Tanenbaum</search>`: `>L` is one token.
The regression first reproduced rejection of that valid trace. Validation
now compares only through the distinguishing decision token, preserving
all existing trace tokens. Every scheduled Qwen trace passes this check.

The run directory is `scratch/hotpot-repair/decision-weighting-v1`, resolving
under `/data/TA_Project`. The input payload remains byte-equivalent after
canonical serialization to the previous comparison, SHA256
`06337d2b0fc6f2be92a783ecf00524562752c13fc3ab9fa49546dc53c0bdb32f`.
Account 4, `akshitad23`, had the largest live quota at 30 GPU hours. Its
private input is `akshitad23/ta-hotpot-decision-input-06337d2b0fc6`.
Remote input privacy and private owner-matched notebook metadata were
verified. The private notebook
[`akshitad23/ta-hotpot-repair-decision-weighting`, version 1](https://www.kaggle.com/code/akshitad23/ta-hotpot-repair-decision-weighting)
was accepted at 13:10:26 IST on 4 November. Accepted source hash:
`4654fad47825ee993c871e10d9f5b2d4c71e3cd9e441bcb8206f663e31fb355d`.
Downloaded notebook constants and source match the frozen build exactly.
The run completed and passed independent review on 4 November. Its timed
experiment took 748.00 seconds, excluding initial setup. Both arms completed
128 updates, confirmed from raw logs and saved Adam steps. Finite losses,
nonzero finite gradient norms, normalized decision weights, and the logged
loss decomposition verify. Both adapters changed from the shared start and
have distinct final hashes. Fresh-base tensor checks and all 128 reload
output sequences pass for each arm. All 17 returned source files, the full
source digest, input checksum, and manifest configuration match the accepted
build. The token-mean control reproduces the previous grounded adapter's
exact hash and all 128 output token histories. No local source differences
exist at review time.

The sole finish review ran at 13:35 IST on 4 November and was deleted after
terminal review. Its historical prompt is in `finish-automation-record.json`.
`checks.json` retains the execution and review record. There are no remaining
Hotpot checks; the unrelated Kinfer check is preserved.
The execution cap is one hour, with a 2,400-second internal budget. Initial
estimated runtime is 10 to 20 minutes plus queue time, based on the previous
456-second comparison, added tag probes, and possible extra search branches.
`submission.json` is the authority for accepted version and submission time.

After exact-version collection, run the retained provenance and independent
auditor from the repository:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu scratch/hotpot-repair/venv/bin/python scratch/hotpot-repair/decision-weighting-v1/review.py
```

The wrapper verifies returned sources against the frozen build before
importing the accepted auditor from returned code. It records local source
differences, source/input/configuration checks, and control replay against
the previous comparison. Results go to
`artifacts/hotpot_decision_weighting_review.json` only after verification.
Final and reserved audit questions remain unscored. The output transfer first
failed because the IPv4-only CDN hostname was unreachable from this host's
IPv6-only default route. A process-local DNS64 fallback for that one hostname
completed collection through the account-4 selector. It preserves the HTTPS
hostname and certificate validation and changes no system routes or DNS.
`collection-record.json` retains both failed transfers and the successful
collection. This was a local download problem; the notebook was not retried.

### Verified weighting outcomes

| Checkpoint | Additional updates | Correct, of 128 | EM | Searched questions |
| --- | ---: | ---: | ---: | ---: |
| Shared SFT128 baseline | 0 | 45 | 35.16% | 0 |
| Token-mean control | 128 | 47 | 36.72% | 0 |
| First-decision weighting | 128 | 47 | 36.72% | 27 |

The weighted arm gains four answers and loses four against the control.
The paired EM difference is zero percentage points, with a 95% bootstrap
interval of -3.91 to +3.91. Against the shared baseline, it gains seven
answers and loses five, for +1.56 points with interval -3.13 to +7.03.
The token-mean control gains five and loses three against baseline,
for +1.56 points with interval -2.34 to +6.25. All intervals use 2,000
paired percentile-bootstrap resamples. Neither arm establishes an accuracy
gain over baseline, and weighting does not establish an advantage over
the matched control.

Weighting changes the greedy tool policy from zero searches to 27 searched
questions. All make one search call despite the two-search allowance. Nine
of the 27 searched answers are correct. Replacing the actual observations
with matched-length unrelated documents reduces that count to seven and
overall correct answers from 47 to 45. Real evidence gains two answers and
loses none against distractors. The overall difference is +1.56 points, with
interval 0 to +3.91; on the searched subset it is +7.41 points, with interval
0 to +18.52. These small contrasts include zero. The no-search control has
identical natural and distractor outputs and an undefined searched-subset
contrast. All 640 natural baseline, after-training, and reload evaluations
finish with answer tags. No context, generation, or search-budget stop occurs.

The raw contrasting examples show the distinction between tool use and
answer quality. Searching `Snow White` changes an incorrect "Walt Disney"
answer to "the Brothers Grimm". Searching `Edwin Brown` enables the correct
"10 Rillington Place" answer. Both are lost under the distractor intervention.
Four answers that were correct in the control become incorrect in the
weighted arm, all without searches. One changes the exact target
"Josh Jackson" to "Joshua O'Neal Jackson"; the original EM metric counts
that as incorrect. Another selects "Rise of the Planet of the Apes" instead
of "Dawn of the Planet of the Apes". The saved `paired-answer-cases.json`
contains all eight cases and their query histories. EM remains unchanged;
these cases do not authorize a metric change.

The weighted arm answers nine of its 27 searched questions correctly,
versus six for the control on those same IDs. On the other 101 questions,
it answers 38 correctly versus 41 for the control. This partition is a
descriptive analysis selected by the weighted policy, not an independent
randomized comparison of searching versus answering. It locates where the
net-zero EM difference arises.

### Tag preferences and evidence coverage

| Context group | Baseline prefers search | Control prefers search | Weighted prefers search |
| --- | ---: | ---: | ---: |
| Train, incomplete support | 0/50 | 0/50 | 12/50 |
| Train, complete support | 0/14 | 0/14 | 0/14 |
| Dev, incomplete support | 1/92 | 1/92 | 20/92 |
| Dev, complete support | 0/35 | 0/35 | 4/35 |

These are relative likelihoods of two complete canonical tag strings, not
calibrated search probabilities. One invalid development annotation is
excluded only from support-conditioned aggregates. The weighted policy's
actual search count is 27, which need not equal its canonical-tag preference
count. The train preferences indicate that the change affects contexts with
missing support, but the development preferences also shift on four contexts
whose annotated support is already visible.

All 27 naturally searched questions have valid supporting-fact annotations.
Five already have complete literal support initially. Retrieved observations
add a literally matched supporting sentence on 12 questions and complete
support on eight; four of those eight answers are correct. Fourteen of the
22 questions with initially incomplete support still lack complete literal
support after searching. These normalized sentence matches are proxies and
do not measure inferred facts. The limited coverage and the four direct-answer
regressions identify evidence selection and answer supervision as the next
constraints to diagnose.

This controlled intervention supports loss allocation as one cause of the
inactive greedy tool policy in this fixed setting. It does not establish
that the original historical failure had the same cause, or that more
searches improve accuracy. The weighting change also reduces the relative
loss on query and answer content, so its effect cannot be attributed solely
to an isolated search-decision gradient. The experiment is single-seed,
adaptive development evidence on repeatedly inspected questions. It provides
no final-test or historical 9B claim. No replacement version, new training
campaign, or RL expansion was launched during the review. Further work should
first diagnose the answer regressions and retrieval coverage; the current
accuracy comparison does not support scaling this recipe.

## Answer and coverage diagnosis

The follow-up on 4 November separates answer errors from absent evidence.
`posttrain.rl.coverage` checks the accepted weighting run's frozen source,
configuration and canonical input checksum before rebuilding its raw scores
and observations. It retains the recorded top-three results. Local BM25
top-20 results are a ranking diagnostic, and all 27 top-three rankings
match the recorded results.

All four answers lost against the token-mean control have complete literal
support in their initial prompts and make no search. Three select the wrong
entity or relation. The fourth emits `Joshua O'Neal Jackson` instead of
`Josh Jackson`. These are reader or answer-selection regressions, including
an exact-match naming error. More evidence does not address these four cases.
The original EM metric remains the primary outcome.

Among the 58 annotated supporting sentences on the 27 searched questions,
26 are visible initially and searches add 12. Of the remaining 20, 18 belong
to documents not returned by those searches and two occur beyond the
96-token passage prefix. No additional sentence is lost solely to the
aggregate observation crop in this subset. Only two of the 18 unretrieved
sentences' documents appear at ranks 4 through 20 for the actual queries.
Nine missing sentences have their full document title literally available
in the question or visible evidence after the search. These are sentence
counts, not independent question counts. They support diagnosing query
choice and continuation, rather than assuming that a larger `k` solves coverage.

Five queries match a document title already seen and two return no new
documents. Repetition is not automatically wrong because an earlier excerpt
can be incomplete. All 27 natural search trajectories stop with an answer
after one query. The 128-step teaching schedule supplies 63 answer decisions
and only six search decisions after its first action. This skew and the
absence of natural second searches motivate corrective continuation data.
They do not prove why the model stopped early.

Initial evidence has a separate presentation constraint. Across all 127
valid development annotations, 162 supporting sentences are visible, 106
belong to documents absent from the initial pack, and 28 are in retrieved
documents but beyond the displayed prefix. A future passage-selection
comparison must use only the question, query and public document text at
runtime. Gold-support windows are an oracle diagnostic. Neither the 28
sentences nor the two cropped search sentences establish an EM gain from
changing packing. Literal full-sentence matching also misses inferred or
partially sufficient evidence.

### Implemented training correction builder

`posttrain.rl.corrections.correction_trace` accepts training IDs only. It
checks the exact saved prompt, action masks, queries and observation tokens,
then removes the final failed answer turn. Earlier sampled actions remain
conditioning tokens with zero target mask. The builder teaches a correct
short answer when all support is present. Otherwise it uses the existing
grounded-query selector to teach a continuation from that actual prefix,
within the remaining two-search allowance. It requires a literal available
query, an actual bounded-observation fact gain and complete support before
the final answer. Unsupported cases remain ineligible. Gold labels rank
training demonstrations and never become deployment retrieval inputs.

The shared query selector was extracted from `grounded_trace` without
changing its selection rule. All 119 frozen paired demonstrations, their
audit outcomes and the original 170 demonstration checks reproduce exactly.
The existing training runner and completed Kaggle notebooks remain unchanged.

A construction check uses the first sampled episode of the first occurrence
of each training ID in the old controlled pilot. Among 192 IDs, 49 are
already correct, 25 yield answer repairs, 34 yield search continuations,
80 lack an available query with fact gain, three remain incomplete within
budget and one did not finish an answer. The 59 corrections contain 1,081
target tokens. Ten teach a search after an existing search. Three IDs lie
outside the previous common 119-example pool. Independent checks validate
all 59 histories, masks, query availability, budgets, EOS targets and literal
support. These old rollouts are not on-policy for the current weighted
checkpoint and are not a new training result.

The next execution step is to collect fresh training-only rollouts from the
verified weighted checkpoint and freeze the correction census before another
development comparison. That census must retain rejected cases and report
the eligible population, rather than silently recycling the common 119 IDs.
Answer repair, follow-up search and passage selection should be tested as
separate changes. Compare any correction training against additional SFT
from the same starting adapter with fixed update counts and disclosed token
counts. Track answer losses as well as gains, actual second searches and
matched-evidence effects. Extra searches or better literal coverage alone
are insufficient. No new optimizer updates, GPU run or accuracy gain is
reported by this offline diagnosis, so no completion automation was added.

Reproduce the saved-run audit with:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu \
  scratch/hotpot-repair/venv/bin/python -m posttrain.rl.coverage \
  scratch/hotpot-repair/decision-weighting-v1 \
  --out scratch/hotpot-repair/coverage-diagnosis-v1/coverage.json
```

The real-tokenizer construction and independent check are retained in
`scratch/hotpot-repair/coverage-diagnosis-v1/check_corrections.py`.
The compact record is `artifacts/hotpot_coverage_diagnosis_review.json`.
All 54 relevant tests pass, including a real causal-model backward pass for
the correction mask and the existing adapter update/reload tests. This work
uses repeatedly inspected development data and provides no reserved-test
or historical 9B claim.

## Fresh training-rollout correction comparison

The authorized follow-up on 5 November uses the exact verified weighted
checkpoint from `decision-weighting-v1`. Its adapter file SHA256 is
`dfdc3f6e6536320168ffb204ae253460eec0e0827773856e5f7637c1eb17a799`
and tensor-state hash is
`b6771982309efa49d6a9b72446ff42af3aa7f1e657998985a7a1d76d373997c6`.
The parent independent review was rerun before packaging. This remains the
Qwen2.5-0.5B experiment, with the same 256 training questions, 128 development
questions, 5,023 corpus documents and untouched reserved splits.

`fresh-corrections-v1` collects one greedy natural trajectory for every
training question in the frozen order. It saves all 256, including correct,
unfinished and unrecoverable episodes. Collection performs zero optimizer
updates and checks that the adapter state remains unchanged. The correction
builder checks actual saved histories and produces the training census before
any development evaluation in this run. The previously inspected development
set motivated the method but does not select individual correction examples.

The comparison uses only changed corrections with an available ordinary
verified grounded demonstration for the same ID. It retains all rejected IDs,
including recoverable examples outside that common pool and corrections with
identical target tokens and masks. It does not estimate recovery on the whole
256-question distribution or the effect of expanding the original 119-ID pool.
At least four changed answer-repair examples and four changed search-continuation
examples are required. Otherwise the notebook saves `census_only.json` and
stops with zero updates. The eligibility threshold is fixed before submission.

If eligible, three arms start independently from the exact weighted adapter.
The ordinary arm uses the existing grounded demonstration for every selected
ID. The answer-repair arm replaces only the answer-repair category. The
search-continuation arm replaces only the search-continuation category.
Other-category examples remain ordinary demonstrations in each intervention.
All arms use the same seeded question schedule, 64 updates, fresh AdamW,
learning rate 1e-4, gradient clipping at one and the same token-mean action loss.
The earlier first-decision weighting is not continued in any arm. The comparison
therefore tests correction data under a common SFT objective, and may also
reveal a loss of the inherited search policy under all three arms. Target and
context token counts differ and compute is not matched. Interventions with
identical target histories are excluded rather than treated as new supervision.

The initial weighted adapter must reproduce all 128 parent development outputs
exactly. Each arm then runs natural and matched-length distractor comparisons,
saves its final adapter and optimizer state, and repeats natural development
evaluation after a fresh-base reload. The retained independent reviewer rebuilds
the training census, verifies correction masks, literal query availability,
actual observation fact gains, EOS and search budgets, checks raw scores and
saved Adam steps, and reports paired gain/loss IDs and bootstrap intervals.
The answer-repair and search-continuation effects are each compared with the
same ordinary arm. Neither more tool calls nor improved literal coverage alone
will count as an accuracy advantage.

The notebook has a 3,000-second internal experiment budget and 3,600-second
Kaggle timeout. Partial training adapters are saved every 32 updates. There is
one submitted run and one estimated-finish review, with no periodic polling or
automatic replacement run. Account 3, `ekanshgit`, had the most available GPU
quota at selection, 29.85 hours. All input and output artifacts stay in
`/data/TA_Project/scratch/hotpot-repair/fresh-corrections-v1` through the workspace
scratch link. The private input is
`ekanshgit/ta-hotpot-correction-input-c0eef3023893`, canonical checksum
`c0eef3023893164f405598242b48f7680ad4be820f899e61f2228fa0ce2c841d`.
The frozen build, submission record and `checks.json` hold the accepted version,
source digest, status and estimated review time. The review command is:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu \
  scratch/hotpot-repair/venv/bin/python \
  scratch/hotpot-repair/fresh-corrections-v1/review.py
```

Local validation passed all 147 then-current tests and the additional
census-only integration test. Tests exercise real optimizer updates and
fresh-base adapter reloads, both correction categories, an insufficient census
that stops before development scoring, and tampered histories, scores and
optimizer counts. No result of this new Kaggle comparison is established yet.

Kaggle accepted `ekanshgit/ta-hotpot-repair-fresh-corrections` version 1 at
05:34:51 IST on 5 November. The accepted source digest is
`09ee726da6fee98fc44ac07566c9c502444f1baa8cfb8dae118ac28e5cc2dd0f`.
The pulled remote source exactly matches the frozen build, and the remote
notebook and dataset both report private visibility. Startup status is RUNNING;
the bounded live log shows model setup, without observed optimizer updates yet.
The sole finish review is scheduled for 06:10 IST on 5 November. No interim
automation or duplicate experiment was added.

### Verified fresh-correction outcomes

The account-3 version-1 notebook finished normally. Collection and the retained
independent review passed at the 06:10 IST finish review on 5 November. All 18
returned source files match the frozen submission, the recomputed source digest
and canonical input checksum match, and the manifest configuration is exact.
There are no local-source differences. The auditor imported the accepted returned
implementation. The complete experiment took 1,079.82 seconds, excluding setup
and export. No reserved questions or final-test labels were scored.

The frozen weighted checkpoint answered 114 of 256 training questions correctly
and searched on 75, with no second searches. All 256 finished with answer tags.
Its adapter state remained unchanged throughout collection. The rejection census
contains 114 already-correct answers, 90 cases with no literal available query
that adds support, 28 eligible search continuations, 22 eligible answer repairs
and two cases still incomplete within the search allowance. Of the 50 eligible
corrections, five lack an ordinary grounded demonstration and 29 have the same
input tokens and target mask as that demonstration. The remaining 16 are ten
answer repairs and six follow-up-search corrections. These passed the fixed
eligibility gate and were frozen before baseline development evaluation.

Each of the 16 selected IDs appears four times in the 64-update schedule. The
ordinary arm's first supervised action is search on 60 updates and answer on
four. The search-continuation arm has the same counts, with 24 updates replacing
an ordinary demonstration with a continuation after an existing search. The
answer-repair arm replaces 40 updates and has 24 initial supervised search
actions and 40 answer actions. Its answer actions occur in the retained failed
trajectory contexts, so these counts are not an initial-question search policy.
This is a small, error-conditioned common subset. Matching IDs across arms does
not make that subset representative of training or development questions.

| Checkpoint | Correct, of 128 | Searched questions | Search calls | Second-search questions |
| --- | ---: | ---: | ---: | ---: |
| Starting weighted adapter | 47 | 27 | 27 | 0 |
| Ordinary SFT | 41 | 39 | 39 | 0 |
| Answer repair | 38 | 62 | 62 | 0 |
| Search continuation | 42 | 37 | 39 | 2 |

Answer repair gains six and loses nine answers against ordinary SFT, a net loss
of three. Its paired EM difference is -2.34 percentage points, with 95% bootstrap
interval -8.59 to +3.13. Search continuation gains three and loses two, a net gain
of one, or +0.78 points with interval -2.34 to +3.91. Neither treatment establishes
an advantage over ordinary SFT.

Against the starting adapter, ordinary SFT gains four answers and loses ten,
for -4.69 points with interval -10.16 to +0.78. Answer repair gains five and loses
14, for -7.03 points with interval -14.06 to -0.78. Search continuation gains six
and loses 11, for -3.91 points with interval -10.16 to +2.34. The answer-repair
interval excludes zero against the starting adapter in this run, but its
comparison with ordinary SFT includes zero. These are 2,000-resample paired
percentile intervals on adaptively reused development questions, without a
multiple-comparison adjustment. They are not final-test or multi-seed estimates.
All gain/loss IDs and raw contrasting cases are retained in the review artifact.

| Arm | Updates | Target tokens | Total input tokens | Changed updates | Unchanged ordinary updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary SFT | 64 | 1,388 | 43,332 | 0 | 64 |
| Answer repair | 64 | 1,056 | 44,308 | 40 | 24 |
| Search continuation | 64 | 1,280 | 46,440 | 24 | 40 |

The existing log field `context_tokens` counts each full input history, including
target tokens. It is reported above as total input tokens. All 192 optimizer
updates have finite nonzero gradients and saved Adam step counts of 64. Each arm
starts from the same verified weighted tensors and produces a different final
adapter. Baseline output tokens match the parent exactly, and all three
fresh-base adapter reloads reproduce every after-training development token.
All 896 natural development evaluations end with answer tags. There are no
context, completion or search-budget stops.

### Evidence effects and interpretation

Replacing natural observations with matched-length unrelated documents changes
ordinary SFT from 41 to 40 correct answers, answer repair from 38 to 36, and
search continuation from 42 to 40. Real evidence gains and loses answers in each
arm, rather than uniformly helping.

| Arm | Real-minus-distractor EM, all 128 | 95% interval | Real-minus-distractor EM, naturally searched subset | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Ordinary SFT | +0.78 points | -2.34 to +3.91 | +2.56 points, 9 vs 8 of 39 | -7.69 to +12.82 |
| Answer repair | +1.56 points | -2.34 to +5.47 | +3.23 points, 13 vs 11 of 62 | -6.45 to +12.90 |
| Search continuation | +1.56 points | -1.56 to +4.69 | +5.41 points, 8 vs 6 of 37 | -5.41 to +16.22 |

Among the 127 questions with valid annotations, ordinary SFT ends with complete
literal support on 45 questions, adds some support on 17, and newly completes
support on ten. Answer repair reaches 54, 27 and 19 respectively. Search
continuation reaches 45, 15 and ten. Their counts of newly visible supporting
sentences are 17, 30 and 16. Correct answers among questions with complete
support are 23, 22 and 24. These literal full-sentence matches are proxies and
do not prove that the model uses the evidence correctly. The answer-repair arm
retrieves more annotated evidence but answers fewer questions correctly.

Both natural second-search cases occur in the continuation arm. Both answers
are wrong, and neither search sequence adds any annotated supporting sentence.
One asks an underspecified historical-drama question and searches
`Widgey R. Newman`, then `England`. The other asks which Voice UK host appeared
in Doctor Who and searches `Emma Willis`, then `Elizabeth Hadaway`, answering
`John de Mol` instead of `Reggie Yates`. These observations show that a learned
continuation action does not establish useful query selection. The underspecified
question also limits what can be inferred about model capacity from that case.

The four earlier direct-answer regressions are not solved by this recipe's
aggregate result. Five of ordinary SFT's ten losses versus the starting adapter
already had complete support initially. The corresponding counts are nine of
14 for answer repair and five of 11 for search continuation. Evidence absence
alone cannot explain those regressions. Extra updates are not the next justified
step. The measurements favor diagnosing answer retention and query usefulness
while avoiding repeated fitting on this 16-question subset. A future correction
experiment would need an ordinary replay anchor across the broader training
distribution and a separate assessment of correction query quality. This run
does not prove that either change would improve EM. It also does not support
scaling RL or making a historical 9B claim.

The compact accepted review is `artifacts/hotpot_fresh_corrections_review.json`.
`fresh-corrections-v1/supplement.py` adds a rerunnable raw-case and training-update
census after the frozen auditor passes. It retains both second-search cases and
all paired answer gains and losses. Logs, exact outputs, final adapters and
32-step partial adapters remain under the run directory on `/data`.
No replacement run was launched. The completed finish automation is removed
after this terminal review; no additional check is needed for this run.

## Frozen reader comparison

The authorized 5 November follow-up compares five fixed Qwen2.5-0.5B adapters:
the weighted checkpoint, the latest ordinary-SFT, answer-repair and
search-continuation checkpoints, and the earlier SFT192 reference. Their natural
development scores were 47, 41, 38, 42 and 51 of 128 respectively. The new run
performs zero optimizer updates. It does not train another correction recipe,
change retrieval packing or expand RL.

The existing frozen diagnostic runner and auditor now support the
`reader-comparison` profile. Tag-likelihood probes and distractor branches are
omitted. Every checkpoint must reproduce all 128 recorded natural output token
histories. It then answers the same 128 questions with the same fixed retrieved
evidence and identical reader instructions. The labeled supporting-sentence
arm uses the same reader instruction and excludes only oracle-ineligible cases.
The one known invalid sentence annotation remains in natural and fixed-evidence
comparisons and is excluded from the 127-question oracle comparison and
support-conditioned summaries. Gold support is an oracle diagnostic, not an
inference-time method, separately injected answer, or guaranteed accuracy ceiling.

`reader_plan.json` freezes the exact reader prompt token IDs, evidence hashes
and per-question oracle eligibility before checkpoint evaluation. The local
real-Qwen-tokenizer preflight has 128 fixed prompts and 127 oracle prompts.
Their maximum lengths are 446 and 294 tokens, below the unchanged 768-token
prompt budget. The plan hash is
`b9b2acce90eff4b38bab27dff1693db86b1919c4b1f5cfb1d5f8664ca9485a9d`.
The input retains the exact previously prepared questions and 5,023-document
public corpus. No new development split is needed for this diagnostic of
already observed failures. A fresh development split would be frozen before
any later training comparison, without using the reserved audit or final set.

The preparation command verifies the accepted source packages and data from
`fresh-corrections-v1`, `controlled-pilot-v2` and `tool-diagnosis-v2`. It checks
adapter file checksums and state hashes against their independent reviews.
SFT192 must also reproduce its 128 fixed-reader and 127 oracle-reader output
token histories from the earlier diagnostic. All five adapters receive exactly
the same fixed and oracle reader inputs, so cross-checkpoint changes measure
retention under that common reader prompt. A change of reader prompt relative
to the natural tool policy remains a limitation when interpreting natural-task
regressions. Differences from SFT192 are observational checkpoint comparisons,
not a new matched training intervention.

The independent reviewer reconstructs prompt and observation tokens, action
masks, parsed queries, raw answer scores and support visibility. It verifies
that reader-only arms execute no tools, that natural outputs replay their
parents, and that checkpoint files and runtime state hashes remain unchanged.
The same questions and oracle eligibility are required for all paired
comparisons. It reports gold-minus-fixed effects within each checkpoint,
each checkpoint against weighted, ordinary and SFT192 references, gained/lost
IDs, intervals and support-conditioned reader counts. The intervals are
descriptive on adaptively reused development data, without multiple-comparison
adjustment. They establish no final-test or historical 9B claim.

The preflight passes all 151 project tests, including real frozen-model
inference, multi-checkpoint identical-input checks, oracle denominator checks,
forbidden optimizer construction, and tampered prompt/score/tool-use failures.
The stricter trajectory auditor also passes against all three earlier
`tool-diagnosis-v2` checkpoints and their real search observations. Tests and
preflight records are retained in `reader-comparison-v1`.

Account 4, `akshitad23`, had the most available GPU quota at selection, 29.77
hours. The private input is `akshitad23/ta-hotpot-reader-input-fa6489adef68`,
canonical SHA256
`fa6489adef68c2ce399b266d32e77a3b70c939c3b610b6e333890618110ede5a`.
All downloads, model artifacts and run records remain in
`/data/TA_Project/scratch/hotpot-repair/reader-comparison-v1` through the workspace
scratch link. `input_record.json` records the exact five adapter checksums and
state hashes, and `parent_record.json` records all three parent lineages.
The run has a 3,000-second internal diagnostic budget and a 3,600-second notebook
cap. There is one submission and one estimated-finish review. No periodic
monitor, automatic retry or new training run is part of this comparison.

The retained reviewer checks frozen provenance before importing the accepted
returned auditor, then saves `artifacts/hotpot_reader_comparison_review.json`
and readable contrasting answers in `paired-reader-cases.json`:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu \
  scratch/hotpot-repair/venv/bin/python \
  scratch/hotpot-repair/reader-comparison-v1/review.py
```

Kaggle accepted `akshitad23/ta-hotpot-repair-reader-comparison` version 1 at
10:46:28 IST on 5 November. Accepted source digest:
`7f7331d782fe32d26ed575a0beffa58cf411d9d59ff4bb05c1325efc632d3dc6`.
The pulled remote source exactly matches the frozen build, and the remote
notebook and dataset are private. The completed review follows.

### Verified frozen-reader outcomes

The account-4 version-1 notebook completed normally. The retained reviewer passed
all frozen-source, canonical-input, manifest, checkpoint and trajectory checks.
The common reader plan matches the local real-tokenizer preflight exactly.
All 640 natural parent histories replay exactly. Earlier SFT192 also reproduces
all 128 fixed-reader and 127 oracle-reader histories from its previous diagnostic.
All five adapter file checksums and runtime tensor hashes are unchanged, and
no optimizer artifacts exist. There are zero training updates. All 1,915 episodes
end with answer tags, with no budget or malformed-output stops. Reader-only
arms execute no tools. Runtime is 1,094.80 diagnostic seconds, excluding setup
and export. No reserved audit or original final questions were scored.

| Checkpoint | Natural, of 128 | Fixed reader, of 128 | Gold-support reader, of 127 |
| --- | ---: | ---: | ---: |
| Weighted | 47 | 17 | 46 |
| Ordinary SFT | 41 | 40 | 71 |
| Answer repair | 38 | 38 | 70 |
| Search continuation | 42 | 42 | 72 |
| Earlier SFT192 | 51 | 49 | 78 |

All five checkpoints use the same 128 fixed-reader inputs and the same 127
eligible gold-reader inputs. The invalid supporting-sentence annotation remains
in the fixed-reader denominator and is excluded only from the oracle arm and
support-conditioned aggregates. The following comparisons are differences in
EM percentage points, with paired 95% bootstrap intervals. Gains and losses
count question IDs. Reversed-direction contrasts and all raw IDs are retained
in the review artifact.

| Comparison | Fixed-reader delta [95% interval] | Gained / lost | Gold-reader delta [95% interval] | Gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Ordinary SFT minus Weighted | +17.97 [+10.16, +25.78] | 26 / 3 | +19.69 [+8.66, +29.92] | 38 / 13 |
| Answer repair minus Weighted | +16.41 [+8.59, +24.22] | 25 / 4 | +18.90 [+8.66, +29.13] | 35 / 11 |
| Search continuation minus Weighted | +19.53 [+11.72, +27.34] | 28 / 3 | +20.47 [+10.24, +30.71] | 38 / 12 |
| Answer repair minus Ordinary SFT | -1.56 [-6.25, +3.13] | 4 / 6 | -0.79 [-6.30, +4.72] | 6 / 7 |
| Search continuation minus Ordinary SFT | +1.56 [-1.56, +4.69] | 3 / 1 | +0.79 [-2.36, +3.94] | 3 / 2 |
| Weighted minus Earlier SFT192 | -25.00 [-32.81, -17.19] | 2 / 34 | -25.20 [-34.65, -15.75] | 7 / 39 |
| Ordinary SFT minus Earlier SFT192 | -7.03 [-13.28, +0.00] | 5 / 14 | -5.51 [-11.81, +0.79] | 6 / 13 |
| Answer repair minus Earlier SFT192 | -8.59 [-16.41, -0.78] | 7 / 18 | -6.30 [-14.17, +2.36] | 10 / 18 |
| Search continuation minus Earlier SFT192 | -5.47 [-11.72, +0.00] | 4 / 11 | -4.72 [-11.81, +2.36] | 7 / 13 |

The three latest adapters improve substantially over the weighted adapter
under the common reader prompt, despite lower natural-tool scores. Answer
repair and search continuation have intervals spanning zero against ordinary
SFT in both reader conditions. Their correction data therefore establishes no
additional reader advantage over ordinary continuation. SFT192 remains the
highest observed checkpoint in all three conditions, but it follows a different
previous training path and is an observational reference.

| Checkpoint | Gold minus fixed, paired 127 questions | Gained / lost |
| --- | ---: | ---: |
| Weighted | +22.83 [+14.17, +32.28] | 35 / 6 |
| Ordinary SFT | +24.41 [+14.96, +33.86] | 38 / 7 |
| Answer repair | +25.20 [+14.96, +35.43] | 42 / 10 |
| Search continuation | +23.62 [+14.96, +33.07] | 37 / 7 |
| Earlier SFT192 | +22.83 [+13.39, +33.07] | 37 / 8 |

All within-checkpoint contrasts use the same 127 eligible IDs. Fixed-reader
correct counts on these IDs equal the full fixed counts above because every
checkpoint gets the one oracle-ineligible question wrong. Gold evidence changes
coverage, relevance, distractor content and prompt length together. Its gains
cannot be assigned solely to retrieving more documents, and these scores are
not deployment accuracy or a guaranteed ceiling.

| Checkpoint | Initially complete support, fixed / gold correct of 35 | Initially incomplete support, fixed / gold correct of 92 |
| --- | ---: | ---: |
| Weighted | 5 / 13 | 12 / 33 |
| Ordinary SFT | 18 / 20 | 22 / 51 |
| Answer repair | 16 / 18 | 22 / 52 |
| Search continuation | 19 / 20 | 23 / 52 |
| Earlier SFT192 | 25 / 24 | 24 / 54 |

### Prompt sensitivity and remaining constraints

The weighted checkpoint is especially sensitive to the instruction change.
On its 101 naturally non-searching questions, both outputs see the same initial
evidence and neither executes a tool. The natural prompt gets 38 correct and
the compact reader prompt gets 11. Reader minus natural is -26.73 percentage
points, with interval -35.64 to -16.83, gaining two answers and losing 29.
This is a subset selected by the natural policy. It identifies instruction
sensitivity on that subset, not a population-wide estimate of search effects.

The corresponding natural versus fixed-reader counts are 32 versus 32 of 89
for ordinary SFT, 25 versus 26 of 66 for answer repair, 34 versus 34 of 91 for
search continuation and 37 versus 36 of 85 for SFT192. Their paired intervals
include zero. Every output in these comparisons finishes with an answer tag,
so missing tags and prohibited tool calls do not explain the weighted drop.

The weighted checkpoint emits a median of nine words in fixed-reader answers,
versus two under the natural prompt. The other checkpoints have a median of
two words in both conditions. Thirty of the weighted checkpoint's 111 fixed-reader
EM errors and 37 of its 81 oracle-reader errors contain the full normalized gold
phrase inside a longer answer. These phrase matches are a diagnostic proxy,
not additional correct answers. For example, it writes "Planes was released
second." instead of "Planes", and a full sentence ending in "1786" instead of
the requested year. It also makes substantive errors, such as selecting
"Sagadahoc County, Maine" where the town "Bath" is requested. The original
EM metric remains unchanged; no answer extraction rule or alias allowance was
introduced after seeing these examples.

The recent training does not show a general loss of reading ability under the
common prompt. In fact, the newer checkpoints improve both reader conditions
over weighted. Only two of ordinary SFT's ten natural losses versus weighted
are also oracle-reader losses; the corresponding overlap is one of 14 for
answer repair and two of 11 for search continuation. Natural and forced-reader
behavior therefore cannot be treated as the same capability measurement.

The measurements favor diagnosing prompt and short-answer consistency first,
while retaining SFT192 as an accuracy reference and the weighted checkpoint
as a policy reference. A future frozen prompt comparison should preserve the
production tool instructions, test a label-free short-answer requirement, and
measure both EM and search behavior. It must not count embedded gold phrases as
correct or tune its output rule on these labels. Evidence selection remains
a constraint because gold-support readers gain 29 to 32 net answers over their
matched fixed-evidence readers. Reader supervision may also matter, since even
SFT192 misses 49 of 127 oracle questions, but this diagnostic does not prove
an intrinsic small-model capacity limit. Further correction training, replay
mixtures or larger-model RL are not established improvements by these results.

All intervals use 2,000 paired resamples on adaptively reused development
questions, without multiple-comparison adjustment. The results are single-seed
development diagnostics, not a final-test or historical 9B claim.

The first local collection attempt used an obsolete NAT64 route and was
interrupted before downloading files. Native IPv4 and verified TLS now work
on this host, and collection of the same accepted version completed normally.
This was a local transfer issue, not a notebook failure. The record is retained
in `collection-record.json`; no network configuration or remote notebook was
changed. Use native collection first on this host and the retained DNS64
fallback only if routing evidence warrants it.

The compact verified artifact is `artifacts/hotpot_reader_comparison_review.json`.
`reader-comparison-v1/paired-reader-cases.json` contains readable cross-checkpoint
contrasts, and `supplement.py` reconstructs the prompt-sensitive subsets, error
wording and natural-regression overlaps. Exact outputs and checkpoint files
remain under the run directory on `/data`. No new experiment was launched.
The finish automation is deleted after terminal review.

## Frozen prompt-consistency comparison

The authorized follow-up preserves the production tool instruction and compares
it against that exact instruction plus one concise-answer requirement. All five
checkpoints from the verified reader comparison remain frozen: weighted, ordinary
SFT, answer repair, search continuation and SFT192. Each answers the same 128
development questions with both prompts. The runner performs zero optimizer
updates. It generates no oracle-reader answers, tag probes or training rollouts.

The added requirement is fixed before new development outputs exist:

> Inside <answer>, give only the shortest answer that fully answers the question, without an explanation or introductory sentence.

The existing permission to reason, search action syntax, answer tags and tool
execution remain unchanged. Initial evidence packs, public corpus, parent query
tie choices, model revision and adapter weights are identical. Both prompts use
greedy generation, 96 tokens per action, two searches at most, 256 tokens per
observation and a 1,536-token history. The canonical prompt plan freezes actual
token IDs before inference and across checkpoints. The original EM normalization
and answer parsing remain unchanged. No answer extraction, alias or post-hoc
shortening rule is added.

For each prompt, questions that naturally search receive the existing deterministic
corpus-distractor intervention. It replaces observation bodies with exactly matched
token lengths, preserving the initial prompt and first action. Questions without
search reuse their exact trajectory for that control. Each condition therefore
retains all 128 IDs. There are 1,280 primary trajectories and up to 1,280 extra
intervention trajectories, fewer when questions do not search. Real-minus-distractor
contrasts describe the whole interaction after the first intervention, including
possible later query changes. They do not isolate each query's causal effect.

The primary within-checkpoint contrast is concise minus production EM. The review
reports paired descriptive intervals and gained/lost IDs, search and second-search
counts, answer lengths, stop reasons, real-minus-distractor contrasts on all IDs
and each prompt's own searched subset, and a subset that makes no search under
either prompt. Search subsets can differ, so comparing their conditional scores
does not identify a search-policy causal effect. SFT192 is an observational
accuracy reference with a different training history.

Literal support accounting reports each query's newly visible supporting facts,
questions with added or completed support, and initially complete/incomplete
support summaries. These are label-based diagnostics of generated queries, never
inputs to inference or substitutes for EM. The one invalid support annotation
remains in all 128-question accuracy comparisons and is excluded only from the
127-question support summaries. The 128 reserved audit IDs and original reserved
final questions remain unscored. No new development split is created for this
diagnostic of already observed failures. A later training comparison still
requires a frozen fresh development split.

The independent auditor reconstructs both prompt variants and all raw token
histories, masks, answer scores and exact-length evidence replacements. It
requires all 640 production trajectories to replay the verified reader parent.
It verifies inherited retrieval choices, independently checks all cached queries
against full-corpus BM25 scores with ties allowed, and requires observations to
match those frozen choices. New query results are cached during execution. Adapter
file checksums and runtime tensor hashes must remain unchanged, with no gradients,
optimizer updates or optimizer artifacts. The retained reviewer first checks every
returned source file, full source digest, canonical input checksum and manifest
configuration, then imports the auditor from accepted returned code.

This comparison tests prompt consistency, rather than claiming a training repair.
More searches alone establish no gain. Any EM improvement must be assessed
alongside evidence effects and retained accuracy, and would need fresh evaluation
before deployment. If concise answers improve EM by suppressing useful tool use,
that does not establish a repaired tool policy. If prompt wording does not help,
evidence selection and reader supervision remain candidates for separate diagnosis.
All intervals are descriptive on adaptively reused single-seed development data,
without multiple-comparison adjustment or a historical 9B claim.

Account 2, `khullarekansh`, had the most available GPU quota at selection, 29.67
hours. Run records, private input, exact frozen build and outputs stay under
`/data/TA_Project/scratch/hotpot-repair/prompt-consistency-v1` through the workspace
scratch link. The internal diagnostic cap is 3,000 seconds and notebook cap is
3,600 seconds. There is one submission and one estimated-finish review, with no
automatic retry or periodic polling. The finish review deletes its automation
after a terminal result. The unrelated Kinfer automation remains unchanged.

The final preflight passed all 155 project tests. A label-independent sample
replayed each of the five real-Qwen checkpoints exactly, and the full previous
reader comparison passed the current auditor. The retained reviewer also passed
an end-to-end small-model self-test, including frozen source and input gates.
The shared prompt plan SHA256 is
`e901c56bfbf9f6310d2a8a7f0652673651a523987470c0fd04cb933ab7a3b1f8`.
Maximum production and concise prompts are 471 and 493 tokens. Even the largest
concise prompt plus three full actions and two full observations is 1,293 tokens,
below the unchanged 1,536-token history budget. The prompt plan uses no answer
labels or supporting-fact annotations. The real-model sample is an implementation
check, not an accuracy estimate.

The private input is `khullarekansh/ta-hotpot-prompt-input-6ce1e19e0144`, canonical
SHA256 `6ce1e19e01442ee36180868ac1df124471a3b4e999012818e30f9a5aea3a35a0`.
The first local upload stalled on a Google storage IPv6 connection. After
reconciling that no dataset existed, the same upload resumed over native IPv4.
A later Kaggle API IPv6 request failed with no route to host. The per-process
`network-ipv4/sitecustomize.py` selects IPv4 only for Kaggle API and Google upload
hosts, retains TLS verification and changes no system network settings. The
private dataset was verified remotely before notebook submission.

Kaggle accepted `khullarekansh/ta-hotpot-repair-prompt-consistency` version 1 at
15:28:42 IST on 5 November. Accepted prompt-comparison source SHA256:
`c0767a15a5c61c6ec05240ac6d13735fcaca2913dec8560b5e34308ac7952976`.
The pulled source exactly matches the frozen build, and the notebook is private.
The sole finish review was moved from 16:10 to 15:55 IST on 5 November using
observed startup throughput. The completed independent review follows. No
duplicate notebook or periodic monitor was created.

The retained terminal review command is:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu \
  scratch/hotpot-repair/venv/bin/python \
  scratch/hotpot-repair/prompt-consistency-v1/review.py \
  --expected-source-hash c0767a15a5c61c6ec05240ac6d13735fcaca2913dec8560b5e34308ac7952976
```

### Verified prompt-consistency outcomes

Account 2 version 1 completed normally. The retained independent reviewer passed
all 18 returned-source comparisons, full source and input digests, manifest
configuration, shared prompt plan, raw scores, token histories, action masks,
query observations, stop reasons and matched-length evidence controls. All 640
production trajectories replay their verified parent exactly. All five adapter
file checksums and runtime tensor hashes remain unchanged. No local source
differences or optimizer artifacts were found. There were zero training updates
and no reserved-question evaluations.

Diagnostic runtime was 1274.19 seconds, excluding setup and export.
There are 1,280 primary trajectories and 415 generated evidence-control
branches, for 1,695 generated trajectories. The remaining 865 control rows reuse
exact no-search trajectories. All 2,560 stored rows end with answer tags.
No completion, context, search-budget or malformed-output stops occurred.

The primary score remains original exact match. Differences below are EM
percentage points, with paired 95% bootstrap intervals from 2,000 resamples.
Gained and lost counts refer to paired question IDs. All full gained/lost IDs
are in the verified artifact and readable `paired-prompt-cases.json`.

| Checkpoint | Production correct of 128 | Concise correct of 128 | Concise minus production [95% interval] | Gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Weighted | 47 | 41 | -4.69 [-9.38, +0.00] | 2 / 8 |
| Ordinary SFT | 41 | 39 | -1.56 [-4.69, +1.56] | 1 / 3 |
| Answer repair | 38 | 38 | +0.00 [-4.69, +4.69] | 4 / 4 |
| Search continuation | 42 | 44 | +1.56 [-1.56, +4.69] | 3 / 1 |
| Earlier SFT192 | 51 | 48 | -2.34 [-7.81, +2.34] | 4 / 7 |

The tested concise requirement establishes no overall accuracy gain. Search
continuation gains two net answers, but its paired interval spans zero. Weighted
loses six net answers and SFT192 loses three. All five overall intervals include
zero. SFT192 with the original production prompt remains the highest observed
natural-task score among these checkpoints and prompt conditions. This reference
has a different training history and is not a matched training-arm comparison.

| Checkpoint | Searched questions, production / concise | Search calls, production / concise | Second-search questions, production / concise | Median answer words, production / concise |
| --- | ---: | ---: | ---: | ---: |
| Weighted | 27 / 22 | 27 / 22 | 0 / 0 | 2 / 2 |
| Ordinary SFT | 39 / 35 | 39 / 35 | 0 / 0 | 2 / 2 |
| Answer repair | 62 / 57 | 62 / 57 | 0 / 0 | 2 / 2 |
| Search continuation | 37 / 35 | 39 / 35 | 2 / 0 | 2 / 2 |
| Earlier SFT192 | 43 / 58 | 43 / 58 | 0 / 0 | 2 / 2 |

Search continuation made two second searches under the original prompt and
none under the concise prompt. Neither original second search added a new literal
supporting fact. The other conditions made no second searches. These counts do
not establish that avoiding second searches generally improves accuracy.

| Checkpoint | Production: questions adding / completing support | Concise: questions adding / completing support |
| --- | ---: | ---: |
| Weighted | 12 / 8 | 8 / 5 |
| Ordinary SFT | 17 / 10 | 16 / 11 |
| Answer repair | 27 / 19 | 24 / 16 |
| Search continuation | 15 / 10 | 13 / 8 |
| Earlier SFT192 | 17 / 11 | 22 / 15 |

All support summaries use 127 valid annotations. The invalid annotation remains
in both 128-question accuracy arms. Literal additions and completed support are
coverage proxies. They do not establish correct reasoning or an accuracy gain.

| Checkpoint and prompt | Real minus distractor, all 128 [95% interval] | Real better / worse IDs | Own searched-subset n | Real minus distractor, searched subset [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Weighted, production | +1.56 [+0.00, +3.91] | 2 / 0 | 27 | +7.41 [+0.00, +18.52] |
| Weighted, concise | +1.56 [+0.00, +3.91] | 2 / 0 | 22 | +9.09 [+0.00, +22.73] |
| Ordinary SFT, production | +0.78 [-2.34, +3.91] | 3 / 2 | 39 | +2.56 [-7.69, +12.82] |
| Ordinary SFT, concise | +2.34 [-0.78, +5.47] | 4 / 1 | 35 | +8.57 [-2.86, +20.00] |
| Answer repair, production | +1.56 [-2.34, +5.47] | 5 / 3 | 62 | +3.23 [-6.45, +12.90] |
| Answer repair, concise | +2.34 [-1.56, +6.25] | 5 / 2 | 57 | +5.26 [-3.51, +14.04] |
| Search continuation, production | +1.56 [-1.56, +4.69] | 3 / 1 | 37 | +5.41 [-5.41, +16.22] |
| Search continuation, concise | +3.91 [+0.78, +7.81] | 5 / 0 | 35 | +14.29 [+5.71, +25.71] |
| Earlier SFT192, production | +3.91 [+0.00, +8.59] | 7 / 2 | 43 | +11.63 [+0.00, +25.58] |
| Earlier SFT192, concise | +5.47 [+0.78, +10.94] | 9 / 2 | 58 | +12.07 [+1.72, +22.41] |

Real search evidence helps some answers. The concise search-continuation and
SFT192 conditions have positive real-minus-distractor intervals within their own
conditions. This does not establish that the concise prompt improves over the
production prompt. Search subsets differ, and the intervention can change later
queries and answers. Direct paired differences between the two evidence effects
also include zero or touch zero for every checkpoint.

| Checkpoint | Concise minus production evidence effect on all 128 [95% interval] |
| --- | ---: |
| Weighted | +0.00 [-2.34, +2.34] |
| Ordinary SFT | +1.56 [+0.00, +3.91] |
| Answer repair | +0.78 [-1.56, +3.91] |
| Search continuation | +2.34 [+0.00, +5.47] |
| Earlier SFT192 | +1.56 [-1.56, +4.69] |

The evidence-effect difference subtracts each prompt's matched real-minus-
distractor contrast on the same 128 IDs. It uses a paired bootstrap of those
per-question differences, rather than comparing separate intervals by eye.

| Checkpoint | Initially complete support: production / concise correct of 35 | Initially incomplete support: production / concise correct of 92 |
| --- | ---: | ---: |
| Weighted | 22 / 17 | 25 / 24 |
| Ordinary SFT | 17 / 14 | 24 / 25 |
| Answer repair | 14 / 13 | 24 / 25 |
| Search continuation | 19 / 18 | 23 / 26 |
| Earlier SFT192 | 22 / 20 | 29 / 28 |

| Checkpoint | Neither-prompt-searches n | Production / concise correct | Concise minus production [95% interval] | Gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Weighted | 101 | 38 / 32 | -5.94 [-10.89, -1.98] | 0 / 6 |
| Ordinary SFT | 89 | 32 / 29 | -3.37 [-6.74, +0.00] | 0 / 3 |
| Answer repair | 65 | 25 / 25 | +0.00 [-6.15, +6.15] | 2 / 2 |
| Search continuation | 90 | 34 / 34 | +0.00 [-3.33, +3.33] | 1 / 1 |
| Earlier SFT192 | 69 | 34 / 29 | -7.25 [-14.49, +0.00] | 1 / 6 |

### Decision after the prompt comparison

The additional concise requirement should not replace the production prompt.
Weighted loses six answers with identical initial evidence and no tools under
either prompt. Its no-search subset has no gains and six losses, accounting for
its full net decline. The remaining changed cases have two gains and two losses.
Thus reduced search does not explain the net weighted regression. These subsets
are selected by model behavior, so the intervals are descriptive within those IDs.

Concise wording does not reliably produce shorter or better answer strings.
Weighted mean answer length rises from 1.98 to 2.13 words, while both medians
remain two. Its exact-match errors containing the full normalized gold phrase
increase from four to eight. The prompt changes correct "19 mi" into "19 mi north
of Manchester", and "Javier Sotomayor" into "Javier Sotomayor Sanabria". It also
changes the requested quarterback from "Trevor Knight" to "Baker Reagan Mayfield",
a substantive entity-selection error. These examples do not authorize new aliases,
answer extraction or relaxed scoring. The original metric remains unchanged.

SFT192 illustrates why more search is insufficient. Its searched questions rise
from 43 to 58, questions adding support from 17 to 22, and questions completing
support from 11 to 15, while correct answers fall from 51 to 48. Its five net
losses on the neither-searches subset are partly offset elsewhere. Positive
evidence use and answer regressions coexist. The result does not identify an
intrinsic reader-capacity ceiling or a generally harmful search policy.

The next investigation should preserve the original production prompt and use
frozen SFT192 as an accuracy reference for an evidence-selection comparison.
Compare passage selection or packing under fixed query and context budgets,
while measuring EM, answer regressions and real-versus-distractor effects.
Only 35 of 127 valid cases have complete initial literal support. Earlier
identical-reader fixed-versus-gold contrasts support examining evidence quality,
but those oracle scores are not deployment accuracy and do not isolate one
retrieval change. Further prompt tuning on these same observed answers risks
adaptive overfitting. A future intervention needs a frozen fresh development
split while preserving reserved audit and final questions. No new experiment,
training campaign, replacement notebook or RL expansion was launched here.

These are single-seed, adaptively reused development comparisons. All intervals
use 2,000 paired resamples without multiple-comparison adjustment. No final-test,
deployment or historical 9B gain is established.

The full independently verified artifact is
`artifacts/hotpot_prompt_consistency_review.json`. The compact `summary.json`,
readable `paired-prompt-cases.json` and offline `supplement.py` are retained in
`prompt-consistency-v1`. The exact remote outputs and weights remain on `/data`.
The completed finish automation was deleted. Unrelated automations were preserved.

## Frozen evidence-selection comparison

The authorized follow-up uses the verified SFT192 adapter and the original
production tool prompt on 128 fresh development questions. It performs zero
optimizer updates. The new questions are disjoint from 1,384 prior or reserved
IDs. Normalized question text is also checked against prior available inputs,
including earlier collected inputs that lack a top-level prepared-data file.
Question selection uses the pinned Hotpot train stream, with no answer,
support-annotation or model-performance filtering, followed by shuffle seed 1042.
The frozen fresh-question data hash is
`fc93908e42ffc17fa6bdfea18f2a12d5472d58bc2d938d26a57070e6cae94961`.

Public context documents from all fresh questions are added to the previous
5,023-document corpus before inference. The resulting 6,260-document corpus is
identical across arms. There are no conflicting texts among repeated titles.
The original 128 audit question IDs and 800 original reserved evaluation IDs
remain unscored. Prior development questions are not part of the fresh evaluation.
Earlier SFT192 accuracy of 51/128 is a historical reference, not this new split's
baseline or a directly comparable score.

The existing BM25 ranker still selects three documents for each query. The
intervention chooses a different contiguous body window within each selected
document, preserving its title and order. Candidates contain at most 96 tokens,
start every 32 source tokens and include the final full-length window. The
selector scores distinct overlapping terms from the original question and current
query using document-frequency IDF weights from the public corpus. A fixed
stopword list removes common words. Sorted terms and stable floating-point
summation make scores independent of Python hash ordering. Ties prefer the
earliest window. Initial document choices are frozen in the run configuration
and verified against BM25 scores, including ties. No answer,
supporting-fact annotation, teacher query or learned reranker enters selection.

The three arms are fixed before fresh model outputs exist:

| Arm | Initial evidence | Search-result evidence |
| --- | --- | --- |
| `prefix` | Existing first-96-token bodies | Existing first-96-token bodies |
| `search_windows` | Same prefix evidence | Query-focused windows |
| `all_windows` | Query-focused windows | Query-focused windows |

The primary contrast is `search_windows` minus `prefix`. Their initial prompt
and first generated action must match for every question, so answers that make
no search remain unchanged. `all_windows` minus `prefix` is a secondary comparison
that can change initial answer or search decisions. `all_windows` minus
`search_windows` describes the additional initial-packing change. The same query
always receives the same three BM25 documents across arms. Different generated
queries can still retrieve different documents after an intervention.

All arms use the same Qwen2.5-0.5B revision, SFT192 weights, greedy decoding,
production instructions, 96-token action maximum, two-search maximum,
256-token observation maximum, 768-token prompt maximum and 1,536-token history.
Maximum budgets match; actual text lengths and compute can differ. The original
EM metric and raw answer parsing remain unchanged. No concise-answer requirement
or post-hoc extraction rule is added.

Every arm has a deterministic matched-length corpus-distractor branch on naturally
searched questions. No-search controls reuse the exact trajectory. The intervention
preserves initial evidence, observation delimiters, exact observation token length
and all actions before the first replacement. Its effect concerns the whole
subsequent interaction, including any later query changes. Each arm retains all
128 questions in accuracy comparisons. Support summaries exclude invalid
annotations only and report their actual denominators.

The run evaluates 384 primary trajectories, then reloads SFT192 onto a fresh base
and repeats all 128 prefix trajectories exactly. At most 384 additional control
trajectories are generated, fewer when no search occurs. There is no training,
oracle-reader inference or reserved-set evaluation. The SFT192 adapter state hash
is `47ea0d4787c8def7778d75f8ba6b5f7d486e6bcb46ed56f85d4a5a927fbc13e2`;
its adapter-file SHA256 is
`acb060d5dfce7f9ccbef40e6ebf5d837b218e635828d7918e3a960d1747a4618`.

The independent reviewer reconstructs initial prompt plans, selected body windows,
raw action masks, queries, answer scores, stop reasons and exact observation
replacements. It checks all cached retrieval choices against full-corpus BM25
scores with tied choices allowed, unchanged adapter files and runtime tensor
hashes, absent gradients/optimizer artifacts, and exact fresh-base baseline reload.
The 20-file source bundle freezes the preparation recipe as well as runtime and
auditor code. The retained reviewer verifies returned source files, the complete source
digest, canonical input bytes and manifest before importing the accepted auditor.
Readable gained/lost cases include both predictions, queries and support-completion
flags. All paired EM intervals are descriptive, without multiple-comparison
adjustment. This is a fresh-development small-model diagnostic, not a final-test,
deployment or historical 9B claim.

Coverage is reported for each arm's own trajectories and for common strata defined
by baseline initial support. An additional offline calculation holds the prefix
arm's actual queries fixed and repacks those exact document results under each
rule. It records literal supporting facts gained and lost, without generating
answers. This distinguishes a packing opportunity from a changed query policy.
Neither literal coverage nor more searches substitutes for accuracy. A useful
candidate needs accuracy evidence, retained answers and useful evidence effects.
The scheduled review does not automatically deploy a rule, train or expand RL.

The local preparation wrote the complete frozen input, then hit a native Python
streaming-reader error during interpreter finalization. An independent scan
reproduced all 128 parsed questions exactly and verified additional historical
inputs. Explicit iterator cleanup still left that local process waiting during
shutdown, so it was terminated after successful reconstruction. Exact logs and
receipts remain in `preparation/`. Frozen input checksums and disjointness passed.
The Kaggle runner reads this prepared JSON and never starts a streaming reader.

Preflight passes all 158 project tests, including real tiny-Qwen inference,
forbidden optimizer construction, window selection beyond prefixes, fixed-query
coverage reconstruction, invalid-annotation retention, tampered masks/plans and
forbidden optimizer artifacts. The shared trajectory auditor and coverage summary
were extracted from the existing diagnostic instead of duplicating them. The full
previous prompt-consistency run passes the refactored auditor. A real SFT192
sample reproduces its historical natural trajectory exactly. A fresh sample
exercises all three arms with unchanged weights, without using its EM to tune
the rule. The retained provenance reviewer passes its end-to-end self-test. Separate
processes with Python hash seeds 1 and 987654 reconstruct the same complete
initial packing plan.

The real-tokenizer initial plan changes evidence for 34 fresh questions, with 41
non-prefix document windows. Its maximum prompt is 504 tokens, so even three full
actions and two full observations fit within 1,536 tokens. The plan SHA256 is
`5951ae117c63a5e5598aba6e880dd2655f09332bf2a8e9d77e37d7273b9b14dd`.

Account 1, `ekanshkhullar`, had the most available GPU quota at selection, 29.61
hours. The verified private input is
`ekanshkhullar/ta-hotpot-evidence-input-c2181602781b`, canonical SHA256
`c2181602781b70487c0286f2326f21488985f53cecc47d936b6e515c7e047ee2`.
All large files, logs and outputs stay in
`/data/TA_Project/scratch/hotpot-repair/evidence-selection-v1` through the workspace
scratch link. The internal diagnostic cap is 2,700 seconds and notebook cap is
3,600 seconds. There is one submission and one estimated-finish review, with no
automatic retry or periodic monitor. The finish automation deletes itself after
terminal review. Unrelated automations remain unchanged.

Kaggle accepted `ekanshkhullar/ta-hotpot-repair-evidence-selection` version 1 at
20:10:48 IST on 5 November. Accepted evidence-selection source SHA256:
`ec01fd41310644befda7cc6246cfdff1fb2035a4501384c9867937fa1a6492a7`.
The pulled remote source exactly matches the frozen build. Notebook and input
are private. Startup throughput moved the sole estimated-finish review from
20:40 to 20:30 IST on 5 November. The run completed, its exact accepted version
was collected, and the independent review passed. The completed review automation
was deleted; unrelated automations remain unchanged. There was no duplicate
launch or periodic check.

The retained terminal review command is:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu \
  scratch/hotpot-repair/venv/bin/python \
  scratch/hotpot-repair/evidence-selection-v1/review.py \
  --expected-source-hash ec01fd41310644befda7cc6246cfdff1fb2035a4501384c9867937fa1a6492a7
```

### Verified evidence-selection results

All three arms scored **53/128 (41.41%)**, with exactly the same correct question
IDs. Every pairwise packing comparison has zero gained and zero lost answers.
The paired EM difference is 0 percentage points; the empirical 2,000-resample
bootstrap interval is [0, 0] because every observed paired binary difference is
zero. This degenerate interval does not establish population equivalence or rule
out effects on unseen questions. The earlier SFT192 score of 51/128 used different
questions and a different corpus, so it is not evidence of a two-answer gain here.

| Arm | Correct / 128 | Searched questions / calls | Second searches | Initial complete support | Final complete support | Correct with final complete support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefix | 53 | 39 / 39 | 0 | 35 | 48 | 27 |
| Search windows | 53 | 39 / 39 | 0 | 35 | 48 | 27 |
| All windows | 53 | 36 / 36 | 0 | 37 | 50 | 29 |

All 128 fresh annotations are valid for literal support summaries. Using the
baseline's common initial-support strata, every arm scores 21/35 when support
was initially complete and 32/93 when it was incomplete. The all-windows arm's
two additional fully supported questions were already answered correctly by
prefix: `5ac51e645542994611c8b3b8` (Pan-Africanism) and
`5ac12cb45542994d76dccd97` (Credit Union Christmas Pageant). Their added evidence
did not repair an error.

The intervention was exercised, but search-only exposure was narrow. Search
windows moved five document windows and changed five of the 39 search
observations after the 256-token cap. No queries changed, one prediction string
changed, and no EM changed. All windows changed initial evidence on 34 questions
through 41 moved document windows. It moved seven search-result windows; six
changed the actual observations, with the remaining change clipped by the
observation budget. Six query lists, 12 prediction strings and 14 sampled action
streams changed, without changing correctness. These results do not show that
passage selection in general is ineffective.

| Arm | Initial prompt tokens | Search observation tokens | Sampled action tokens | Maximum prompt / observation / history |
| --- | ---: | ---: | ---: | --- |
| Prefix | 46,930 | 9,685 | 1,617 | 504 / 256 / 706 |
| Search windows | 46,930 | 9,684 | 1,618 | 504 / 256 / 706 |
| All windows | 46,912 | 8,972 | 1,623 | 504 / 256 / 710 |

These are primary-trajectory totals, excluding controls and reload. All windows
used three fewer search calls and 713 fewer observation tokens, but realized
lengths and window-selection cost differ. This is a descriptive efficiency
signal, not a matched-compute or latency result. Every stored trajectory stopped
with an answer: there were no search-budget, history-budget, generation-budget or
malformed-action stops. There are 384 primary trajectories, 128 reloads and 114
generated distractor branches, for 626 generated trajectories. Reused no-search
controls bring the stored row count to 896.

Search evidence remained useful in all arms. Real evidence scored 53/128 versus
45/128 with matched-length unrelated corpus observations. The same eight IDs
benefited and none regressed in every arm; the full-split real-minus-distractor
difference is +6.25 percentage points, descriptive 95% paired interval
[+2.34, +10.94]. On naturally searched questions the differences are +20.51
points [10.26, 33.33] for prefix and search windows (n=39), and +22.22 points
[8.33, 38.89] for all windows (n=36). Different searched subsets prevent treating
the latter conditional difference as an improvement over prefix. These controls
measure the trajectory after evidence replacement, not each query's separate
causal effect. Exact benefited IDs are retained in the review artifact.

Actual prefix and search-windows trajectories expose 167 supporting-fact
occurrences initially and 185 by the end. Searches add support on 18 questions
and complete it on 13. All windows exposes 171 initially and 188 finally, adds
support on 17 questions and completes it on 13. The offline calculation that
keeps prefix's generated queries fixed separates query changes from packing:

| Packing with baseline queries | Visible fact occurrences | Complete support / 128 | Questions gaining / losing facts against prefix |
| --- | ---: | ---: | ---: |
| Prefix | 185 | 48 | 0 / 0 |
| Search windows | 185 | 48 | 0 / 0 |
| All windows | 189 | 50 | 5 / 1 |

The latter adds five and loses one fact occurrence. Its 189 visible occurrences
differ from the actual all-windows trajectory's 188 because generated queries
changed. This is a labeled offline coverage calculation; it generates no new
answers and establishes no accuracy gain.

The independent reviewer matched all 20 returned source files to the frozen
build, recomputed the source and canonical input digests, checked manifest
configuration and fresh-split reconstruction, and found no local source
differences. It verified exact snippets, prompt and observation tokens, masks,
raw EM, first-action identity for search windows, BM25 scores and inherited ties,
unchanged adapter files and runtime tensors, zero optimizer updates and no
optimizer artifacts. All 128 fresh-base prefix reload histories match exactly.
The diagnostic took 456.75 seconds on a Tesla T4. Reserved audit and final
questions remained unscored.

### Failure census and next decision

Before another packing change, the retained offline census tests the premise
that relocating windows within the same three documents reaches enough missing
support to improve answers. It assigns each annotated fact occurrence to one
exclusive category, checking both initial and searched document titles:

| Baseline fact category | All 128 questions | The 75 incorrect answers |
| --- | ---: | ---: |
| Initially visible | 167 | 87 |
| Added by search | 18 | 9 |
| Supporting document never selected | 72 | 54 |
| Supporting sentence beyond selected body prefix | 31 | 18 |
| Lost only to observation cap or absent from corpus | 0 | 0 |

Of 103 missing fact occurrences overall, 72 are in unselected documents. On
incorrect answers, 54 of 72 missing occurrences are in unselected documents.
For queries already used, a supporting title appears somewhere in the top 20
for 51 of those 72 occurrences overall, including 36 occurrences across 32
incorrect questions. This uses gold titles only as an offline rank diagnostic:
it is neither an implemented reranker nor a promise to repair 32 answers.
Separately, 21 answers are incorrect despite complete literal support. That
requires inspecting answer selection and reasoning; it does not establish an
intrinsic model-capacity ceiling.

Keep prefix as the reference and do not expand RL or train from this neutral
packing result. A better next candidate is a frozen, bounded document-selection
comparison that selects three passages from a wider candidate pool under the
same final budgets, alongside inspection of the 21 fully supported errors.
Any selection rule must be frozen without answer labels and checked for both
retained answers and useful evidence. These fresh questions have now been
inspected; another confirmatory comparison needs a newly frozen development
split while preserving reserved tests. No follow-up campaign was launched in
this scheduled review.

The compact retained record is
`artifacts/hotpot_evidence_selection_review.json`. Raw outputs, provenance,
`paired-evidence-cases.json`, `supplement.json` and `failure-census.json` remain
under `scratch/hotpot-repair/evidence-selection-v1/`. The offline calculations
can be reproduced with the run's `inspect_results.py` and `failure_census.py`
using the retained Python environment and accepted returned sources. These are
single-checkpoint development findings, with descriptive intervals and no
multiple-comparison adjustment, not a deployment, reserved-test or historical
9B result.

## Frozen top-20-to-3 document selection

The next authorized comparison retains SFT192, the production tool prompt and
96-token body prefixes. It changes document selection, with zero optimizer
updates. The previous window comparison found no EM gain and affected only five
search observations in its primary arm. Its offline missing-support census
motivates testing a wider document pool; it does not establish a reranking gain.

The rule is fixed before fresh model outputs. BM25 provides a pool of 20
documents. The control's exact top three, including tied choices, lead that
pool. Remaining candidates follow decreasing full-corpus BM25 score, with
corpus order resolving ties. The selector retains the first document. It chooses
two more greedily, in selection order, using this objective for candidate rank r:

```text
0.75 * newly covered query-term IDF / total query-term IDF + 0.25 / r
```

Terms are the union of the original question and current query, after the
existing tokenizer and fixed stopword removal. IDF uses public-corpus body-text
document frequencies. Only candidate titles and the exact first 96 body tokens
contribute coverage. Earlier selections remove already-covered terms from the
next marginal score. A zero denominator gives zero coverage contribution.
Score ties prefer the earlier candidate rank. Sorted terms and stable summation
keep floating-point choices independent of Python hash order. These fixed
coefficients are an experimental rule, not a learned optimum. Answer labels,
support annotations, teacher queries and fresh performance never enter it.

| Arm | Initial documents | Search-result documents |
| --- | --- | --- |
| `prefix` | Existing BM25 top three | Existing BM25 top three |
| `search_documents` | Same as prefix | Top-20-to-3 rule |
| `all_documents` | Top-20-to-3 rule | Top-20-to-3 rule |

The primary contrast is search documents minus prefix. Its complete initial
prompt and first action must match prefix, preserving no-search trajectories.
The secondary all-documents arm can change the initial answer or query choice.
Each selected body remains its original prefix; no window selection, concise
answer instruction, learned reranker or answer-extraction change is included.
All arms retain greedy decoding, at most two searches, 96 action tokens per
turn, 256 observation tokens, 768 prompt tokens and 1,536 history tokens. These
are equal maximum budgets. Candidate-scoring compute and realized lengths can
differ, and observation truncation can hide a selected third document.

Another 128 questions are frozen from the pinned Hotpot train stream, excluding
1,512 prior or reserved IDs and 584 available normalized question hashes.
Selection keeps the first unseen questions and shuffles them with seed 2042.
It does not filter by answer, annotation eligibility or model performance.
An independent stream scan reproduces the exact parsed rows. A child process
flushes its completed records before exiting to avoid the earlier native-reader
finalizer hang. The notebook itself reads frozen JSON. Original audit and final
questions remain unscored. All 128 questions stay in accuracy comparisons;
invalid annotations affect support summaries only.

Fresh-question SHA256:
`a2115dbce02d5d49ef79943de5c78f45f795451fd247424eb29314f028fb9c43`.
Fresh public contexts augment the previous corpus identically across arms to
7,512 documents, with no conflicting texts for repeated titles. The previous
53/128 result used different questions and a different corpus and is not this
split's baseline. SFT192 retains adapter-file SHA256
`acb060d5dfce7f9ccbef40e6ebf5d837b218e635828d7918e3a960d1747a4618`
and runtime tensor hash
`47ea0d4787c8def7778d75f8ba6b5f7d486e6bcb46ed56f85d4a5a927fbc13e2`.

The real-tokenizer plan changes initial documents for 85 questions and 138
document slots while preserving every first document and body prefix. Maximum
prompt length is 458 tokens, within the complete action and observation
allowances. Its SHA256 is
`77d2d275f5583ccb3a54864b8c9fc399bc4a832c1338df5e82db1640be5c250d`.
Separate hash-seed 1 and 987654 processes reproduce it. All 160 project tests
pass, including real tiny-Qwen execution, unchanged weights, forbidden optimizer
construction, independent objective arithmetic, hidden-body exclusion, shared
initial actions and tamper rejection. The previous full evidence comparison
still audits under the shared code. Real SFT192 checks reproduce a historical
trajectory, exercise all three fresh arms on an ID-selected question, and
exercise a known historical searched question in all arms. The retained
provenance review passes its end-to-end self-test on actual tiny-model outputs.

The runner reuses the existing evidence experiment rather than copying its
trajectory and audit code. It generates 384 primary trajectories, matched-length
unrelated-corpus controls when each arm searches, and 128 exact fresh-base
prefix reloads. No-search controls reuse their exact trajectories. The reviewer
reconstructs every candidate pool, selection step, final prefix, mask, query,
observation and original EM score. It verifies all cached BM25 choices including
ties, unchanged adapter files and state, zero updates, absence of optimizer
artifacts and exact baseline reload. It reports gained and lost answer IDs,
paired intervals, useful-search controls, stops, actual token use, selection
exposure and literal support gained and lost. Common strata use baseline
initial support, and an offline calculation keeps baseline queries fixed.
Neither extra support nor fewer searches alone qualifies as an accuracy gain.

Account 1, `ekanshkhullar`, had the most available GPU quota at selection, 29.46
hours. The private input is
`ekanshkhullar/ta-hotpot-document-input-974e1bc037cf`, canonical SHA256
`974e1bc037cfa784c08295dae532a80396468f0f2fe7e5d39eb7924b8ffc1807`.
Kaggle accepted private notebook
`ekanshkhullar/ta-hotpot-repair-document-selection` version 1 at 21:03:40 IST on
5 November 2026. Accepted source SHA256:
`dc36457cde974477632786297f3c177c50c44d6ba2d34651ed919f88295909ac`.
All run records, downloads and large outputs stay under
`/data/TA_Project/scratch/hotpot-repair/document-selection-v1` through the
workspace scratch link. The internal cap is 2,700 diagnostic seconds and the
whole-notebook cap is one hour. There was one submission and one estimated-finish
review at 21:20 IST on 5 November, moved from 21:25 using actual throughput.
The kernel completed, exact version 1 was collected and independent review
passed. The completed `review-hotpot-frozen-document-selection` automation was
deleted. Unrelated automations remain unchanged. The remote source exactly
matches the frozen build, and both notebook and input privacy are verified.
No automatic retry, training, deployment or RL
expansion is authorized by this comparison. These remain small-model
development findings, not reserved-test or historical 9B claims.

### Document-selection terminal review

Use account 1 for this exact notebook version. Read the run's `checks.json` for
the current estimate and automation ID. Prefix remote commands with
`PYTHONPATH=/data/TA_Project/scratch/hotpot-repair/document-selection-v1/network-ipv4`.
The retained helper forces IPv4 only for Kaggle API and Google upload hosts and
preserves TLS verification. Check status with the wrapper's `status` action.
Bound the selector's `kernels logs OWNER/SLUG --follow` to 25 seconds and retain
stdout. A running status alone does not establish evaluation progress. Estimate
remaining time from actual arm counts and elapsed diagnostic seconds. If still
healthy, update the same finish review with a buffer and save the estimate.

On a terminal state, collect the exact accepted version with:

```sh
PYTHONPATH=/data/TA_Project/scratch/hotpot-repair/document-selection-v1/network-ipv4 \
  python3 scripts/hotpot_kaggle.py collect --account 1 \
  --directory scratch/hotpot-repair/document-selection-v1
```

Diagnose local transfer failures separately from notebook failure. Use a PTY if
needed; a download error never justifies resubmission. Preserve exact errors,
logs and partial outputs. Then run:

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu \
  scratch/hotpot-repair/venv/bin/python \
  scratch/hotpot-repair/document-selection-v1/review.py \
  --expected-source-hash dc36457cde974477632786297f3c177c50c44d6ba2d34651ed919f88295909ac
```

This wrapper checks all 20 returned source files against the frozen build,
recomputes the complete source and input digests, compares manifest configuration
and imports the accepted auditor. It retains local-source differences and checks
the preflight plan hash. It saves `artifacts/hotpot_document_selection_review.json`
and readable `paired-document-cases.json`. Report all-arm EM, answer gains and
regressions, intervals, search and second-search counts, budget stops, observed
document changes, realized tokens, real-minus-distractor effects and support
coverage, including common baseline strata and fixed-query coverage.

Update this implementation record and `checks.json` only from verified outputs.
Different generated queries and searched subsets limit causal attribution. The
evidence intervention measures whole trajectories after replacement. Paired
intervals are descriptive, without multiple-comparison adjustment. Delete the
completed review automation through `automation_update` after terminal review,
preserving unrelated automations. Terminal failure gets diagnosis and preserved
outputs, not an automatic replacement run.

### Verified document-selection results

The primary search-only selection arm scores **50/128**, identical to prefix,
with zero gained and zero lost correct answers. Changing initial selection as
well scores **51/128**, with seven gains and six regressions. Its paired
difference is +0.78 percentage points, with a descriptive 95% paired bootstrap
interval of [-4.69, +6.25] points. That does not establish an accuracy improvement.
All documents minus search documents has the same contrast because the primary
arm retains the baseline's exact correct-ID set. The search-only comparison's
empirical interval is [0, 0] because every paired binary difference is zero;
this does not establish equivalence on unseen questions. All intervals use
2,000 resamples without multiple-comparison adjustment.

| Arm | Correct / 128 | Searched questions | Calls | Second searches | Initial complete support | Final complete support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefix | 50 | 39 | 40 | 1 | 42 | 50 |
| Search documents | 50 | 39 | 40 | 1 | 42 | 50 |
| All documents | 51 | 23 | 23 | 0 | 49 | 54 |

All 128 annotations are eligible for literal support summaries. The all-documents
arm's 17 fewer calls are a descriptive efficiency signal. The experiment does
not match compute or establish a latency gain. The previous split's 53/128
must not be compared as an accuracy decline or improvement on these questions.

The document rule was exercised. Search documents changes 19 of 40 actual
observations across 19 questions. Sixteen changes replace document membership
and three only reorder the same three documents. Query lists remain identical
to prefix, and four prediction strings change without changing original EM.
Every annotated final fact set also remains identical to prefix. This result
is more informative than an intervention that never changes observed evidence,
but it does not show that every document-selection method would fail.

All documents changes 85 initial lists. Seventy-four change membership and
11 only reorder existing documents. There are 83 newly included document
occurrences and 138 changed document slots. In its own searches, 15 observations
change, ten through membership and five through ordering. Twenty-seven query
lists and 36 prediction strings differ from prefix. This arm mixes document
membership, order and downstream policy changes; the experiment does not
separate their individual causal contributions.

| Arm | Initial prompt tokens | Observation tokens | Sampled action tokens | Maximum prompt / observation / history |
| --- | ---: | ---: | ---: | --- |
| Prefix | 47,356 | 9,836 | 1,640 | 458 / 256 / 917 |
| Search documents | 47,356 | 9,859 | 1,638 | 458 / 256 / 917 |
| All documents | 47,931 | 5,673 | 1,457 | 458 / 256 / 701 |

These totals cover primary trajectories only. There are 384 primary trajectories,
128 fresh-base reloads and 101 generated evidence-control branches, giving
613 generated trajectories. Exact reused no-search controls bring the stored
row count to 896. All 896 stop with an answer. No search, context, generation
budget or malformed-action stop explains the result.

Real search evidence helps some answers. Prefix and search documents each score
50 with real observations and 45 with matched-length unrelated observations.
The same five questions benefit and none regress. The full-split paired effect
is +3.91 points [0.78, 7.81]; on their 39 searched questions it is +12.82 points
[2.56, 25.64]. All documents scores 51 versus 47, with five helped and one harmed
question. Its full-split effect is +3.13 points [-0.78, 7.03]; on its 23 searched
questions it is +17.39 points [0.00, 34.78]. Different searched subsets prevent
claiming stronger search utility from the latter conditional percentage.
The controls measure whole trajectories after evidence replacement, not each
query's separate causal effect.

Prefix and search documents expose 180 annotated fact occurrences initially and
195 finally. Searches add support on 13 questions and complete it on eight.
All documents exposes 193 initially and 205 finally, adding support through
search on ten questions and completing it on five. Against actual prefix
trajectories, its final evidence gains 25 fact occurrences and loses 15.
Twenty questions gain some facts and 12 lose some, with one question in both
groups. Thirteen questions gain complete support and nine lose it, giving the
net four-question increase in final completeness.

| Packing with baseline queries held fixed | Visible fact occurrences | Complete support / 128 | Fact occurrences gained / lost | Questions gaining / losing facts |
| --- | ---: | ---: | ---: | ---: |
| Prefix | 195 | 50 | 0 / 0 | 0 / 0 |
| Search documents | 195 | 50 | 0 / 0 | 0 / 0 |
| All documents | 208 | 56 | 23 / 10 | 20 / 8 |

The fixed-query calculation generates no answers. Its 208 visible facts and
56 complete questions differ from actual all-documents outcomes, 205 and 54,
because the model changes or skips queries. Neither calculation establishes
that the selected facts were understood or sufficient for the original EM.

Common strata use prefix's initial evidence, keeping the same questions across
arms. All arms score 25/42 on initially complete support. On the 86 initially
incomplete questions, prefix and search documents score 25, and all documents
scores 26. Each arm still has 22 incorrect answers with complete final literal
support, although their identities differ. Among the 89 questions making no
search in either prefix or all documents, three answers improve and three
regress, for zero net change and a paired interval of [-5.62, +5.62] points.

The retained readable cases include all seven gained and six lost IDs, raw
predictions, query lists and support-completion flags. Gains include the
Corydalis/Cedrus classification answer changing from `scientific` to `genus`.
Regressions include `Johnny English Reborn` changing to the song title
`Can't Go Back`, despite newly complete literal support. Exact answer form also
matters: `1400` becomes the accepted `1400 mi` in one gain, while `Yakshagana`
becomes the incorrect `Yakshagana artist` in one loss. The original EM and
answer parsing remain unchanged; no alternative scoring is used to select a
winner.

The provenance wrapper verified all 20 returned files against the frozen build,
the complete source digest, canonical input checksum, manifest, initial plan
and independent fresh-split reconstruction. It imported the accepted auditor
and found no local-source differences. Candidate pools, greedy scores, tied
retrieval choices, selected prefixes, observations, masks, raw EM and stops
reconstruct exactly. Adapter files and runtime state are unchanged, there are
zero optimizer updates and no optimizer artifacts, and all 128 fresh-base
prefix histories replay exactly. The diagnostic took 488.89 seconds on a
Tesla T4. Reserved audit and final questions remained unscored.

Keep prefix as the reference. The primary intervention added no annotated
support or correct answers. The secondary intervention shows both opportunities
and substantial answer churn, with an uncertain one-answer net gain. The
follow-up case diagnosis below inspects all seven gains and six losses before
another selection rule or training run.
The 22 fully supported errors also need reader-level diagnosis; literal support
does not establish an intrinsic capacity ceiling. More lexical diversity or
fewer searches alone is not a reason to promote this rule or expand RL.
No follow-up campaign was launched during this review.

The verified record is `artifacts/hotpot_document_selection_review.json`.
Raw outputs, source provenance, `paired-document-cases.json` and `supplement.json`
remain in `scratch/hotpot-repair/document-selection-v1`. Its retained
`inspect_results.py` reproduces the additional membership, ordering, token and
coverage summaries from audited trajectories without model inference.

### Diagnosis of the seven gains and six regressions

The offline review reconstructs the actual initial evidence, decoded search
observations and actions for all 13 changed cases. It verifies frozen source
and input provenance, recalculates original EM for all 128 pairs, and checks
every annotated sentence against observed text. It distinguishes a document
never received from text beyond a body prefix or an observation cap. Quoted
observations in the reviewed notes are asserted against the saved evidence.
There are no new model outputs, optimizer updates, prompt changes or score
changes. Prefix remains the reference.

The premise under examination is that greater lexical term coverage preserves
answer-bearing evidence and improves answer selection. The census does not
support treating that premise as a general rule. Three regressions retain a
direct answer-bearing relation, two changed cases concern answer form, and
one gain changes only initial document order. These descriptive tags overlap.
This is an outcome-selected case review, not a failure-frequency estimate for
the whole development set or proof of independent causal mechanisms.

| Case | Original prediction to selected-documents prediction | Observed evidence and diagnosis |
| --- | --- | --- |
| Corydalis / Cedrus, gained | scientific to genus | Both plant definitions are newly included and explicitly say genus. This is a concrete evidence-acquisition success. |
| Foo Fighters award, gained | Billboard 200 to Grammy Award | The new All My Life passage connects the album to the Grammy. The treatment has both links initially and skips an unhelpful search. |
| Hit Parader, gained | Billboard to Hit Parader | The new magazine definition matches the dates and type. The compilation-album bridge remains absent, so full annotated completion would undercount this useful acquisition. |
| Ima Robot / Of Montreal, gained | no to yes | Prefix sees both band definitions but answers incorrectly. Treatment changes its query and answers correctly while never seeing the Of Montreal definition. This is not an improved support-retrieval success. |
| Aurela Gaçe event, gained | Festivali i Këngës to Kënga Magjike | The biography is removed and the target event definition added. The baseline biography says she won both events, making the broad question ambiguous in the supplied context. Original EM stays unchanged. |
| Doloroso mileage, gained | 1400 to 1400 mi | Both prompts retain identical route and mileage passages. An irrelevant third document changes. This is answer-span sensitivity, not acquisition of a new number. |
| Aşiyan / Sultan Ahmed, gained | no to yes | Only the order of the same initial documents changes. Body texts, query and returned observation tokens are identical. Both location facts are visible. This observed pair isolates an initial-order change from document acquisition. |
| James Agee / Nelly Sachs, lost | no to yes | Treatment removes Sachs initially and changes two person searches to one Agee search. Neither arm sees the required award sentences. Agee's text stops at `posthumous 19`, before `1958 Pulitzer Prize`. Baseline correctness is not proof of a grounded negative answer. |
| Zaalima film, lost | Raees to Yeidhavan | The exact song-to-Raees and writer relations remain unchanged. A new film matches generic year, crime and action terms and becomes the incorrect answer. The correct relation was not removed. |
| Cetera / McKinnon, lost | yes to no | The Cetera biography is removed, but its replacement still calls him a former Chicago bassist who left the band. McKinnon's founding-membership statement remains. Literal annotation loss overstates the loss of the relevant relation; query choice and reader integration also change. |
| John Laurens production, lost | Hamilton to Waiting for Godot | Fisher's exact role sentence is beyond the prefix in both arms. The helpful Anthony Ramos / John Laurens / Hamilton passage remains. A newly added passage about a different actor supplies the wrong production. Retained partial evidence is not a complete chain about Fisher. |
| Karanth art form, lost | Yakshagana to Yakshagana artist | The biography still names Yakshagana. Treatment skips the supporting theatre search and copies a larger answer span. A Barry Van Dyke passage enters through the generic term `makeup`. |
| Primal Scream film, lost | Johnny English Reborn to Can't Go Back | The correct film definition remains first. Adding the song leads to a wrong requested entity type. The unannotated song-to-film bridge sentence is clipped beyond 96 tokens despite complete annotated support. |

Useful acquisition explains three observed gains: genus, the Grammy and the
magazine definition. It does not explain all seven. Two gains add complete
annotated support, one loses complete support, two remain incomplete and two
remain complete. Among six losses, three remain incomplete, two lose complete
support and one gains complete support. These transitions rule out using literal
completion alone as the repair target.

The Johnny English case needs particular care. The annotations identify the
sentence saying Can't Go Back is a Primal Scream song and the film's definition.
They omit the sentence explicitly linking the song to the film. That linking
sentence exists later in the public source paragraph but is absent from the
model's 96-token prefix. Complete annotated support therefore does not guarantee
a complete reasoning chain. The wrong song answer still contradicts the requested
film type while the matching film description remains visible. Both observations
matter; labeling it only retrieval failure or only reader failure would discard
evidence.

The selector's greedy term objective explains why apparently irrelevant material
enters: `2017`, `crime` and `action` select Yeidhavan; `production` selects Matthew
Schechter; `makeup` selects Barry Van Dyke; and `win` selects a tennis result in
the Aurela question. These matches come from the recorded public-text score,
not answer leakage. The rule maximizes marginal words rather than checking
whether they participate in the question's relation. Keeping the top-ranked
document does not prevent the remaining context from changing answer selection.

The next measurement should isolate reader sensitivity before introducing
another document selector or training objective. A bounded frozen comparison
can preserve the exact baseline document membership and text while changing
only document order under the production prompt. It should report original EM,
gains and losses, search choices and useful-evidence controls across the full
development split. The 13 inspected cases are debugging examples, not an
independent test or a training set. Any later supervised repair must use
training-only examples with varied evidence order, distractors and answer spans,
and compare against ordinary SFT with retained broad skills. Its benefit remains
untested. No new inference campaign or schedule was created for this diagnosis.

The rerunnable extractor is `scripts/diag_hotpot_cases.py`. The compact reviewed
artifact is `artifacts/hotpot_document_case_diagnosis.json`; it separates computed
facts from analyst interpretation and stores input, script and raw-file hashes.
Full observed passages, source supporting paragraphs, selection steps and
per-sentence visibility remain in the run's `case-evidence.json` and
`case-evidence.txt`. Reviewed notes are in `case-annotations.json`.

```sh
PYTHONPATH=src USE_TF=0 USE_FLAX=0 JAX_PLATFORMS=cpu \
  scratch/hotpot-repair/venv/bin/python scripts/diag_hotpot_cases.py \
  scratch/hotpot-repair/document-selection-v1 \
  --annotations scratch/hotpot-repair/document-selection-v1/case-annotations.json \
  --report artifacts/hotpot_document_case_diagnosis.json
```

## Qwen3.5 evidence access before post-training

The user authorized the staged repair on 10 November 2026. The first stage freezes
a fresh development split and compares evidence access without optimizer updates.
The accepted Qwen3.5-9B baseline remains unchanged at 66/128 on its previous,
reused development questions. That score is not the baseline for this fresh split.
The older Qwen2.5 adapters and all accepted notebooks remain unchanged.

The implementation and run records are in
`scratch/hotpot-repair/qwen35-evidence-access-v1`, under `/data/TA_Project`.
`src/posttrain/rl/access.py` provides the label-free selector and deterministic
fresh-question selection. Preparation verifies the accepted 9B parent's complete
source and input digests before reusing its trajectory and model-loading code.

The frozen input contains 128 unseen Hotpot training-source questions, excluding
1,640 prior or reserved IDs and known normalized-question duplicates. Selection
does not inspect answers, annotation validity, or model performance. The pinned
Parquet shard is downloaded to `/data`, avoiding the earlier streaming-reader
shutdown problem. A separate loop reconstructs the exact selected rows. Public
contexts augment the corpus from 7,512 to 8,754 documents for every arm. Existing
document text wins title conflicts. Reserved audit and final questions remain
unscored and their answer labels are absent from this input.

Three frozen arms retain the production tool instruction and the same BM25 top
three documents for a given query. `prefix` preserves the legacy prefix text.
`search_full` preserves the initial prompt and first generated action, then selects
query-focused windows from full document bodies for search observations.
`all_full` also selects windows for initial evidence. Selection uses only public
document text, the question, and the current query. IDF terms have stable summation
order. The unchanged legacy text wins score ties. Each replacement stays within
that document's legacy-prefix token count under the Qwen3.5 tokenizer.

All arms use the pinned official Qwen3.5-9B checkpoint in FP16, thinking disabled,
greedy decoding, 512 action tokens, two searches, 256 observation tokens,
768 prompt tokens, and 3,072 history tokens. Budget maxima match, while realized
text lengths and compute can differ. Eight previous no-search production cases
must replay exactly. Each arm has matched-length distractor branches when it
searches and eight fresh-base reload checks. Runtime weight hashes must match the
verified parent before evaluation and remain unchanged after evaluation and reload.
The internal comparison cap is 9,000 seconds and the notebook cap is 10,800 seconds.

The real-tokenizer packing plan changes 31 initial packs and has a maximum prompt
length of 480 tokens. Its SHA256 is
`25c9d066326e2b479bfcd95d1658e1c18a98d4ee6e74cb27df42663acb2d303d`.
The canonical input SHA256 is
`555bf780de449990a6a143b74d36acce693db1325c5d4938f5bab5e073ca7611`.
The fresh-question hash is
`bc6c5ff5616df4e599aa6a8af2e2a14ec848b03645f4a196082e7e0d91ec9bd8`.
All 163 project tests pass. Additional tests cover actual tiny hybrid execution,
an exercised search intervention, mask and observation tampering, frozen weights,
and returned-source provenance. A real Qwen3.5-0.8B CPU generation preflight passes
under all three arms. These are implementation checks, not 9B accuracy results.

The retained `review.py` verifies frozen source and input provenance before
importing the returned independent auditor. It reconstructs prompts, selected
windows, BM25 choices, raw scores, masks, evidence interventions, parent replays,
and fresh-base reloads. Reports include EM gains and losses with paired intervals,
search use, stops, actual tokens, support gained and lost, baseline-defined support
strata, and coverage under the baseline's fixed queries. Higher literal coverage
alone does not establish better answers.

Kaggle accepted private notebook `ekanshkhullar/ta-hotpot-qwen35-evidence-access`
version 1 at 17:33:28 IST on 10 November, through account 1. The accepted source
SHA256 is
`0806d124e1f062ac20e41ad0da43aec1c73ee9ac6d93b5761b0648022893d688`.
The pulled remote source matches the frozen build exactly. Remote notebook and
dataset metadata both verify private visibility. Direct quota inspection showed
30 GPU hours available before submission. The job initially queued for about
78 minutes, inferred from its cumulative diagnostic timing.

The 20:00 IST review observed two complete arms and 32 all-evidence questions.
It rescheduled the same finish automation to 20:45 using actual throughput.
That terminal review collected exact version 1 and passed the retained auditor
at 20:46:55 IST. Diagnostic execution took 5,932.77 seconds, about 98.9 minutes,
within the unchanged caps. Collection succeeded through the run's existing
network helper without a CDN fallback. No notebook failure marker is present.

### Verified fresh evidence-access outcomes

All 27 returned source files match the frozen build. Full source and input
digests, manifest configuration, prompt plan, BM25 rankings and ties, selected
windows, raw scores, action masks, observation histories, and matched-length
evidence controls pass reconstruction. There are no local-source differences.
Both GPUs are Tesla T4, and the model uses FP16 without CPU or disk offload.
All eight parent production replays and all 24 fresh-base reload histories match
exactly. Runtime weight hashes match the accepted parent before evaluation and
remain unchanged after evaluation and reload. There are zero optimizer updates
or optimizer artifacts. Reserved audit and final questions remain unscored.

| Arm | Correct of 128 | EM | Gained/lost versus prefix | Paired change, percentage points | Descriptive 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Prefix | 60 | 46.88% | Reference | Reference | Reference |
| Search-only full-body windows | 61 | 47.66% | 1 / 0 | +0.78 | 0.00 to +2.34 |
| All-evidence full-body windows | 62 | 48.44% | 3 / 1 | +1.56 | -1.56 to +4.69 |

All-evidence versus search-only gains three answers and loses two, net +0.78
points with interval -2.34 to +4.69. These small contrasts establish no reliable
general improvement. The earlier 66/128 baseline uses another split and is not
a paired control for these results.

| Arm | Searched questions | Calls | Second searches | Answer stops | Search limits | Completion limits | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefix | 32 | 45 | 13 | 112 | 11 | 4 | 1 |
| Search-only windows | 32 | 44 | 12 | 113 | 10 | 4 | 1 |
| All-evidence windows | 30 | 41 | 11 | 111 | 8 | 8 | 1 |

All-evidence introduces four completion cutoffs and resolves none of the four
prefix cutoffs. Search-only preserves all 96 no-search prefix histories and the
first action on every question. Its complete histories match prefix on 117
questions. All-evidence complete histories match prefix on 91.

| Arm | Action tokens | Context tokens | Observation tokens | Changed initial packs | Changed search observations after cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefix | 14,440 | 55,994 | 11,147 | 0 | 0 |
| Search-only windows | 14,429 | 55,791 | 10,944 | 0 | 14 |
| All-evidence windows | 16,408 | 55,023 | 10,177 | 31 | 10 |

Query lists change on three search-only questions and 12 all-evidence questions.
The intervention was exercised, but it changes few annotated facts. All 128
questions have valid supporting-sentence indices.

| Arm | Initially complete support | Finally complete support | Searches add support on | Searches complete support on |
| --- | ---: | ---: | ---: | ---: |
| Prefix | 32 | 46 | 23 | 14 |
| Search-only windows | 32 | 47 | 23 | 15 |
| All-evidence windows | 31 | 47 | 21 | 16 |

Against prefix's final evidence, search-only gains facts on three questions and
loses facts on two, with one question in both groups. Its net gain is one visible
annotated fact. All-evidence gains facts on 11 questions and loses facts on nine,
with overlapping groups and a net gain of two facts. Holding prefix's generated
queries fixed yields two net additional facts for each treatment. This is an
offline coverage calculation without new answer generation.

On the common 32 questions with complete initial prefix support, all arms answer
the same 22 correctly. On the common 96 initially incomplete questions, correct
counts are 38, 39, and 40. The baseline-defined strata avoid comparing groups
whose membership changes with the packing rule.

Real evidence beats matched distractors by nine, ten, and seven correct answers
for prefix, search-only, and all-evidence. There are no losses in these contrasts.
The overall differences are +7.03 points with interval +3.13 to +11.72,
+7.81 with +3.13 to +12.50, and +5.47 with +1.56 to +9.38. On each arm's searched
subset, differences are +28.13 points with +12.50 to +43.75 on 32 questions,
+31.25 with +15.63 to +46.88 on 32, and +23.33 with +10.00 to +40.00 on 30.
These are whole-trajectory evidence interventions. Different searched subsets
prevent attributing their differences solely to query quality.

### Reviewed gains, regressions, and the environment decision

Every question that changes EM in any paired arm comparison has a retained
review. Interpretations are post-hoc reviewer judgments, not replacement labels.

- `5a7f6c285542994857a7673a` is the search-only gain. A Patsy Cline search now
  exposes Randy Hughes and answers after one search, while prefix exhausts its
  search allowance. All-evidence already sees the plane-owner sentence but
  debates the incomplete film/artist connection until its 512-token cutoff.
- `5ac3d1b0554299204fd21e89` is an all-evidence gain. A moved Baylor passage
  exposes the Cactus Bowl sentence. Prefix instead incorrectly reasons that a
  worse season record rules out beating Boise State head-to-head.
- `5abfa2f95542997ec76fd410` is an all-evidence answer-scope gain. The answer
  changes from the team plus league to the requested NBA league alone, without
  a change in literal supporting-fact coverage.
- `5ae09ae95542993d6555ebb3` gains official EM by reaching the Luis Alvarez
  query within two searches and answering 1968. Its annotated dinosaur passage,
  however, explicitly names historian Don Gregorio Alvarez rather than physicist
  Luis Alvarez as the namesake. The question's premise conflicts with that
  passage. Preserve the official score and flag this apparent gain for independent
  adjudication. Correct gold-answer matching and complete annotated-sentence
  visibility do not establish a correct relation here.
- `5ae1e0a65542997f29b3c159` is the all-evidence regression. The Magic Roundabout
  passage stays exact, while a moved Fiona Chalmers passage adds Ray Winstone in
  The Negotiator. The model then declines without a verification search. The
  retained film evidence was not removed. This supports a distraction and
  answer-selection hypothesis.

Retain prefix as the reference environment. Search-only packing remains a
bounded candidate with one gain and no losses, not an established replacement.
Do not adopt all-evidence packing based on its two-answer net gain, given the
uncertainty, contradictory-premise gain, and additional completion failures.
The next stage is a training-only rollout census of query decisions, reachable
evidence, answer use, and annotation quality before choosing demonstrations or
reward signals. Keep these inspected development cases out of training targets.
No training or replacement notebook is launched during this review.

The complete independent result is `verified-review.json` in the run directory.
`paired-access-cases.json` retains all paired outcomes, and
`reviewed-access-cases.json` retains the five changed cases with actual evidence,
actions, supporting sentences, and reviewer interpretations. The rerunnable
`summarize_review.py` independently rechecks raw EM and F1 on all 768 saved
primary/control rows and writes
`artifacts/hotpot_qwen35_evidence_access_review.json`. The run generated 510
trajectories including controls, parent replays, and fresh reloads. This is a
one-model development comparison with descriptive intervals and no adjustment
for multiple comparisons, not a training, reserved-test, or historical-9B result.
The finish automation was deleted after terminal review. No further checks or
new execution campaigns are scheduled by this review.

## Qwen3.5 training-only rollout census

The user authorized continuation on 21 November 2026. This stage retains the
verified prefix reference and collects training-only behavior before choosing
demonstrations or reward coefficients. Its records are in
`scratch/hotpot-repair/qwen35-training-census-v1`, under `/data/TA_Project`.
Accepted earlier experiments, presentation work, and reserved sets stay unchanged.

Preparation verifies the complete source and input digests of both the accepted
evidence-access environment and controlled-pilot training parent. It retains all
256 historical training questions in their original order. Training answer labels
are present for scoring; no development questions, development answer labels,
reference trajectories, or oracle queries are uploaded. The 1,512 remaining prior
or reserved IDs stay excluded. All
30 retained prior input records are checked for normalized-question overlap.
The public 8,754-document corpus and legacy-prefix text remain exact.

The canonical input SHA256 is
`ed9c2323b80402e0333c1eebfc697613dfe2e0e032cc54ea8187a1ff36b4b712`.
Its training-row hash is
`bc790713e0cd017ced4496e36b66d997662b0ccd906136bee5be92179a922b55`.
The pinned official Qwen3.5-9B checkpoint, FP16 loading on two T4s, production
prompt, 512 action tokens, two searches, 256 observation tokens, 768 prompt
tokens, and 3,072 history tokens are unchanged. Thinking stays disabled.

The collector first produces one greedy rollout for every training question.
It then generates matched-length corpus-distractor controls for the searched
members of 64 questions selected by ID hash before any outcomes are read.
No-search controls reuse the exact greedy history. The same 64 questions each
receive four sampled rollouts with separately frozen seeds, temperature 1,
top-p 1, and top-k 0. There are 512 primary trajectories, at most 64 additionally
generated controls, eight greedy reload checks, and four exact seeded-sample
reload checks. Weights remain frozen throughout. There are zero optimizer updates
and no development or final-test scoring. The internal cap is 10,800 seconds;
the notebook cap is 12,600 seconds.

`src/posttrain/rl/census.py` implements annotation triage, visible-fact diagnostics,
bounded public-title query probes, and offline reward-signal comparisons.
`diagnose.episode` gains an optional sampling keyword whose default preserves
the existing greedy behavior. All sampled tokens remain actions, and prompt and
retrieval tokens remain conditioning. The actual generation path and parser stay
shared. These saved rollouts diagnose the current policy. They are not reusable
on-policy RL data after a later supervised or policy update.

The independent reviewer reconstructs raw scores, prompt and observation tokens,
masks, stop reasons, full-corpus BM25 choices and stable ties, seed plans, evidence
controls, and fresh-base reloads. It checks runtime hashes against the accepted
checkpoint and rejects optimizer artifacts or held-out evaluation. It compares
within-group variation for EM, token-F1, and token-F1 with a valid-answer floor.
The floor replaces a zero F1 with 0.1 when an answer completes; it is not an
additive bonus. This is an offline diagnostic, not a trained reward or a claim
that the floor improves accuracy.

Offline query probes use only titles literally available in the question or
actual public evidence. A fixed cap of 32 candidates per question bounds the
calculation. Labels score fact gains only after candidate selection. Probes record
whether the query equals the gold answer and whether the remaining action,
observation, and search budgets permit it. They generate no model answers and
are not approved teacher targets. No candidate gain is not proof that a useful
query cannot be inferred.

Preflight finds at least one annotated supporting sentence absent from every
retained prefix on 78 training questions. All supporting indices are valid.
Seven questions contain negation or contrast in annotated support. Those are
manual-review proxies, not established wrong labels. No question is removed or
relabeled. Literal complete-sentence availability does not establish answerability.
The real-tokenizer prompt plan has a maximum length of 525 tokens and SHA256
`c3610c8d85a1928196bf42f654f3fbd85f94e4ed7f76ac54a099be3970ec7ffb`.
The sampled-question/seed plan SHA256 is
`5985915cec4db3c0b5d3d7f62ae930c550320066c60eca017c833a371999ed7d`.

All 167 project tests and three isolated execution/audit tests pass. Tests cover
actual tiny hybrid-model generation, sampled seed replay, invalid annotations
remaining in the census, exercised search/evidence controls, and rejection of
altered masks, observations, seeds, returned source, or optimizer artifacts.
A real Qwen3.5-0.8B FP32 CPU preflight audits greedy generation and repeats a
seeded sample exactly. That short preflight uses 32 action tokens; the full
production allowance is checked in every tokenizer plan. It establishes protocol
behavior, not 9B training accuracy or training memory feasibility.

The frozen notebook package contains 28 source files with source SHA256
`4c782095dfaf4a2d88776d70a835ba7041560118fb63eb6aaf5c376b6ade4ef3`.
The retained `review.py` verifies the entire accepted source and input provenance
before importing the returned auditor. It saves the complete census and verified
summary in the run directory. Subsequent SFT or RL remains conditional on this
review and a separate actual Qwen3.5 gradient, adapter, and memory preflight.

Kaggle accepted private notebook `ekanshkhullar/ta-hotpot-qwen35-training-census`
version 1 at 23:25:51 IST on 21 November 2026, through account 1. Direct quota
inspection showed 30 GPU hours before submission. The pulled remote source
matches the frozen build exactly, and notebook and input metadata both verify
private visibility. The notebook completed in 8,349.92 diagnostic seconds
(139.2 minutes), within both execution caps. At the 02:40 IST review on
22 November, its terminal status was COMPLETE. Exact version 1 was collected
without a replacement submission or output-routing fallback.

### Verified training census results

The independent review passed at 02:43 IST on 22 November. All 28 returned source
files match the accepted build, with no local-source differences. Full source and
canonical-input digests, configuration, masks, raw scores, public BM25 choices and
ties, seed plans, evidence controls, and parent/runtime weight hashes pass. All
parameters remained frozen; eight greedy and four seeded sampled fresh-base
reload histories match exactly. There are no optimizer artifacts or failure
markers. The run made zero optimizer updates and evaluated zero development or
final questions.

| Measure | Greedy, all 256 training questions | Sampled, four episodes on each of 64 fixed questions |
| --- | ---: | ---: |
| Correct episodes, original EM | 121/256 (47.27%) | 105/256 (41.02%) |
| Questions/episodes making a search | 63 | 68 |
| Search calls | 86 | 89 |
| Answer stops | 225 | 213 |
| Search-limit stops | 19 | 14 |
| Completion-limit stops | 10 | 26 |
| Malformed stops | 2 | 3 |
| Action tokens | 30,255 | 43,453 |
| Context tokens | 110,842 | 113,160 |

The two columns cover different question distributions. The greedy score on the
fixed 64 sampled questions is 33/64; do not interpret the table as a paired
sampling-accuracy comparison. Greedy mean token-F1 is 0.5322. Greedy decoding has
zero placeholder `query` calls and zero repeated normalized queries, but three
repeated observations. Sampling has five placeholder calls and one repeated
normalized query. Query syntax is therefore usable in the reference policy,
while sampled exploration still needs monitoring.

Real retrieved evidence scores 33/64 against 27/64 under matched-length unrelated
evidence: six gains, no losses, +9.375 percentage points with a descriptive 95%
paired bootstrap interval of +3.125 to +17.188 points. Only 13 of those questions
actually searched; their difference is +46.154 points, interval +15.385 to +76.923.
The other 51 controls reuse exact no-search histories. This measures whole
trajectories after the first evidence replacement, not each query's effect.

### Evidence access, answer selection, and training-target quality

Literal complete support rises from 64 to 91 questions. Forty search calls add
annotated facts on 39 questions, but 22 answers remain wrong despite added facts.
There are 129 incomplete-support questions with no search: 78 wrong and 51
correct. Forcing all 129 to search would put those 51 retained answers at risk.

The final missing-support census contains 87 sentences absent from every retained
prefix, 130 in unselected documents, and one selected-document prefix gap. None
is attributed solely to the final observation cap. These are complete-sentence
proxies, not proof that an answer was unavailable or impossible to infer.

The 1,196 bounded public-title probes identify 45 questions where a non-answer
query could add an annotated fact within the remaining budgets. Of these, 29 are
currently wrong and 27 of those make no actual search. A single probe completes
literal support on 37 questions, including 24 currently wrong. These are offline
opportunities, not generated answers, approved teacher traces, or promised gains.

All 27 failures with complete visible support have retained case reviews:

- 21 primarily raise answer-form, alias, specificity, explanation, or caveat
  concerns. This classification does not award semantic credit or prove all 21
  correct. Official EM remains unchanged.
- Two select the wrong attribute or entity: publication frequency instead of
  publication format, and parent company instead of the named publisher.
- Two exhaust searches despite already having complete literal support.
- One compares canal length with the length of levees/floodwalls lining canals;
  the measurement scope needs adjudication.
- One yes/no question about whether George Avakian and Bobby Managoff are both
  record producers has a wrestler's biography as its gold answer
  (`5a7a1bb25542996a35c170d2`). The model answers No. This question/answer-type
  mismatch must be adjudicated before teacher construction.

The seven lexical negation/contrast flags do not establish contradicted gold
labels. They include titles, not-for-profit descriptions, and qualifications
unrelated to the requested relation. No question was removed or relabeled.

### Reward diagnostics and the next implementation gate

EM varies within 18/64 sampled groups; 28 groups are all incorrect and 18 all
correct. F1 varies within 29 groups, distinguishing 12 groups tied under EM.
One EM-variable date-format group becomes flat under F1, so F1 does not preserve
every strict-EM distinction. Evidence progress varies in 11 groups, including
four EM-flat and two F1-flat groups.

The valid-answer floor creates variation in 36 groups, including seven tied under
F1, but reverses five pairwise F1 rankings across three groups. Do not choose that
floor merely because it activates more groups. F1-only versus EM is a justified
later controlled reward comparison; these offline signals establish no learning
benefit. Keep original EM as the accuracy metric.

Retain prefix as the reference. Before training, verify actual Qwen3.5 gradients,
adapter save/reload, and memory feasibility. A subsequent bounded comparison
should retain broad ordinary-SFT replay and test a small, verified component for
selective bridge-query initiation and canonical answer/attribute selection, with
shared starting weights and controls. Do not repeat the earlier narrow
16-question training recipe, force search on every incomplete-support case, or
turn the two disputed annotations into automatic teaching targets. No SFT, RL,
new model generation, label change, or replacement campaign was launched during
this terminal review.

The full result is `verified-review.json`; `reviewed-training-cases.json` retains
all 27 complete-support failures, seven lexical-flag reviews, and reward-ranking
exceptions. The rerunnable post-hoc `summarize_review.py` independently rechecks
EM/F1 on 588 saved rows and writes
`artifacts/hotpot_qwen35_training_census_review.json`, including review, case, and
script hashes. The run generated 537 trajectories; 51 controls reuse no-search
histories. This is training-only diagnosis, not a development/test gain or a
trained reward result. The completed finish automation was deleted; no further
checks or execution campaigns are scheduled by this review.

## Qwen3.5 adapter and memory preflight

The user authorized the next implementation on 22 November 2026. This stage
checks whether the verified Qwen3.5-9B reference can support adapter training
before choosing the next teaching mixture or reward comparison. Records remain
under `scratch/hotpot-repair/qwen35-training-preflight-v1` on `/data`.

`src/posttrain/rl/training_preflight.py` adds explicit adapters for both full and
linear attention projections and the feed-forward layers. It uses rank-eight
LoRA with alpha 16, FP32 trainable adapters, and the pinned FP16 base checkpoint.
Non-reentrant gradient checkpointing, batch size one, and AdamW at 1e-5 support
four bounded mechanics updates. The same two T4 GPUs share the model within one
process. Base placement allows at most 10 GiB per GPU, leaving room for training
activations. CPU/disk model offload and quantization remain forbidden. This
placement is a new training profile, not a continuation of an optimizer state.

The input is the unchanged private training-only census dataset with SHA256
`ed9c2323b80402e0333c1eebfc697613dfe2e0e032cc54ea8187a1ff36b4b712`.
Two verified successful, fully supported training histories are selected by
minimum SHA256 of `preflight:` plus ID within no-search and searched strata.
They contain 371 and 683 tokens, with 87 and 25 action targets. The two disputed
training targets remain excluded. Development and reserved questions are absent.
The remaining profiles prepend public conditioning tokens to the searched trace
to reach 1,536 and 3,072 tokens. These are synthetic memory checks only, not
teaching examples or evidence of task improvement.

The loss projects only action-predicting hidden states through the vocabulary
head. Its causal positions are one token before each model action. Prompt and
observation tokens remain conditioning, with no target loss. A real tiny hybrid
model test compares this projection with the full-logit objective and checks
gradients through full attention, linear attention, and feed-forward adapters.
Initial zero adapters must reproduce base scores exactly. Every update retains
unscaled gradient tensors, loss, target positions, per-device memory peaks, partial
adapters, and Adam state. The reviewer independently reconstructs masks and
gradient norms, checks actual saved Adam steps and changed adapter tensors, and
requires exact scores and short greedy output replay after a fresh base load.
Base hashes before insertion, after training, and after reload must match the
verified parent hash. Disabling the trained adapter must restore original scores.

Local checks caught PEFT 0.17.1's incompatible `HybridCache` import under
Transformers 5.3.0. A separate preflight environment now pins PEFT 0.18.1, whose
[release notes](https://github.com/huggingface/peft/releases/tag/v0.18.1) include
Transformers 5 fixes. Earlier experiment environments remain unchanged. All 168
project tests and two isolated hybrid-model execution/audit tests pass. The real
Qwen tokenizer and accepted census auditor independently verify both selected
training histories and their retrieved evidence before submission.

The weight-editing alternative was checked against the original
[Sparks of Weight-Space Programming study](https://rikiyat.github.io/blog/weight-space-programming/).
Its Qwen3.5-0.8B intervention targets a measured looping direction during long
thinking generations. The current non-thinking 9B census has mixed query,
answer-selection, and annotation failures, without evidence identifying that
same mechanism. Copying its layer edits into a different model is not supported
by these results. Retain direct editing as a separate hypothesis only after
identifying and testing a specific failure mechanism on training data.

The post-hoc `analyze_repetition.py` checks saved training actions without new
generation. An eight-word sequence appearing at least four times flags one of
the ten greedy completion-limit episodes and two of the 26 sampled ones. It also
flags one correct completed answer in each set. These lexical proxies do not
identify a looping circuit or rule out semantic repetition. Inspected cutoffs
include prolonged evidence deliberation and missing-fact uncertainty, so token
cutoffs alone do not justify copying an anti-loop weight edit. The complete
training-only scan is retained in `repetition-review.json`.

Kaggle accepted private notebook
`ekanshkhullar/ta-hotpot-qwen35-training-preflight` version 1 at 07:14:19 IST on
22 November, through account 1 with 27.66 GPU hours available before submission.
The frozen 29-file source SHA256 is
`c01686d96351bcc714a93338becfaf45e04b9be44815a6c6ae06ec8edd8156e1`.
The run allows four updates, 2,400 internal seconds, and 3,000 notebook seconds.
Version 1 failed before optimizer construction. Its exact outputs and all 29
accepted source files were collected and verified. The runtime base hash matched
the reference, but the first selected-logit forward passed a CUDA 0 index tensor
to hidden states on CUDA 1. Accelerate moves tensor keyword arguments to the
dispatch root, which differs from the final hidden-state device in this profile.
No update log, optimizer state, or trained adapter existed. This establishes an
index-placement bug, not failed training-memory feasibility.

The correction passes Python index lists through dispatch. A regression test
rejects tensor index arguments, and the real hybrid-model loss/backward/reload
checks still pass. All 169 project tests and two isolated checks passed before
the same-spec retry. Version 1 remains intact under its original directory.
Version 2 was accepted at 07:22:53 IST on 22 November, with 27.56 GPU hours
remaining. Its records are in `scratch/hotpot-repair/qwen35-training-preflight-v2`.
The 29-file source SHA256 is
`d6e2e1269a66e3ddafc727472262b0c03fe6d572d9e93b799bb56dae075bd89b`.
Input, selected training traces, model revision, optimizer, loss, and execution
budgets remain unchanged. The corrected run completed and its exact version 2
outputs were collected and independently reviewed on 22 November.
No new job-tracking automation is created. Status and bounded logs are checked
within the active task, and no replacement is submitted for a transfer failure.

### Verified adapter and memory results

All 29 accepted source files, the full source/input digests, selected histories,
production prompts, masks, retrieval choices, and manifest match. The independent
auditor checks 1,984 raw saved gradient tensors, reconstructs the four gradient
norms, and verifies four saved Adam steps. All 496 adapter tensors change and
remain finite. There are 21,639,168 FP32 trainable parameters. Initial zero
adapters reproduce the base scores exactly, and disabling the trained adapter
restores them. Scores and the 16-token greedy protocol output replay exactly
after a fresh base load and adapter reload. The original base hash
`fce40131e4f4813f28554868a993a79678153a6b022b9580d0ed4d660dec2ed5`
matches before insertion, after training, and after reload.

| Profile | History tokens | Target tokens | Update seconds | GPU 0 peak allocated GiB | GPU 1 peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real answer | 371 | 87 | 4.05 | 7.10 | 10.37 |
| Real search and answer | 683 | 25 | 4.08 | 7.44 | 10.75 |
| Synthetic memory check | 1,536 | 25 | 9.02 | 8.16 | 11.53 |
| Synthetic memory check | 3,072 | 25 | 20.50 | 9.73 | 13.18 |

The complete run takes 593.89 diagnostic seconds, including model loading,
hashing, checkpoint persistence, and fresh-base reload. The longest profile
reserves 14.24 GiB on GPU 1 against 14.56 GiB physical capacity. This leaves
limited headroom and validates this batch-one, sparse-target profile only.
Larger batches, target-dense RL objectives, different adapter targets, and new
precision or placement profiles need separate checks. The 3,072-token profile
has only 25 action targets. Do not promote this four-update adapter to a policy
candidate: it includes synthetic memory-profile updates. Later comparisons must
start from the untouched verified reference with identical fresh adapters.

`verified-review.json` retains the complete accepted audit. The post-hoc
`summarize_review.py` checks its source/input provenance, both adapter checksums,
the preserved failed attempt, and replay-preparation hashes. It writes
`artifacts/hotpot_qwen35_training_preflight_review.json`. There are no failure
markers in version 2 outputs. Zero development or final questions were scored.
These results establish adapter mechanics and measured memory use, not an
accuracy improvement or a trained reward benefit.

### Training-only replay candidate preparation

The retained `scratch/hotpot-repair/qwen35-replay-preparation-v1/prepare.py` reuses
the existing grounded-demonstration and correction builders while the preflight
runs. It checks all 256 saved training histories against the accepted census,
quarantines four targets for adjudication, and retains every rejection. Supporting labels
rank public-title queries and check evidence only during training preparation.
No labels, production prompts, scoring, or held-out questions change.

There are 119 broad replay candidates, including 56 with searches. These are
candidate traces, not an evaluation result. There are also 43 independently
audited correction candidates, consisting of 23 answer repairs and 20 search
continuations. The initial automated counts were 121 broad and 45 correction
candidates. Manual review added two quarantines: `5ae7c7355542993210983f46`
asks who played an onscreen husband but labels a biography fragment, and
`5ab9672655429970cfb8eabd` asks for an industry but labels a rock band.
The original labels and scores remain unchanged.

Two candidates have additional mechanism holds. The initial Jack Kevorkian
passage already contains the full gold name and the requested relation, yet the
full-annotation rule adds a Christy Canyon search. The initial Mr. Vain passage
already states ten weeks, yet an added search primarily completes annotated
support. Do not teach those searches merely to complete annotation coverage.
These holds apply to both broad and correction candidates. They leave 117 broad
and 41 correction candidates without that particular hold, all still pending
target review. `manual-target-review.json` and `target-review-cases.json` retain
the case evidence and distinctions. Alias lookup and genuinely missing evidence
must remain separate when selecting a later mixture.

Five corrections lack an ordinary grounded
demonstration, so restricting everything to the earlier common-subset design
would discard them. Each new correction query must be literal in public question
or observation text, not merely in generated reasoning. Earlier model actions
remain conditioning with zero loss in correction prefixes. Complete literal
support, real retrieval, remaining search budgets, and action/context bounds are
required before a target answer.

`candidates.json` preserves complete histories, masks, evidence gains, query
cache, quarantine reasons, and source/review hashes. The mixture and schedule are
not frozen, and candidates are not yet approved as teaching targets. Public
literal availability and complete annotated sentences do not independently
adjudicate every gold answer or relation. Target review and the actual 9B
adapter/memory/reload gate are separate requirements before a broad ordinary-SFT
versus selective-correction comparison. The mechanics gate above has passed for
the tested profile; target and mixture review remain pending. Candidates without
mechanism holds have at most 927 history and 32 target tokens for broad replay,
and 931 history and 29 target tokens for corrections. At that preparation review,
no SFT comparison or RL campaign had started and no accuracy gain was claimed.

## Qwen3.5 broad replay and native-state correction comparison

The user authorized this comparison on 22 November 2026. Records and downloads
remain in `scratch/hotpot-repair/qwen35-sft-comparison-v1` under `/data`.
It uses the untouched pinned Qwen3.5-9B FP16 reference, not the synthetic
four-update preflight adapter. Rank-eight FP32 LoRA adapters, alpha 16, the tested
two-T4 placement, batch size one, non-reentrant gradient checkpointing, and
AdamW at 1e-5 remain unchanged. The production tool prompt, original EM parser,
512 action tokens, two searches, 256 observation tokens, and 3,072 history-token
allowance remain fixed. This is supervised training with token-mean action loss.
There is no RL reward or direct base-weight edit.

### Training review and a real intervention

All 117 previously unheld broad candidate questions, original targets, and
supporting sentences were reviewed. Sixteen additional cases are excluded from
this pilot for questionable premises, unsupported negative answers, ambiguous
relations, expanded-name lookup, or searches mainly completing annotations.
The earlier four quarantined targets and two mechanism holds remain excluded.
The resulting broad pool contains 101 questions. `target_review.json` retains
every reviewed question, target, source-case hash, decision, and reason. Original
dataset labels and prior scores remain unchanged.

An intervention check found 24 of 31 paired legacy corrections identical to
ordinary SFT in both input tokens and masks. Launching that design would mostly
repeat the control. No notebook was submitted and no new development question
was scored under that draft, which is preserved in
`unsubmitted-turn-boundary-draft`.

`src/posttrain/rl/sft_comparison.py` now preserves native model tokens immediately
before the wrong answer tag. It finds a tokenizer boundary without decoding and
re-encoding the retained prefix or cutting through a word. The entire retained
prefix, including old model actions, receives zero target mask. The new target
teaches a canonical answer or a public, evidence-adding search followed by the
answer. Queries cannot come only from generated reasoning. Complete literal
support and the original query/action/context budgets remain required. These
are corrected continuations of historical training states, not on-policy RL data.
The treatment changes conditioning as well as which actions receive loss.

After requiring a genuine history/mask change and a nonempty native reasoning
prefix, 12 answer-repair and 13 search-continuation questions remain. All have
ordinary counterparts. The common 128-update schedule covers every one of the
101 broad questions once or twice. Each treatment replaces exactly 16 scheduled traces in its
own category, retaining the same question IDs, occurrence counts, initial adapter
weights, fresh optimizer, and learning rate. It does not train exclusively on
the correction subset. `training_freeze.json` and the input retain the complete
order and replacement positions.

| Arm | Updates | Replaced updates | Distinct correction IDs | Target tokens | Context tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary replay | 128 | 0 | 0 | 1,874 | 56,959 |
| Answer repair | 128 | 16 | 12 | 1,866 | 57,922 |
| Search continuation | 128 | 16 | 13 | 1,874 | 58,999 |

These are tokenizer-preflight counts, not observed optimizer progress. Maximum
teaching histories are 927, 927, and 956 tokens respectively. Updates and question
schedules match; realized targets, contexts, and compute differ. The plan SHA256
is `c686f2a6ed2c5968da8e710de9bc4328a7f5e4474cc9797ca57e29edc2165119`.

### Fresh development evaluation

The 128 development questions are disjoint from 1,768 prior or reserved IDs and
their known normalized-question hashes. Selection takes the first unseen
questions in pinned Hotpot train-parquet order, then shuffles with seed 4042.
There is no answer, annotation, or performance filtering. An independent parquet
reconstruction verifies the full question content and order. The question hash is
`25e1bbc876784f6eace9bb6113122a84e041fce1b3161548073eca82597088b9`.
The already drawn split was retained exactly when the training-only identical-
trace check required redesigning the corrections. Its labels and outcomes were
not used to select that change, and no development scoring had occurred.

Historical training histories retain their frozen 8,754-document environment.
Fresh public contexts augment the evaluation corpus to 9,994 documents, retaining
previous text on title conflicts. Baseline and every trained arm use this same
evaluation corpus and prefix retrieval. This distinction between training and
evaluation environments is deliberate and limits comparisons with older scores.
The previous 66/128 or other old-split counts are not this run's baseline.
Reserved audit and final questions remain unscored.

All 128 questions receive natural greedy evaluations at baseline and after each
arm. Sixty-four IDs selected by hash before outcomes receive matched-length
corpus-distractor controls whenever the natural trajectory searches. No-search
controls reuse exact trajectories. These intervention denominators are 64 overall
and each stage's naturally searched subset, not all 128 questions. First actions
must match before intervention. Literal fact gains remain diagnostic proxies,
not evidence that every search was necessary.

Eight zero-adapter production histories must replay the baseline exactly. After
training, a fresh base reload verifies eight baseline histories and eight complete
histories per trained adapter. Base hashes must remain unchanged throughout.
The auditor reconstructs every raw score, mask, retrieval tie, intervention, and
teacher/source prefix. It checks actual saved Adam step counts, initial/final
adapter tensors, token-level losses, and raw gradient snapshots at updates 1, 64,
and 128. Other update gradients are checked at runtime and summarized in logs.
Partial adapters and optimizer state are retained on terminal training errors.

All 171 project tests and two isolated hybrid-model execution/audit tests pass.
Checks include actual backward/update/reset/save/reload, exercised search
controls, rejection of altered masks or Adam counts, and latest partial-state
preservation on a forced training error. Real-tokenizer checks verify all
teachers, original training source histories, and complete prompt budgets.
The shared evaluation-plan SHA256 is
`cb47985b0236a867ffc731ad61c3fd1cb3cf39dc33dc93f8dff24d7886d6b56f`.

### Accepted execution and decision rule

Account 1, `ekanshkhullar`, accepted private notebook
`ekanshkhullar/ta-hotpot-qwen35-sft-comparison` version 1 at 08:54:46 IST on
22 November 2026. The frozen 32-file source SHA256 is
`f6492d87193cd970a19c3b87cb0aeb15630222fa45ee77a182713143b5cf8064`.
Private input `ekanshkhullar/ta-hotpot-qwen35-sft-2a02809589c6` has canonical
SHA256 `2a02809589c60a5126fbad15f958df602d6bc89a2d320fbf910bb666fe6b4eb8`.
Input processing is ready and private visibility was independently checked.
There were 27.36 GPU hours available before submission. The internal cap is
14,400 seconds and the notebook cap is 16,200 seconds. There is no automatic
extension or duplicate launch. Version 1 terminated before its first optimizer
update. Its independently audited baseline and failure are recorded below.

A treatment is a development candidate only if original EM exceeds both the
untouched baseline and ordinary SFT, with paired gains, losses, and intervals
reported. Search repair must also exercise tools and show an evidence-intervention
advantage. All support-conditioned comparisons exclude invalid annotations but
retain them in overall accuracy. No scaling, deployment, or RL campaign follows
automatically from one seed. Monitoring stays in the active task; no job-tracking
automation is created.

### First-update numerical failure

The accepted version completed all 128 fresh baseline questions, then failed
during the first ordinary teaching backward pass. The error identifies a
nonfinite gradient in layer 0's linear-attention `in_proj_qkv.lora_A` tensor.
The independent failure reviewer verifies all 32 returned source files, source
and input digests, teacher histories, raw scores, action masks, retrieval ties,
and matched evidence interventions. All 496 partial adapter tensors equal the
initial adapter exactly, and the saved Adam state contains no updates.
Eight zero-adapter trajectories replay the baseline exactly. The trained-arm
evaluations and fresh-base reload were never reached.

The baseline scores 64/128 EM with F1 0.56488. It searches on 32 questions,
with 41 calls and nine second searches. Stops comprise 114 answers, eight
search-limit stops, five completion-limit stops, and one malformed action.
Search adds literal supporting facts on 23 questions and completes support on
14. In the frozen 64-question evidence-control subset, real evidence gains five
answers and loses none against distractors. This is +7.81 percentage points,
with a descriptive paired 95% interval of +1.56 to +15.63 points. Only 11 of
these 64 questions naturally search. These baseline observations do not establish
any post-training gain. Reserved audit and final questions remain unscored.

`review_failure.py` and `verified-failure-review.json` in the run directory retain
the checks and their limits. The compact artifact is
`artifacts/hotpot_qwen35_sft_comparison_review.json`. The original first backward
pass did not retain its loss or gradient tensors, so the error alone cannot
distinguish excessive loss scaling from a backward instability.

The local repair retries the same scheduled trace after AMP detects overflow,
with at most seven scale reductions from 128 to 1. Each failed attempt skips
Adam and restores the original RNG state before repeating. Finite forward loss,
finite nonzero gradients, the original target mask, and actual Adam step counts
remain required. Persistent overflow stops the run. Tests verify recovery with
the exact reference update, unchanged weights on terminal overflow, and exact
adapter reload. At preparation, recovery on the real 9B teaching histories was
unproven. The bounded training-only GPU diagnosis below tests the exact failed
trace and one changed trace from each correction type. It evaluates no
development questions.

Account 1 accepted private notebook
`ekanshkhullar/ta-hotpot-qwen35-amp-diagnosis` version 1 at 11:59:34 IST on
22 November 2026. Its frozen 30-file source SHA256 is
`b7fe5b9d9d74ece91a2bc4337e9bade19ca7db58db054670b27868ed2f108dd2`.
It uses the same private comparison input checksum, base revision, initial
adapter state, and teaching masks. Three branches start independently from the
failed run's exact initial adapter and each permit one real optimizer update.
The internal limit is 1,800 seconds and the notebook limit is 2,400 seconds.
The original failed teaching history has 433 tokens and ten targets.
All 173 project tests and the isolated numerical recovery and tamper-audit test
pass before submission. This diagnostic is separate from the stopped comparison;
it does not automatically restart that campaign.

### Verified numerical repair and resumed comparison

The numerical diagnosis completed in 454.69 worker seconds. Independent review
on 26 November verifies all 30 returned source files, full digests, exact teaching
histories and masks, saved nonfinite and finite gradients, actual Adam counts,
adapter changes, unchanged base hashes, and fresh-base score reloads. Ordinary
and answer-repair traces overflow at scales 128 and 64 and succeed at 32.
The search-continuation trace overflows at 128 and succeeds at 64. Forward losses
remain identical across retries. Each branch makes exactly one Adam update and
changes 248 adapter tensors. No development question is evaluated.
`artifacts/hotpot_qwen35_amp_diagnosis_review.json` retains the verified record.
These three probes establish recovery on the tested histories, not stability
of the full schedule or improved question answering.

After the user's 26 November instruction to continue, the repaired comparison
was submitted from `scratch/hotpot-repair/qwen35-sft-comparison-v2`. Account 1
accepted private notebook `ekanshkhullar/ta-hotpot-qwen35-sft-comparison-repaired`
version 1 at 01:35:45 IST on 26 November. Its 32-file source SHA256 is
`bf0a32e9902cf957f97bc923889c20bcb86bc496565293d2927372c528972aed`.
The private input checksum, 101 broad training questions, 128-update schedules,
16 treatment replacements, learning rate, initial adapter, prompts, retrieval,
and evaluation budgets are unchanged. The same development split is reused
after the zero-update failure. Its scores did not guide a teacher or data change.

The independent auditor now reconstructs every scale reduction and overflow
journal, checks unchanged objectives across retries, and compares the first
raw overflow snapshot with the declared invalid tensors. Saved Adam counts must
still equal 128 successful updates per arm. Both execution and review require
all 128 baseline histories and all 64 evidence controls to reproduce the failed
parent exactly. The verified numerical result is part of the frozen configuration.
All 173 project tests and three isolated execution, failure-preservation, and
overflow-audit tests pass before submission. The real tokenizer and independent
pinned-stream split reconstruction also pass.

The internal cap remains 14,400 seconds and the notebook cap 16,200 seconds.
No further replacement or RL expansion follows automatically. The retained
reviewer and `summarize_review.py` will save the measured comparison in
`artifacts/hotpot_qwen35_sft_comparison_repaired_review.json`. The verified results
are recorded below. Current-task monitoring created no automation.

### Verified development results

The repaired comparison completes in 5,802.63 worker seconds. Independent review
verifies all 32 returned source files and full source/input digests, with no local
source differences. It reconstructs raw scores, retrieval ties, evidence controls,
teacher masks, scale reductions, actual Adam counts, and all 808 retained
evaluation and replay rows. Each arm completes 128 successful updates and changes
all 496 adapter tensors. Base hashes stay unchanged. All 128 natural baseline
histories, 64 baseline controls, eight zero-adapter histories, eight fresh-base
baseline histories, and eight complete fresh-base histories per adapter replay
exactly. These checks cover the specified replay samples, not all 128 trained
histories after reload.

| Checkpoint | Correct / 128 | F1 | Questions searched | Search calls | Second searches | Search-limit stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched baseline | 64 | 0.56488 | 32 | 41 | 9 | 8 |
| Ordinary broad SFT | 78 | 0.67365 | 61 | 70 | 9 | 7 |
| Broad SFT with answer repair | 80 | 0.69553 | 65 | 73 | 8 | 6 |
| Broad SFT with search continuation | 80 | 0.69553 | 64 | 78 | 14 | 11 |

Ordinary SFT gains 18 answers and loses four against baseline, a net 14 or
10.94 percentage points. Its descriptive paired 95% interval is +3.91 to +17.97
points. Answer repair gains 20 and loses four against baseline. Search
continuation gains 22 and loses six. Their net 16-answer gains have intervals of
+5.47 to +20.31 and +4.69 to +21.09 points respectively.

The additional components have much weaker evidence against ordinary SFT.
Answer repair gains three questions and loses one, a net two or +1.56 points,
with interval -1.56 to +4.69. Search continuation gains five and loses three,
also net two, with interval -2.34 to +6.25. Neither component has established
an accuracy advantage over ordinary SFT. The two treatments have equal EM and
F1 but disagree on eight questions, with four wins apiece.

On the same frozen 64-question evidence-control subset, real evidence versus
distractors gains/loses 5/0 answers at baseline, 11/2 after ordinary SFT, 14/1
after answer repair, and 13/1 after search continuation. Net effects are +5,
+9, +13, and +12 answers. Naturally searched denominators are 11, 26, 29, and
28 respectively. Their conditional effects cannot be compared as if they used
the same questions. On all fixed 64 IDs, the descriptive difference in evidence
effects against ordinary SFT is +4/64 for answer repair, with interval +1/64 to
+8/64, and +3/64 for search continuation, with interval -1/64 to +7/64. These
are whole-trajectory intervention contrasts; queries and realized compute differ.

Literal supporting facts are added on 23, 38, 40, and 40 questions, with support
completed on 14, 26, 26, and 28. Coverage remains a proxy. For example, the search
treatment's extra 2015 answer concerns a question asking about resignation from
a political party, while its supporting text describes resignation from the
Legislative Council. The original EM gain remains recorded, but this is a
question-label concern rather than a confirmed semantic repair. No development
case is converted into a training target.

All students eliminate the baseline's five completion-limit and one malformed
stops. Action tokens fall from 15,546 to 1,997, 2,031, and 2,064. Mean answer
length falls from 4.61 words to 2.36, 2.38, and 2.24. Shorter outputs alone do
not explain or prove the accuracy gain; the controlled evidence effects also
increase. Remaining failures include a reversed date comparison despite both
birth facts being visible, copying an unrelated actor's birth date instead of
following the Spock-to-Leonard-Nimoy link, and replacing an informative entity
query with the generic misspelled query `Candian drama film`.

The search treatment additionally loses three ordinary-correct questions by
spending its second search instead of answering. Two repeat an identical query;
the third switches from `Home (Leah McFall song)` to `Home (film)`. Answer repair
has fewer search-limit stops than either other trained arm, while retaining the
same 80 correct answers as search continuation. Four ordinary-baseline losses
are shared with answer repair, including the acceptable full title `The Tragedy
of Julius Caesar` versus gold `Julius Caesar`. EM is unchanged for this review.

Actual target/context totals remain 1,874/56,959, 1,866/57,922, and 1,874/58,999.
The arms require two, four, and four overflow retries and end at AMP scales 32,
8, and 8. Failed attempts do not advance Adam or drop examples. Runtime checks
cover every update; independent raw gradient snapshots cover updates 1, 64, and
128 per arm. Masks, successful update counts, contexts, and targets remain as
planned, while realized compute and numerical scales differ.

`verified-review.json`, `paired-sft-cases.json`, and the posthoc
`paired-case-review.json` are retained in the run directory. The compact artifact
preserves paired intervals, all gained/lost IDs, evidence effects, support strata,
and checkpoint hashes. Retain ordinary SFT as the reference and answer repair
as the leading candidate for replication. Its two-answer edge is uncertain.
Replicate that comparison before RL or scaling, using training-only targets and
fresh development questions while preserving reserved audit and final sets.
No additional campaign is launched here. This is one seed on a development split
frozen before the failed parent's scores, with descriptive intervals and no
multiple-comparison adjustment. It is not a reserved-test or deployment result.

## Qwen3.5 joint corrections and finished-adapter merge

The user authorized combining training examples and separately testing a merge
of the finished answer-repair and search-continuation adapters. The new run is
prepared in `scratch/hotpot-repair/qwen35-joint-merge-v1`. It reuses the verified
9B base, production prompt, retrieval, original EM, rank-8 training path, and
bounded AMP retry fix. Prior failed packages and all parent checkpoints remain.

The joint adapter starts from the same zero-initialized adapter as the verified
parent comparison. Its question order and 128-update budget stay unchanged.
There are 112 ordinary updates, eight answer repairs, and eight search
continuations. Each correction uses a distinct training question within its
category. Selection uses a fixed hash over training IDs and scheduled positions,
not development outcomes. All 101 broad question IDs remain covered. The joint
plan SHA256 is `a1dd7c44eee53a15ffe90c8880fc1801be9640797b1292033b212379157c6183`.
There are 1,866 target tokens and 58,393 context tokens; maximum history is 956.
Old model tokens in correction prefixes remain masked from the target loss.

The merge has no optimizer updates. It averages the complete LoRA weight updates
of the two finished rank-8 parents with weights 0.5 and 0.5. Each parent's
effective update is `(alpha/r) B A`. The merged A matrix vertically concatenates
the two A matrices, while the merged B horizontally concatenates half of each
B. Rank and alpha both double to 16 and 32, preserving alpha/r. This represents
the exact arithmetic average, up to floating-point execution order. Averaging
A and B separately would introduce cross terms and is not this experiment.
No SVD approximation or base-weight merge is used. The rank-16 adapter inherits
two 128-update parent runs, so training cost, rank, and realized compute are not
matched to the new joint adapter. We test one fixed ratio without a weight sweep.

The shared evaluation has 128 new questions, disjoint from 1,896 prior or
reserved IDs and normalized prior question hashes. The joint plan and merge
recipe were frozen before selecting these questions. Selection takes unseen
questions in pinned parquet order, then shuffles with seed 61202. There is no
answer, annotation, or performance filtering. Independent reconstruction uses
a different parquet batch size and verifies exact content and order. Fresh-data
SHA256 is `27715c4a92d9fcd1b30e228f35e80f84758d38c4a224d293f76f336546e8b5ed`.
The fixed training corpus remains 8,754 documents. New public contexts augment
the shared evaluation corpus from 9,994 to 11,214 documents, preserving old text
on title conflicts. The prior 64/78/80/80 scores are not this new split's scores.
Reserved audit and final questions remain unscored.

Six checkpoints receive the same natural evaluations: untouched baseline, frozen
ordinary SFT, frozen answer repair, frozen search continuation, joint training,
and the merged adapter. A fixed 64-question subset receives matched-length
corpus-distractor controls whenever each checkpoint searches. No-search controls
reuse the exact trajectory. Eight historical production histories per baseline
or parent adapter must replay exactly in the original environment. Eight fresh
histories per arm must replay after a fresh base load, with verified adapter
unloads between checkpoints. An additional eight zero-adapter histories check
that initialization preserves the fresh baseline. These are sampled full-history
reload checks, not exhaustive 128-question reload evaluations.

Before submission, all 177 project and isolated checks pass. They cover genuine
tiny hybrid-model backward updates, bounded overflow recovery, six-arm execution,
rank-16 loading, exact reloads, and rejection of altered masks, merge tensors,
and Adam counts. The tiny execution uses scripted generation to exercise controls; it
establishes mechanics, not learned accuracy. The actual Qwen tokenizer checks
all teaching histories, prefix reconstruction, and complete prompt allowances.
The new prompt-plan hash is
`28e86ff95fc53556e5cf793492fbf7771784ddbf248ceb3f5b0254ead5ba1c4d`.

Private input `ekanshkhullar/ta-hotpot-joint-merge-bf86b7810773` contains canonical
JSON SHA256 `bf86b7810773c21215291f33e230839f7c3a76064f572ddb55255b1f05632129`
and 13 individually checksummed adapter/configuration/tokenizer files. The
finished parent adapter file and runtime state hashes match the verified parent
artifact. The expected rank-16 state hash is
`a539a4d0e6576d716fa1c2eb0033522faa4f911ac52f53b32dae21e45d2e3254`.
The frozen 34-file source SHA256 is
`2b291eec689689da4d7cdcae203218d8890f3231684c533665464f85491e6e34`.
Remote inputs and sources must match these frozen records before interpretation.

Execution is bounded at 14,400 internal seconds and 16,200 notebook seconds.
The retained auditor checks raw scores and masks, full-corpus BM25 ties,
intervention contents and lengths, runtime hashes, actual Adam steps, retry
journals, raw gradient snapshots at steps 1/64/128, historical replays, and fresh
reloads. Merge verification independently reconstructs factor blocks and sampled
dense update entries, then checks every merged tensor against its frozen state
hash. The compact reviewer will independently rescore 1,240 saved rows and report
all paired gains/losses and intervals, evidence effects, coverage, stop reasons,
tokens, and support-conditioned outcomes. This is development evidence from the
original training seed. No ratio tuning, reserved-test claim, deployment, RL
expansion, or additional campaign follows automatically. Monitoring creates no
job-tracking automation.

Account 1 accepted private notebook
`ekanshkhullar/ta-hotpot-qwen35-joint-and-merge` version 1 at 18:36:36 IST on
2 December 2026. Kaggle derived the slug from the title and added `and` relative
to the requested ID. The submission script's final identity assertion therefore
failed after acceptance. No replacement was submitted. Pulling the accepted
notebook confirms byte-for-byte source equality and private owner metadata;
`acceptance-reconciliation.json` retains this evidence. Status, logs, and exact
version collection use the accepted URL. The local provenance wrapper checks
this narrow slug reconciliation before importing the unchanged accepted auditor.
It records its own source difference from the frozen package transparently.
The run completed, and its independently verified results follow.

### Verified joint-training and adapter-merge results

The notebook completes in 7,140.93 worker seconds, about 119 minutes. The retained
independent auditor verifies all 34 returned source files, canonical input and
13 binary input checksums, manifests, masks, BM25 ties, intervention histories,
unchanged parent/runtime weights, and the exact rank-16 merge construction.
The only local-source difference is `review.py`, whose recorded change handles
the verified title-derived notebook slug. The scientific auditor imports from
the unchanged accepted output code. The second review independently recomputes
EM and F1 on all 1,240 saved evaluation/replay rows.

| Checkpoint | Correct / 128 | EM | F1 | Questions searched | Calls | Second searches | Search-limit stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched baseline | 73 | 57.03% | 0.62841 | 34 | 44 | 10 | 8 |
| Frozen ordinary SFT | 84 | 65.63% | 0.70861 | 60 | 69 | 9 | 9 |
| Frozen answer repair | 83 | 64.84% | 0.70487 | 61 | 70 | 9 | 9 |
| Frozen search continuation | 79 | 61.72% | 0.68771 | 60 | 74 | 14 | 11 |
| Joint 112 + 8 + 8 training | 81 | 63.28% | 0.70378 | 68 | 80 | 12 | 11 |
| Fixed 50/50 delta merge | 83 | 64.84% | 0.71271 | 60 | 70 | 10 | 10 |

The two requested combinations do not beat ordinary SFT on this fresh split.
Joint training gains no ordinary-wrong questions and loses three ordinary-correct
questions. The paired change is -2.34 percentage points, with a descriptive
95% interval of -5.47 to 0.00. The merge gains one and loses two against ordinary,
or -0.78 points, with interval -3.91 to +1.56. Its F1 is slightly higher than
ordinary, but the original primary EM metric remains unchanged.

The merge ties answer repair, with one win and one loss. It gains four answers
and loses none against the search parent, a +3.13-point difference with interval
+0.78 to +6.25. It also gains two and loses none against joint training. These
comparisons show that averaging recovers some search-parent regressions, but
neither establishes an advantage over ordinary SFT. This is one fixed merge
ratio and one inherited training seed. Rank and historical training cost differ.

Ordinary SFT gains 16 and loses five against the untouched baseline, for net
+11/128 and a +2.34 to +15.63-point interval. Joint gains 14 and loses six against
baseline. The merge gains 15 and loses five. The original 64/78/80/80 comparison
used a different split and is not mixed into these counts. The previous answer
repair's two-answer edge over ordinary does not repeat here.

All five trained or merged checkpoints have the same net real-evidence benefit
on the fixed 64 controls: 11 gains and zero losses against matched distractors.
The baseline has eight gains and zero losses. Naturally searched denominators
are 14, 30, 30, 30, 36, and 30 in table order, so searched-subset contrasts use
different questions. On the common fixed 64 IDs, both joint and merge have zero
net evidence-effect difference against ordinary, with descriptive intervals of
-3/64 to +3/64. Real evidence helps, but the combinations show no aggregate
evidence-intervention advantage over the reference.

Literal supporting facts are added on 24, 37, 36, 34, 37, and 35 questions in
table order. Support is completed on 19, 26, 26, 25, 28, and 25. Joint training
therefore searches more and completes support on two more questions than ordinary,
while scoring three fewer exact answers. Search count and annotated coverage
alone would have selected the worse checkpoint. All trained checkpoints avoid
the baseline's four completion-limit stops and one malformed action. Their
remaining non-answer stops are the search-limit failures in the table.

The bounded review of eight differing cases is saved in `paired-case-review.json`.
The joint model and merge replace ordinary's informative song-title query
`I'm Not the One` with `The Cars` and then `The Cars discography`, fail to add
support, and exhaust their budget. Joint also repeats `Betsy Atkins` instead of
answering Cognizant. The merge recovers that case, but still loses the song
question and outputs `British East India Company` against gold `East India
Company`. The supporting source explicitly treats these as names for the same
company. That remains an EM loss with an answer-alias note; no scores or targets
are changed. Joint additionally repeats `Auburn` and fails where the merge
answers Robin Pingeton. These cases support continued attention to query
specificity, repeated searches, stopping, and answer form rather than more
correction examples simply because coverage increased.

The joint arm completes exactly 128 Adam updates: 112 ordinary, eight answer
repairs, and eight search continuations. All 496 adapter tensors change. There
are two overflow retries, no skipped examples or updates, and final scale 32.
Actual target/context totals are 1,866/58,393. Raw gradient snapshots at updates
1, 64, and 128 independently agree with logged norms; runtime checks cover all
updates. The merged arm has zero optimizer updates and retains the expected
rank-16 state hash. Independent sampled dense-update calculations cover all
248 LoRA projections with maximum numerical difference 3.39e-21; every factor
block and the full merged state hash also match.

The 32 historical parent trajectories, eight zero-adapter trajectories, and
48 fresh-base trajectories replay exactly. A single fresh base is loaded for
the final replay phase, with checked unloads between adapters. Base hashes stay
unchanged. These checks verify the specified replay samples, not exhaustive
regeneration of all fresh questions after reload. Reserved audit/final questions
remain unscored.

The measured conclusion is to retain ordinary SFT as the reference. All parent,
joint, and merged weights remain available under the run directory on `/data`.
The complete compact record is `artifacts/hotpot_qwen35_joint_merge_review.json`.
The user requested a focused finish, so no weight sweep, additional campaign,
or future check is started. Existing finish estimates are marked obsolete and
no job-tracking automation was created. These are single-seed development
results with descriptive intervals and no multiple-comparison adjustment,
not a reserved-test, deployment, or general claim that merging cannot help.

## Ordinary-SFT training census and stopping recovery

The completed diagnostic is frozen at
`scratch/hotpot-repair/qwen35-sft-census-stopping-v1`. It uses Qwen3.5-9B at the
pinned revision and the verified ordinary-SFT adapter, file SHA256
`67dab8bb7174a516324159f53e2678c1490dc7a1fa8087aaf5e1be7a5af791d6`, state hash
`34f04b1f860236ac6d12e2775b5d380b94cc0682de46e8aafce5b0cd550e3512`.
Ordinary SFT remains the reference after joint training and the fixed adapter
merge failed to improve its fresh-development EM. This run makes zero optimizer
updates and scores no development, reserved audit, or final-test questions.

The input contains all 101 previously approved ordinary-SFT training questions
in original training order, with the original 8,754-document training corpus and
retained document prefixes. This is an in-sample census of the approved common
training subset. It does not estimate unseen-question accuracy or cover all 256
original training questions. There are 101 greedy trajectories and four seeded
sampled trajectories on a fixed hash-selected subset of 64 questions. Matched
corpus-distractor controls run on those 64 greedy trajectories, reusing exact
outputs when no search occurs. The canonical input SHA256 is
`6c52a2164b1d0ff1fa05807c757114ed891262578ef47190aa7befb90d637c9e`.
The real-tokenizer prompt-plan hash is
`6a8827e2f49b4e8d1ed3d7a216c9ec88d22fc580b01d5dbd86db6421c9392ca9`.

The production prompt, greedy evaluation, sampling temperature 1, full-support
sampling, two-retrieval limit, 512 action tokens, 256 observation tokens, and
3,072 history tokens remain fixed. The census measures current-SFT mixed-EM and
mixed-F1 groups, repeated queries, useful evidence, second-search outcomes, and
answer failures despite visible support. It also reports rank reversals caused
by the previously proposed answer-format reward floor. These are offline reward
comparisons; no reward has been trained. Annotation and literal-coverage flags
remain review proxies. Original EM and parsing are unchanged.

The stopping diagnostic triggers on the first normalized repeated query or
search request after exhausting two retrievals. Trigger detection reads only
public generated actions. It neither consults the answer nor waits to choose
cases based on final correctness. Both branches preserve the exact source
prefix through the offending action and append identical no-new-documents
feedback. The neutral branch receives no further instruction. The answer-now
branch also receives one fixed instruction to answer from existing evidence.
Both receive one extra action, no further retrieval, and the same output-token
allowance constrained by the longer prompt. Sampling seeds are matched across
branches. Untriggered sources reuse their original outcomes; context-ineligible
sources are retained and counted.

This comparison explicitly extends the production action allowance. It tests
whether the instruction improves recovery beyond a neutral extra turn; it does
not claim a gain at the original production budget. Report both whole-population
and triggered-subset results. Four samples from one question are dependent, so
uncertainty intervals resample question means. All natural rollouts finish before
recovery branches to preserve the natural sampling RNG sequence.

Local checks include actual tiny Qwen hybrid inference with PEFT loading,
scripted triggered branches, a real-model no-trigger completion, exact reloads,
and rejection of altered source, adapter bytes, masks, and branch seeds. The
real pinned tokenizer checks all 101 production prompts and recovery packing.
The accepted auditor must reconstruct masks, raw scores, public triggers,
branch histories, retrieval choices and matched controls, and verify the
immutable adapter and base hashes. Reload samples include eight greedy
trajectories, the first four-sample group, and up to four eligible branch pairs.

Account 2, `khullarekansh`, is selected for the private notebook
`ta-hotpot-qwen35-sft-census-stopping`; its live quota was 30 GPU hours before
submission. The internal diagnostic cap is 7,200 seconds and the notebook cap
is 9,000 seconds. Preparation and source freezing precede a single submission.
Keep exact partial outputs on failure and distinguish download problems from
notebook failure. Monitor this job in the current task; no completion automation
or duplicate campaign is created. EM-versus-F1 RL remains gated on the verified
census and stopping evidence. Other accounts remain available for independent
work after that decision rather than duplicating the same trajectories.

Kaggle accepted private version 1 on 3 December 2026 at 05:44:15 IST. The source
hash is `b51db5378e5ff082174f4031bfea7719bf75df408bc9737c2f124a202da1cb94`.
The pulled accepted script matches the frozen build byte for byte, and remote
metadata confirms the account, notebook, private visibility and dataset. All
181 local tests passed. Submission acceptance establishes neither model progress
nor a completed census. The initial finish estimate is 07:09 to 07:39 IST,
subject to actual stage throughput and the fixed runtime caps.

### Verified ordinary-SFT census and recovery results

Account 2 version 1 completed successfully. The retained reviewer independently
verified all 31 returned source files, the complete source digest, canonical
input and both adapter input files, then loaded the accepted auditor. One local
source difference, `src/posttrain/rl/sft_comparison.py`, is retained in
`local-source-differences.json`. It does not replace the accepted implementation.
The base and ordinary-SFT adapter hashes are unchanged. Eight greedy trajectories,
four sampled trajectories and four recovery branch pairs replay exactly after
fresh base reload. There are zero optimizer updates, gradients or held-out
question evaluations, and no optimizer artifacts.

| Training-only population | Original correct | Neutral extra turn | Answer-now extra turn |
| --- | ---: | ---: | ---: |
| Greedy, 101 approved questions | 77/101 | 78/101 | 78/101 |
| Sampled, four per 64 questions | 191/256 | 191/256 | 191/256 |

The 77/101 result is an in-sample training census with the 8,754-document training
corpus. It is not a change from ordinary SFT's earlier 84/128 fresh-development
score, which used different questions and an expanded evaluation corpus.
Greedy mean F1 is 0.8522. Greedy episodes make 39 retrieval calls on 34 questions,
with five second-search episodes. They end in 98 answers and three search-limit
stops. Sampled episodes make 89 calls on 80 trajectories, with nine second-search
episodes, and end in 254 answers and two search-limit stops. There are no
completion-limit or malformed stops in either population.

EM varies within 16 of the 64 sampled groups. Forty groups are all EM-correct
and eight are all EM-wrong. F1 varies in 20 groups, including four groups whose
EM remains zero. The four additional groups contain answer-form differences:
`Liverpool F.C.` or `Liverpool` versus `Liverpool Football Club`, `Laura Kirk`
versus `Laura Ellen Kirk`, short hunting answers versus `bred for hunting`, and
`Kirk Kerkorian` versus the fuller reference name. These cases require review;
they do not establish four additional groups with useful multi-hop exploration.
The original gold labels, EM and F1 remain unchanged. The answer-format floor
creates one more variable group, with no observed pairwise F1 rank inversion in
this run. That extra format-only signal is not evidence for using the floor.

Literal evidence progress varies in eight groups, and only four groups vary in
both EM and evidence progress. Among greedy episodes, 32 of the 39 retrievals add
annotated facts. Fifteen answers remain EM-wrong despite complete visible support,
and ten remain wrong after some new fact is retrieved. These proxies overlap and
include answer-form issues. Eight questions finish with incomplete support and
no search. Bounded offline public-title probes find actionable fact gains on 11
questions. Those probes are label-scored after candidate selection, are not
injected into a model, and do not establish answer gains.

Real search evidence helps on the fixed 64-question control subset: 53 correct
with real observations versus 43 with matched unrelated observations, ten gains
and no losses. The paired difference is +15.63 percentage points with a
descriptive 95% bootstrap interval of +7.81 to +25.00. On the 21 naturally searched
questions it is +10/21, with interval +28.57 to +66.67 points. This measures the
whole trajectory after evidence replacement, not each query's causal usefulness.

Stopping recovery triggers on only five sources from four unique questions,
three greedy and two sampled. The neutral branch answers on two sources and
requests another search on three. The answer-now branch answers on all five,
but its three additional answers are wrong. Both branches recover the same
`Imperator` ship-tonnage question, with answer `56,551`. Neither branch recovers
any other correct answer. The instruction therefore has no observed EM advantage
over the neutral extra turn. The greedy gain over original is one question,
with a descriptive interval of 0 to +2.97 points across all 101 questions.
The observed zero instruction-control differences produce zero bootstrap
intervals, but five selected sources cannot establish a zero population effect.
Keep the production stopping policy on this evidence. Both diagnostic branches
received an additional action beyond production, with no further retrieval.

There are zero EM-correct outcomes among the five greedy two-retrieval episodes
and one among nine sampled episodes. The sampled episodes span only six unique
questions. The successful sampled trajectory queries `Summit1g` and then `PUBG`,
adds a supporting fact at each retrieval, completes support and answers
`PUBG Corp`. Seven of the nine sampled episodes complete literal support. Some
remaining EM losses use shortened forms such as `Laura Kirk` or `Palm Desert`.
The counts therefore identify scarce exact-answer positives and a need for
answer-form review. They do not prove that a second search is harmful or that
all eight other episodes failed the underlying reasoning task.

Actual primary action/context token totals are 1,318/43,689 for greedy episodes
and 3,268/109,902 for sampled episodes. The full diagnostic takes 1,672.13 seconds,
about 27.9 minutes. Greedy evaluation, including initial loading and hashing,
finishes at 619.49 seconds. Controls finish at 717.08, sampled groups at 1,313.72,
and recovery generation at 1,335.62. Reload and final hash checks finish the run.
The initial 85-to-115-minute forecast used the much longer untrained-base census
and overestimated this SFT run. Future estimates for comparable jobs should use
these SFT stage and token measurements, with queue and export time added.
No job-tracking automation was created, and `checks.json` is terminal with no
pending review time.

The complete review is `verified-review.json`. The compact project record is
`artifacts/hotpot_qwen35_sft_census_stopping_review.json`; `reviewed-cases.json`
retains all stopping cases, sampled two-search cases and the four F1-only groups.
The reproducible `summarize.py` creates those compact records from the accepted
auditor's output. These are single-seed, selected training-set diagnostics with
descriptive intervals, not a new development, deployment or historical-model gain.

There is enough EM and F1 variation to justify a small RL mechanics check, but
this result alone does not establish a good multi-hop RL training distribution.
Before a comparison intended to improve multi-hop ability, review the existing
two-search cases and collect more grounded successful training trajectories.
Keep answer-form issues explicit, retain original EM, and freeze the common
training pool and mixture before comparing rewards. A search-count reward,
a format floor, a new stopping instruction or a larger RL campaign is not
supported by this check. No new GPU run was launched during this review.

## Fresh training bridge collection before further post-training

The completed implementation is a zero-update candidate collection using the verified
ordinary-SFT Qwen3.5-9B adapter. The accepted weights, original EM, production
prompt and prefix retrieval remain fixed. No development or reserved-test gain
is measured by this collection.

Local preparation first searched the original 256 training questions. Only three
paths met the strict newly disclosed bridge criterion, and all three query
sequences were already in ordinary SFT. That result is retained in
`scratch/hotpot-repair/qwen35-bridge-collection-v1/original-pool-stop.json`.
No Kaggle run or duplicate training was launched for that pool.

The working directory is `scratch/hotpot-repair/qwen35-bridge-collection-v3` on
`/data`. Local v1 and v2 are unsubmitted preparation records, not failed Kaggle
notebooks. The fresh batch contains the first 1,024 unseen IDs and normalized
questions from the pinned Hotpot training source. All earlier training,
development, reserved audit and original evaluation IDs remain excluded.
Selection is frozen before answer or annotation checks. The source file SHA256,
exact IDs and question hash are in `fresh-training-freeze.json`. The independent
preflight reconstructs the entire batch from the pinned Parquet source.

The original 8,754-document corpus is augmented with the fresh questions' public
contexts, producing 18,454 documents. Existing document text wins title conflicts.
All new prefixes use the same retained legacy tokenizer and 96-token prefix
recipe. This expanded training environment differs from previous development
and training environments. No result from another corpus is used as this run's
baseline. All generation paths within this collection share the new environment.

The collector uses training supporting-fact labels to check query paths. These
are teacher-selected queries, not autonomous model successes. The first query
must be a literal span in the public question and match a publicly known title.
A public span with an alternative apostrophe spelling is permitted, but the
returned query retains exactly the observed spelling. The second query must
be disclosed by the first observation and unavailable in the initial public
text after punctuation normalization. Both queries must add annotated evidence;
first-query support must remain incomplete, and the second must complete it.
The reference answer cannot be used as a query or already be literally visible
before either query. These are conservative curation proxies, not proof that
an answer cannot be inferred from earlier evidence. Binary targets and earlier
adjudication holds remain excluded from this particular bridge procedure.

The frozen fresh-batch census contains 231 initial-support-complete cases,
341 cases with the literal reference already visible, 71 binary-target holds,
377 cases without a path in the bounded public-title search, and four eligible
paths. Failure to find a bounded path is not proof of unreachability. Each stage
checks at most 16 available candidate queries. Candidates are sorted with stable
hashes and selected without generated model performance. The four selected
question paths concern Farallon Capital and Tom Steyer, Harper's Mansion and
Berrima, The Country Cousin and Art Babbitt, and PrivatAir and Geneva Airport.
`precollection-cases.json` retains their questions, references and supporting
sentences. None is automatically approved for a later training run.

The GPU collection samples four complete natural trajectories per selected
question. It then generates four matched-seed reader actions per question in
three conditions: after the first teacher query, after both teacher queries,
and after both queries with the second observation replaced by matched-length
unrelated corpus text. The two-query real and distractor branches preserve all
prefix tokens before the observation replacement. All reader branches use the
unchanged production instruction and one 512-token action allowance. They do
not retrieve additional documents or receive the gold answer as an instruction.
The shorter one-query condition may validly request another search; that is
recorded rather than forced into an answer. Its score is a fixed-prefix probe,
not a claim about a complete one-search policy.

There are 16 natural trajectories and 48 reader probe actions before reload.
Both question selection and path selection are frozen before those outputs.
Natural sampling finishes before reader probes alter RNG state. Four samples
from one question remain dependent; contrasts use question-cluster intervals.
Exact-answer candidates are retained with original scores, source hashes and
separate teacher-query versus generated-answer provenance. More answers or
larger F1 alone will not approve a demonstration. The second-result distractor
contrast and semantic case review are required when judging usefulness.

Local verification includes 183 passing tests, actual tiny Qwen hybrid inference
with PEFT loading, real-tokenizer checks on all 1,024 initial prompts, and full
reconstruction of the curation census. Tests reject unavailable queries, an
already disclosed second query, invalid annotation indices, leaked reference
answers, altered reader masks and altered seeds. The largest actual initial
prompt is 482 tokens. Every reader branch fits its full 512-token action budget.
The independent reviewer checks accepted sources and input digests before it
imports the accepted auditor, reconstructs the pinned fresh source selection,
then checks masks, query ties, observations, controls and unchanged weights.
Eight sampled natural trajectories and six reader actions must replay exactly
after fresh-base reload.

Account 2, `khullarekansh`, has 29.51 GPU hours available before submission. The
private notebook is `ta-hotpot-qwen35-bridge-collection`, with a 3,600-second
internal cap and 4,500-second notebook cap. Upload and acceptance records will
identify its exact source and input hashes. Keep partial outputs on failure and
do not resubmit for a local download problem. No optimizer, new reward, SFT
mixture, deployment change or automatic training approval is part of this run.
Four candidate questions are too few for a broad multi-hop training claim.

Kaggle accepted private version 1 on account 2 at 08:01:19 IST on 3 December
2026. The source SHA256 is
`c2b1e6f1a15329af7fe1281a8b549a827838e4dde6d30d33fba5bcf0caf74b81`;
the canonical input SHA256 is
`51346eb013125f394e4ff25a1b2c805e83f9d63f83dcf3666f85af2a4abd93be`.
The pulled script matches the frozen build exactly, and private notebook and
dataset ownership are verified. The initial finish window is 08:21 to 08:31 IST,
with queue and setup uncertainty. `checks.json` retains the estimate. This task
monitors the run directly; no job-completion automation was created.

All 1,024 screened questions are now training-only and must remain excluded from
future development selection, including the 1,020 questions that did not yield
an eligible path. The full IDs are retained in the frozen input and split record.

### Verified fresh bridge collection results

Account 2 notebook version 1 completed the diagnostic in 833.86 seconds, about
13.9 minutes. All 33 returned source files match the frozen build. Source and
input digests, the full fresh-source reconstruction and curation census, query
ties, raw scores, observations and masks pass independent review. Base and
adapter hashes remain unchanged. Eight natural sampled trajectories and six
reader actions replay exactly after fresh-base reload. There are zero optimizer
updates or development, audit or final-test evaluations.

The first retained audit stopped on a reviewer bug. It compared the final stop
ID with tokenizer EOS 248046. The pinned text-model config instead uses EOS
248044, which is the value supplied by the accepted generation code. One reader
output ends on that valid model token after a malformed closing answer tag.
The output stays EM0 and remains a malformed-answer failure. No parser,
prediction, label, reward or raw output was changed.

`review_eos.py` is the successful supplemental reviewer. It first runs the
original provenance gates, verifies the pinned model-config SHA256, and permits
only the declared two-line helper change to pass explicit model EOS IDs.
`reviewer-fixed-stopping.py` retains the exact corrected helper. The original
`review.log`, successful `review-eos.log`, `model-eos-proof.json` and
`reviewer-correction.json` preserve the issue and correction. Regression checks
accept the actual model stop, reject the tokenizer-only stop as a model EOS,
and reject an altered correctness score. All 184 local tests pass. The accepted
notebook and all returned code remain unchanged. Local differences in
`sft_comparison.py` and the corrected `stopping.py` are disclosed in provenance.
Future auditors must distinguish model generation stop IDs from tokenizer EOS.

| Selected training question | Natural correct | After one teacher query | After both teacher queries | Second result replaced |
| --- | ---: | ---: | ---: | ---: |
| Farallon founder birth year | 0/4 | 0/4 | 4/4 | 0/4 |
| Harper's Mansion highway | 0/4 | 0/4 | 4/4 | 0/4 |
| The Country Cousin animator awards | 0/4 | 0/4 | 1/4 | 0/4 |
| PrivatAir headquarters distance | 0/4 | 0/4 | 2/4 | 0/4 |
| Total | 0/16 | 0/16 | 11/16 | 0/16 |

These are four selected training questions with four correlated samples each.
They are not a development accuracy estimate or an improvement from earlier
84/128 ordinary-SFT development accuracy. The two-query paths are teacher
selected with training annotations. Their scores diagnose reading after a
successful query path, not an autonomous policy gain.

Second-result replacement causes 11 paired EM losses and no gains relative to
real evidence. The real-minus-distractor question-mean difference is +68.75
percentage points, with a descriptive four-question bootstrap interval of
+37.50 to +100.00. Controls add no annotated facts. The one-query comparison has
the same observed difference, but also changes the teacher action and context
length. Only the matched second-result comparison isolates that observation
within the fixed teacher path. Realized generation lengths and compute differ.

Fifteen of the 16 natural episodes search, with 16 total retrievals. Only one
performs a second retrieval, and it still fails. The natural policy generally
finds or attempts the first topic and then answers without following the bridge.
Farallon rollouts stop after the company query without looking up Tom Steyer.
Harper rollouts repeat or expand the house query instead of querying Berrima.
Country Cousin rollouts drift to another film or person. PrivatAir rollouts
stop after the airline query without retrieving the airport distance. This
supports second-query choice and continuation as specific targets for further
training-data work. It does not establish their population frequency.

Reader failures also remain. Two Country Cousin answers drop the qualifier
`over` from `over 80`, and one requests another search. PrivatAir produces one
verbose answer that fails original EM and one malformed closing tag. The
malformed answer remains incorrect even though its visible number is right.
Original parsing and answer metrics stay fixed. Reader action-token totals are
148 after one query, 181 after both queries and 147 with distractor evidence.
There are no completion-limit stops in these reader conditions.

The verified outputs provide 11 exact-answer positive episodes across four
unique question paths. All four have at least one positive that depends on the
real second result in its paired probe. Duplicate answer samples are not counted
as new question diversity. `candidate-review-pack.json` preserves the four cases,
supporting sentences, teacher queries and exact native answer proposals.
`continuation-review-pack.json` additionally retains three unique proposals whose
first-search history exactly matches an actual natural rollout token for token.
Those proposal masks set every earlier sampled action and observation to zero;
only the new teacher second query and native final answer are targets. No EOS
was manufactured. Both packs remain marked not training-ready and not eligible
as on-policy RL samples. A separate ending policy and broad-replay recipe are
required before supervised use.

All four natural groups have zero EM and F1 rewards on all four samples. The
current centered group-advantage formula therefore supplies zero answer-reward
advantage for these groups. Merely switching EM to F1 does not create a learning
signal on this sampled subset. The earlier ordinary-SFT census still had mixed
outcomes on other training questions, so this is a target-specific limitation,
not a claim that the entire model lacks an RL signal.

Keep the current production checkpoint and stopping policy. These outputs
support collecting a broader, reviewed set of supervised bridge continuations
before an RL comparison targeted at this failure. Four new questions are too
few for a stand-alone training campaign, and two tool calls are not a substitute
for evidence of multi-hop reasoning. Initial evidence and comparison questions
can already require reasoning across documents without two new searches.
No additional GPU run was launched after this review.

The complete corrected audit is `verified-review.json`; the compact project
record is `artifacts/hotpot_qwen35_bridge_collection_review.json`. The retained
`finish.py` rebuilds the paired cases and candidate packs from the verified raw
outputs. `checks.json` is terminal with no next check. No job-completion
automation was created. These single-seed, selected training-set contrasts
have descriptive intervals and no multiple-comparison adjustment.

## Paired continuation SFT preparation and native-history collection

The authorized next comparison retains the ordinary-SFT Qwen3.5-9B checkpoint
and compares full ordinary demonstrations with continuations from actual
first-search histories. Each seed will use the same questions, starting adapter,
fresh optimizer and 128-update schedule in both arms. The proposed schedule has
112 ordinary replay slots and 16 continuation slots. Two independent seeds can
run on separate accounts after the paired teacher pool passes review. Tokens
and realized compute differ between teaching methods and will be reported.

The preparation directory is
`scratch/hotpot-repair/qwen35-continuation-pairs-v1`. A native-history collection
must precede the SFT launch because the earlier bridge diagnostic provided only
three exact native-prefix continuation proposals. This collector makes zero
optimizer updates. It will not silently convert a small teacher pool into a
training run.

The existing 1,024 training-only questions and their 18,454-document environment
remain fixed. The general teacher builder allows zero, one or two useful
searches, stopping when support is complete. Comparison choices explicitly
named in the public question can be searched even when one choice equals the
reference answer. That exception is restricted to publicly named comparison
choices; labels never introduce an unavailable query. Incomplete-support bridge
cases with a reference already visible in evidence remain held for mechanism
review. The original strict newly disclosed-entity bridge rule stays available
for its earlier diagnostic and is not reinterpreted as all multi-hop reasoning.

There are 455 structurally valid teacher candidates: 256 zero-search, 186
one-search and 13 two-search. These are not all semantically approved targets.
There are 281 bounded-query failures and 288 visible-answer mechanism holds.
The collector takes all 199 search-bearing candidates in a frozen hash-ordered
bridge/comparison interleave, 146 bridge and 53 comparison questions. Selection
precedes new native outputs and uses no development performance.

The collector runs one greedy native trajectory per selected question. A paired
continuation requires an answered error after exactly one search that added an
annotated fact but left support incomplete. One further public query must add
the remaining support within the existing two-search allowance. The source
history is retained token for token, with every previous sampled action masked
out. New query and canonical-answer tokens are targets; retrieved observations
remain conditioning. The control teacher for the same question is retained.
All targets use the original reference and canonical answer tags.

At most 128 structurally paired cases then receive greedy real-versus-matched
unrelated-result reader probes. The canonical target answer is removed from both
reader inputs. Pair selection is frozen before these reader outputs. All
structurally paired cases remain candidates for semantic case review, with reader
correctness and intervention outcomes retained as diagnostics. A student need
not already produce a correct target for a grounded supervised teacher to be
useful. At least 16 distinct reviewed pairs are required
before freezing the proposed training comparison. If the count is insufficient,
this remains a healthy census result with zero updates, not an automatic retry
or repeated four-question training set. This numerical gate is a pilot design
choice, not a coverage or power guarantee.

A fresh development set of 256 questions is frozen separately with hash
`3a07a3ac089152eabba885ad2d477c8a56d6d9ecf6e51480bf69001aba4d6029`.
The split excludes all earlier training, development, reserved audit and original
final IDs and normalized question hashes. All 1,024 screened training questions
remain excluded. The pinned source stream independently reconstructs the 256
rows. Their labels are absent from the collection input and private upload
folder. The later comparison will use the same fresh evaluation environment in
both arms and both seeds; its baseline must be measured on that new split.

The model generation EOS is explicitly recorded as 248044. Canonical supervised
answers retain tokenizer chat-end EOS 248046, matching the existing 101 replay
teachers. These are separate protocol roles. The collector checks the actual
loaded model EOS and passes it explicitly to the reader auditor. Real tiny Qwen
hybrid tests exercise successful pairing, matched controls, exact reloads,
mask tampering, forbidden optimizer artifacts and a healthy empty-pair result.
All 188 project and retained-run tests pass. Real-tokenizer preflight checks all
455 teacher masks and all 199 collection prompts. The largest prompt is 432
tokens and fits the complete action and observation allowance.

Account 3, `ekanshgit`, has 30 GPU hours before collection and is selected for the
private notebook `ta-hotpot-qwen35-continuation-pairs`. Account 4 also has 30 hours
and remains available for the second training seed. The collection source hash
is `26ccfa11e9750c80758966ee2f8f7a966d27f908d3c1fd02ead2caf27bb08e96`.
The input hash is
`db4c944195d3b18e990cd1889713fdf04a89b5fa78f00a75307327f22170a932`.
The model and starting adapter checksums remain the verified ordinary-SFT ones.
The internal collection cap is 5,400 seconds and notebook cap 6,300 seconds.
Eight native trajectories and up to eight reader actions must replay exactly
after fresh-base reload. Preserve original logs and partial outputs on failure.
A download problem never justifies resubmission. No job-completion automation
is created under the app rules; estimates and bounded current-task reviews are
recorded in `checks.json` after acceptance.

### Verified collection and recovery-case review

Account 3 collection version 1 completed in 1,371.94 diagnostic seconds. The
independent reviewer verified all 35 returned source files, the canonical input,
unchanged model and adapter weights, 199 native histories, and exact reloads of
eight histories and eight reader actions. There were zero optimizer updates and
no development questions scored. Only four cases passed the original useful
first-search requirement; two answered correctly in the real-evidence reader
probe. These are selected training diagnostics, not a development gain.

Before changing eligibility, `premise_census.py` counted the rejected source
states. Twenty-one answered errors, all bridge questions, were excluded solely
because the first search added no annotated fact. That earlier search receives
zero target mask in a continuation. The revised recovery curation therefore
allows an unhelpful first search. The correcting query must still be publicly
available, nonrepeated, evidence gaining, support completing, and within the
original two-search and token limits. Complete-support sources remain excluded.
The original accepted collection and its default curation behavior are preserved.

Reconstruction from the same verified native histories yields 23 structural
pairs. Case-specific semantic review approves 17 and rejects six. Rejections
include semantically valid EM-mismatched answers, unrelated queries that happen
to retrieve the label, ambiguous questions, and an anachronistic stadium claim.
`target-review.json` binds each decision to the exact teachers and source history.
Student reader correctness is diagnostic rather than a teacher eligibility gate.

### Matched broad replay and recovery continuation SFT

The preparation directory is `scratch/hotpot-repair/qwen35-paired-sft-v1`.
A fixed hash selects 16 of the 17 approved recovery cases before development
scoring. All 16 are bridge questions. Both arms retain all 101 earlier ordinary
teachers, using 112 broad replay slots and each new case once. Each arm performs
128 updates from the same verified nonzero ordinary-SFT adapter with fresh
AdamW. The control teaches complete ordinary trajectories. The treatment changes
only the 16 paired slots to native-prefix continuations and masks every earlier
sampled action. The unchanged parent is also evaluated.

Seeds 42 and 43 use the same pool, fresh development 256, shared 64-question
evidence-control subset, and production prompt. Within each seed, question order
and update count match across arms. Target tokens, contexts, and compute differ.
The evaluation corpus has 20,855 public documents, including the new development
contexts. Training teachers retain their original 8,754-document or
18,454-document environments. Freshness was rechecked against all current run
inputs on 5 December without overlap. The earlier 84/128 score belongs to another
evaluation split and is not this comparison's baseline.

Before updates, the 16 selected cases receive real versus matched distractor
reader probes. Their outputs cannot change the frozen training pool or schedule.
The independent reviewer rebuilds teacher histories, masks, queries, observations,
raw EM, paired contrasts, saved Adam steps, gradients, actual weight changes,
and exact fresh-base reloads. Four paired reader probes also replay after reload.
The internal cap is 7,200 seconds and notebook cap 8,100 seconds per seed. No RL,
audit scoring, final scoring, or automatic replacement run is included.

Both private training notebooks were accepted as version 1 on 5 December 2026.
Seed 42 uses account 3, `ekanshgit/ta-hotpot-qwen35-paired-sft-seed-42`, with
source `8a8b9e7c1ca8d57e2edbc57e3d8dfc125264d9f51042074d87ddcdad1f0c2229`.
Seed 43 uses account 4, `akshitad23/ta-hotpot-qwen35-paired-sft-seed-43`, with
source `a96247998526675f96c031850a0dbc0c9c832bd4eb06c9157e4fc70379308dca`.
The shared canonical input hash is
`bcad3a6ee2d57c113081b992ec0c58d520400060810d1181d1d00b548445ae18`.
All 37 packaged source files and the common input are identical across seeds.
Only training seed and account metadata differ. Pulled private notebook sources
match their frozen builds byte for byte.

Kaggle normalized both notebook titles by adding a hyphen before the seed
number. The local post-submission handle assertion failed after successful
acceptance. `acceptance.json` reconciles each actual URL against its returned
private metadata and exact source bytes. Neither run was resubmitted. The local
review wrapper accepts this documented identity normalization while retaining
all source, input, manifest and scientific checks. Its difference from the
accepted wrapper remains visible in the provenance report.

The project and comparison suite passed 187 tests. Five final targeted checks
also passed, including actual tiny-model training from nonzero adapter weights,
identical starts, saved Adam steps, fresh-base replay, and rejection of a changed
reader mask. The post-acceptance wrapper test checks the normalized identity and
still rejects changed visibility and returned source. Both jobs were initially
queued; no optimizer update or new accuracy result was observed at submission.
Estimated execution is 90 to 120 minutes after startup, with queue delay separate.
`checks.json` records current status and estimates. No job-completion automation
was created. `compare.py` aggregates verified terminal results by question across
the two seeds, retaining 256 unique questions rather than treating them as 512
independent observations.

## Ordinary-SFT RL mechanics in parallel with paired SFT

The completed census and stopping comparisons are not repeated. A separate
account-1 preflight in `scratch/hotpot-repair/qwen35-rl-mechanics-v1` tests the
remaining implementation question: whether a real Qwen3.5-9B sampled-policy
update fits the two-T4 profile and preserves the intended reference policy.
It does not depend on, modify, or select from the two running SFT comparisons.

The probe selects two existing four-sample training groups by a fixed hash rule
from the independently verified ordinary-SFT census. The first has mixed EM,
search use, and different standardized EM and F1 advantages. The second has mixed
EM and a successful two-search trajectory. These selected questions are not a
representative accuracy sample. All eight histories must replay exactly from the
ordinary-SFT checkpoint before either update. No new development or reserved
questions are scored.

EM and F1 each receive exactly one AdamW update from the same ordinary-SFT
adapter, with fresh optimizer, learning rate 1e-5, clip 0.2 and KL coefficient
0.01. Each question contributes equally, and each of its four trajectories
contributes equally within that question. The update accumulates one trajectory
at a time to avoid retaining eight forward graphs. Log probabilities and loss
cover generated query and answer tokens only; prompts and retrieved observations
remain conditioning. There is no format floor, positive search-count reward or
step-level shaping. The same bounded AMP retry rule retries the unchanged
sampled group and never drops a scheduled update.

The old policy and KL reference are both the ordinary-SFT adapter with state
hash `34f04b1f860236ac6d12e2775b5d380b94cc0682de46e8aafce5b0cd550e3512`.
Reference probabilities are detached, cached before updates, and independently
rechecked after restoring that adapter. A disabled-adapter pass records the
untouched base probabilities to detect accidentally choosing that base as the
reference. The first update must start at the cached old-policy probabilities.
The auditor rebuilds rewards, standardized advantages, clipped surrogate, KL,
action positions, masks, saved gradients, actual Adam steps and adapter changes.
Fresh-base reloads must reproduce baseline and both final action-probability
arrays exactly.

The selected groups contain 156 action targets per update and reach 925 history
tokens. Success would establish mechanics for these traces, not memory safety
at every 3,072-token history, a reward winner, or an accuracy improvement.
A tiny hybrid Qwen test performs both real gradient updates from nonzero LoRA
weights and rejects a substituted base reference and altered loss positions.
The internal cap is 2,700 seconds and notebook cap 3,600 seconds, with no automatic
retry or follow-on RL campaign. Account 2 remains available rather than repeating
an already completed census or stopping intervention.

The private account-1 notebook `ekanshkhullar/ta-hotpot-qwen35-rl-mechanics`
was accepted as version 1 at 09:33:29 IST on 5 December 2026. Source hash is
`cb57dccf9a7ee896a4487a67bcd93f990f57edab1cb8fbda7b0299d164edaaa0`;
canonical input hash is
`44346a32bc4dc1849e08f5937c6e9a18fd60af00fad8692b9211a841af5a1ee3`.
The pulled private source matches the 37-file frozen build byte for byte.
All 189 project and RL integration tests passed. Three further analytical
objective checks cover clipping, a nonzero KL gradient and detached reference.
The initial observed state is queued, with no optimizer update yet observed.
Estimated runtime is 15 to 25 minutes after startup, with queue delay separate.
The retained `review.py` verifies source, input, manifest and scientific records
before `finish.py` writes a compact artifact. Submission or a passing local test
alone does not establish a successful real 9B update.

## Training-only reward-risk audit

While the SFT comparisons and RL mechanics notebook run, the CPU-only audit in
`scratch/hotpot-repair/qwen35-reward-audit-v1` reuses the saved ordinary-SFT census.
It first reruns the accepted scientific auditor in memory, retaining the parent's
original review file and checksum. It then reviews every EM-zero sampled answer
against its public question and frozen source support. No checkpoint, reward,
parser, training selection, development score or reserved question changes.

Among 256 sampled episodes on 64 training questions, original EM remains 191
correct. The 65 mismatches span 24 questions. Conservative manual review marks
39 as supported answer variants, eight as clearly wrong, 15 as unsupported or
ambiguous, and three as missing answers or abstentions. These are qualitative
annotations on dependent training samples, not a replacement accuracy estimate.
Unresolved cases include corporate publisher scope, unsupported subgenres, and
whether an album question requests its artist or record label.

Examples of supported mismatches include Sarah J. Maas versus Sarah Janet Maas,
Palm Desert versus Palm Desert, California, and 40 versus 40 years. Eight
supported variants receive both EM zero and F1 zero, including United States or
America against American and explanatory negative answers against no. F1
therefore cannot resolve all answer-form differences.

Of 35 EM-zero episodes receiving partial F1 credit, 31 are supported variants
and four remain unresolved. Ten EM-zero episodes receive positive standardized
F1 advantage; all ten are supported variants in this review. This selected
census finds no clearly wrong answer with positive F1 advantage, but cannot
establish that F1 is safe on other samples. Absolute partial credit and positive
within-group advantage are reported separately.

Nine of the 16 mixed-EM groups have four supported answers after review. Two
contain a clear supported-versus-wrong distinction and five contain unresolved
cases. These counts indicate that much of the observed reward variation tests
canonical answer wording. They do not establish 16 clean factual-correction
learning groups or prove that the model used evidence. Retain original EM as the
primary metric and report answer-form retention separately in future reward
comparisons. Resolve ambiguous training cases before choosing the next RL pool;
do not silently rescore or filter the already frozen experiments.

`audit.py` rebuilds the source-verified case packs. `review_cases.py` retains the
explicit case-specific judgments. An independent numeric check confirms all 65
raw episode hashes, unchanged EM and F1, and advantages recomputed without the RL
helper. The compact artifact is
`artifacts/hotpot_qwen35_reward_risks_review.json`. There are zero new optimizer
updates and zero new development questions scored by this audit.

## Frozen learned reranking and citation-selection pilot

The implementation in `scratch/hotpot-repair/qwen35-rerank-citations-v1` keeps
the verified ordinary-SFT Qwen3.5-9B adapter fixed. Research and local inspection
found two distinct gaps. The repository already contains a legacy BGE-base
hybrid top-100-to-10 experiment reporting 150/300 correct versus 140/300, with a
paired interval spanning no gain. Its historical adapter is missing, so that
report does not establish a gain for the current verified policy. The current
`citation_support` helper measures retrieved gold-title recall, not whether an
emitted citation supports an answer.

[IRCoT](https://aclanthology.org/2023.acl-long.557/) supports adapting later queries
to earlier retrieval and reasoning. The current tool policy conditions on search
history, and continuation SFT teaches selected query corrections, but neither is
an isolated IRCoT reproduction. [RankRAG](https://proceedings.neurips.cc/paper_files/paper/2024/hash/db93ccb6cf392f352570dd5af0a223d3-Abstract-Conference.html)
jointly trains an LLM for ranking and generation. This pilot instead isolates an
off-the-shelf ranking model. [BEIR](https://arxiv.org/abs/2104.08663) motivates
retaining BM25 and measuring additional ranking cost. None predicts the result
for this checkpoint or bounded corpus.

The comparison freezes 128 fresh project-development questions, disjoint from
all recorded training, development, audit and original final IDs and normalized
question hashes. Selection uses pinned source order without annotation or
performance filtering. Fresh-question hash is
`4c7b0a0f83f95585b43c07670fd3c86aa0fcdae7922a301df41490b11a42ecfa`.
The shared corpus contains 19,661 public documents. Original document text wins
title conflicts. The canonical input hash is
`527acbdb3be107c95959a7f104a84b7763847a4ba22bec42ab5a9e36f47cdba9`.
Reserved audit, original final and original citation-evaluation questions stay
unscored.

The primary control retains BM25 top three. Treatment changes only search-result
ordering, scoring the same BM25 top 20 and selecting three. Initial prompts and
first generated actions must match. The scorer receives the public question,
current query, title, and exact retained body prefix, with no answer or support
label. It cannot score hidden document tails. Score ties retain BM25 candidate
order. Both arms keep production instructions, greedy decoding, two searches,
512 action tokens, 256 observation tokens and 3,072 history tokens. Final evidence
maxima match; candidate-scoring compute and realized trajectories differ.

The frozen [BGE reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) revision is
`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`. Its FP16 parameter hash is
`650fa8eada3ab6cf765facd9972f2b41d9d30056e7a8faa2f05242edfd8437c5`.
It scores batches of four with a 512-token pair cap. All candidate titles, raw
scores, tokenized inputs, masks, ties and ranking times are retained. Fresh
same-device reloads must reproduce scores for two query contexts. A supplementary
CPU check recomputes eight pair scores under a declared numeric tolerance.
Off-the-shelf training overlap with public Hotpot data is not certified absent.

Each arm has 32 matched-length corpus-distractor controls and eight fresh-base
natural replays. Reports include EM gains and regressions, intervals, search and
budget stops, literal coverage, common baseline strata, and changed observations.
An offline calculation keeps baseline queries fixed to separate selection
coverage from subsequent query changes. Top-20 prefix support availability is
an unbudgeted diagnostic opportunity count, not deployment evidence or promised
answer gain. A reranker cannot restore a missing candidate or a fact absent from
all retained prefixes, and direct relevance can still discard a useful bridge.

[ALCE](https://arxiv.org/abs/2305.14627) separates answer correctness and citation
quality and evaluates claim support using NLI. Its long-form evaluation is not
automatically a validated short-answer Hotpot metric. The independent citation
sidecar uses 32 ID-selected baseline cases after both primary evaluations. It
keeps each original answer fixed and selects at most two passage IDs, or abstains,
from passages actually visible in that trajectory. It performs no new search and
cannot replace an incorrect answer. The first two visible passages form a simple
selection control. Extra model calls and tokens are reported separately.

Citation parsing rejects invented, duplicate or excess IDs. Coverage reports are
explicitly named gold-title and supporting-fact proxies. They are not entailment
scores. Question, unchanged answer, visible passage text and both citation choices
are retained for manual support review without revealing EM in that case pack.
A citation can be relevant yet fail the relation asked by the question. No ALCE,
AutoAIS, deployment-verifiability or accuracy-improvement claim follows from
valid references or annotation coverage alone.

The read-only evaluation helpers are extracted verbatim from the accepted SFT
runner, omitting its unused training code. All 192 project and pilot tests pass,
including real tiny hybrid inference, an exercised reranking intervention,
invalid-annotation retention, exact reloads and tamper rejection. The real pinned
BGE model also passes CPU inference in the project's Transformers 5.3.0
environment. Context7 supplied its nearest indexed 5.6.0 documentation, and the
actual pinned-version behavior was checked locally. There are zero optimizer
updates. Internal cap is 5,400 seconds and notebook cap 6,300 seconds. No automatic
retry, reranker training, query-rewrite arm or reward change is included.

### Verified 9B RL mechanics result

Account 1 version 1 completed in 640.12 diagnostic seconds. The independent
review verifies all 37 accepted source files, canonical input, raw rewards,
within-question advantages, action positions, objective, gradients, saved Adam
steps, weight changes and fresh-base action-probability reloads. One local
`sft_comparison.py` difference is disclosed; the reviewer imports the accepted
returned source. No production adapter or frozen experiment input changes.

EM and F1 each perform one successful update, with zero overflow retries and AMP
scale 128. All 496 LoRA tensors change in each arm. Independent unscaled gradient
norms are 1.6353 for EM and 3.8419 for F1, before clipping. Current and cached old
log probabilities agree exactly at the initial update. Each objective covers
156 action targets and 4,939 context tokens on eight sampled histories. Base
weights remain unchanged. The old policy and restored reference are the ordinary
SFT adapter, distinguishable from the disabled-adapter base. Baseline and both
final adapters reproduce their action log probabilities exactly after reload.

Maximum allocated CUDA memory is 7.62 GiB on device 0 and 10.93 GiB on device 1.
Reserved allocator peaks are 7.90 and 11.28 GiB. Each accumulated update takes
about 42 seconds. The post-update sampled k3 KL diagnostic is 0.0270 for EM and
0.0383 for F1. These selected-sample values are not a full-distribution KL or a
reward-quality comparison. The tested maximum history remains 925 tokens, so
this result does not establish feasibility for every 3,072-token rollout. There
are zero development evaluations and no accuracy-improvement claim. The compact
record is `artifacts/hotpot_qwen35_rl_mechanics_review.json`.

### Verified paired-SFT outcomes

Both accepted version-1 runs passed independent review on 5 December. All 37
returned source files per seed match their frozen builds. The complete input,
source digests, shared fresh-development reconstruction, original teacher
histories, continuation masks, shared starts, finite gradients, actual Adam
steps and fresh-base outputs pass. The unchanged baseline histories match
exactly across seeds. Each arm completes all 128 updates, including exactly 16
continuation replacements in treatment. Local `sft_comparison.py` differences
and the documented canonical-handle review supplement remain disclosed. The
reviewers use accepted returned implementations.

| Seed | Starting checkpoint | Additional ordinary SFT | Continuation SFT |
| --- | --- | --- | --- |
| 42 | 161/256 | 155/256 | 145/256 |
| 43 | 161/256 | 159/256 | 162/256 |

These are new development questions and a 20,855-document evaluation corpus.
Earlier scores such as 84/128 belong to other splits and are not their baseline.
In seed 42, continuation gains 13 and loses 29 versus the start. Its paired
change is -6.25 percentage points, interval -11.33 to -1.56. Against additional
ordinary SFT it gains five and loses 15, change -3.91 points, interval -7.42 to
-0.78. In seed 43, continuation gains 16 and loses 15 versus the start, change
+0.39 points, interval -3.91 to +4.69. Against additional ordinary SFT it gains
six and loses three, change +1.17 points, interval -0.78 to +3.52.

A question-clustered descriptive bootstrap averages the two seed-specific changes
on each of the same 256 questions. Continuation minus starting checkpoint is
-2.93 points, interval -7.23 to +1.37. Continuation minus ordinary control is
-1.37 points, interval -3.52 to +0.78. These are not 512 independent examples,
and two seeded schedules do not establish a seed-population estimate. The seed
also changes which 11 broad replay examples repeat, while preserving common
coverage and within-seed method matching. There is no multiple-comparison
adjustment. The continuation gain fails the predeclared replication decision.
Retain the unchanged ordinary-SFT starting adapter.

The baseline searches on 121 questions, executes 140 searches, takes a second
search on 19, and hits the search limit on 14. Ordinary control executes 213
and 175 searches, with 48 and 43 second-search questions and 38 and 35 search
limits. Continuation executes 246 and 200 searches, with 85 and 60 second-search
questions and 56 and 36 limits. Literal support completes on 52 baseline
questions, 63 and 54 ordinary questions, and 68 and 59 continuation questions.
Higher support coverage does not establish an overall answer gain.

Matched evidence controls still demonstrate useful retrieval on their shared
64-question subset: real evidence produces eight net additional baseline correct
answers, 17 and 15 ordinary-control answers, and 16 and 15 continuation answers
versus distractors. Searched subsets and whole trajectories differ across
methods, so these are not comparable per-query causal effects. The 16 selected
pretraining reader probes answer 12 correctly with real correcting evidence and
zero with distractors, with exact reloads in both runs. That confirms useful
teacher evidence on these selected states, not a generalization benefit.

Seed 42 ordinary and continuation consume 1,983 and 1,964 target tokens, with
59,135 and 62,746 conditioning tokens. Seed 43 consumes 2,038 and 2,019 target
tokens, with 60,403 and 64,014 conditioning tokens. All 496 adapter tensors
change in each trained arm. Three bounded AMP retries per seed-42 arm end at
scale 16; four per seed-43 arm end at scale 8. No scheduled update is skipped.
Each arm saves three gradient snapshots and Adam step 128. Runtime is 5,210.49
seconds for seed 42 and 5,161.25 for seed 43. Tokens and compute are not matched.

The post-hoc `failure_census.py` finds that 19 of seed 42's 29 continuation losses
and eight of seed 43's 15 losses end at the search limit. Fourteen regression IDs
are shared between seeds. Among those shared cases, later queries sometimes
switch the entity, season, location or book. Several other losses change answer
form, including a numeral or expanded name, so EM loss is not automatically a
semantic reasoning failure. None of the lost search-limit cases has all literal
annotated support visible; missing literal support is itself only a proxy.
Do not infer that a stop-only rule fixes these cases or that all extra searches
were unnecessary. The unchanged parent remains the reference while the separate
learned-ranking experiment proceeds.

`artifacts/hotpot_qwen35_paired_sft_review.json` contains the compact two-seed
record. Per-seed `verified-review.json`, `paired-cases.json` and
`failure-census.json` retain the underlying comparisons and regression flags.
All completed checks are terminal with no pending automation or repeat launch.

### Accepted learned-ranking pilot

Account 2 accepted private notebook
`khullarekansh/ta-hotpot-qwen35-rerank-citations` version 1 at 13:46:12 IST on
5 December. Source SHA256 is
`01767adf35b395bbb8a49415b566fea26fe376f366613b1c0cde65cd7f102c73`.
The pulled source matches the 39-file frozen build byte for byte and remote
metadata verifies private visibility and the exact dataset. The initial
execution is loading model weights; a timed-out file transfer reports its own
resume attempt. No notebook replacement or settings change follows that transfer
message. The 40-to-60-minute initial forecast is conditional on setup and queue
time and will be revised from actual evaluated-question timings. Current progress
and bounded caps remain in `checks.json`. There is no automatic retry or job
completion automation.

### Metadata failure and corrected version 2

Version 1 terminated before evaluating any question. Its exact returned source,
canonical input, adapter bytes, failure JSON and logs are preserved in
`qwen35-rerank-citations-v1`. The independent failure review verifies all 39
source files and the unchanged input. The error is `TypeError: Object of type set
is not JSON serializable`, raised while writing `ranker_loading.json` from raw
library loading diagnostics. There is no reranking or citation result, no natural
trajectory output, and no optimizer artifact from that attempt. The earlier
weight-transfer timeout had resumed and is not the terminal cause.

The corrected directory is `scratch/hotpot-repair/qwen35-rerank-citations-v2`.
The actual tiny hybrid regression first reproduces the same failure with
set-valued loading metadata, then passes after the logging fix. The fix converts
top-level sets to sorted JSON lists while preserving every diagnostic field.
The real pinned BGE preflight now includes its actual normalized loading metadata
in the saved record. All 192 project and pilot tests pass again. The earlier test
used an empty dictionary and missed this library return-type detail.

An explicit correction record and source diff verify that data, weights,
prompts, scoring, candidate selection, citation behavior and budgets remain
unchanged. Only metadata handling, its regression checks, and expected accepted
version bookkeeping change. The existing private dataset is reused byte for
byte. Version 1 stays terminal; the user's request to continue implementation is
handled with one reviewed correction, not an unbounded automatic rerun.
A further terminal failure will be preserved and reported without a third
submission automatically.

The same account-2 notebook accepted corrected version 2 at 13:59:23 IST on
5 December. Corrected source SHA256 is
`58f3e553f0e86d8dff8b05394ba8ae3fe8a97721838579d022882ba1db373a75`.
Input SHA256 remains
`527acbdb3be107c95959a7f104a84b7763847a4ba22bec42ab5a9e36f47cdba9`.
Output collection requests exact version 2; review verifies that accepted
version before importing its returned independent auditor. Completion, gains and
citation support remain unproven until that review succeeds.

### Reviewed regressions and frozen pre-RL data gates

The 5 December follow-up retains ordinary-SFT128 and does not expand the failed
continuation recipe. `qwen35-rl-data-gates-v1/inspect_regressions.py` reconstructs
initial prompt tokens, generated actions and actually visible search observations
for all 14 continuation regressions shared by the two seeded schedules. The
case review is bound to the independently verified parent output hashes.

Seven cases end at the search limit in both seeds. Later queries switch the
entity, season, location or book, or repeat the same entity under another name.
The requested answer is sometimes visible, but the complete annotated relation
chain is not. These cases do not prove that forcing an answer would repair them.
Three other cases are supported variants in both seeds: Herbalife International,
the expanded Gaddafi name, and 9 instead of nine. William Calley is a mixed case:
seed 43 returns the supported expanded name; seed 42 repeats searches and gives
no answer. Treating all four as shared semantic answer failures would be wrong.

Two cases show answer selection problems under identical retrieved evidence.
The population comparison returns Huainan's population instead of naming the
larger city, Changchun. The Toy Story and Tarzan comparison changes yes to no
while its search mixes Disney and live-action Tarzan titles. The intended 1999
Tarzan paragraph is absent, so referent ambiguity limits the latter diagnosis.
The Bob Wills question remains unresolved. Its song paragraph credits Tommy
Duncan, while the question's King of Western Swing clue identifies Bob Wills.
That is not a clean factual training negative. Original EM remains unchanged.
All 14 questions remain development-only and enter no training pool.

`freeze_pool.py` freezes all 64 questions and 256 sampled episodes from the
verified ordinary-SFT census, their source hashes, original rewards, individual
mismatch judgments and mutually exclusive group strata:

| Reviewed stratum | Question groups |
| --- | --- |
| All four match canonical EM | 40 |
| Supported answers differ mainly in answer form | 12 |
| Unresolved specificity, wording or source scope | 8 |
| Supported answer versus clear error or abstention | 3 |
| No supported sampled answer | 1 |

Two of the three supported-error contrast groups also contain valid answer
variants penalized by EM. Only one alias-free mixed-EM group remains; its
negative is Unknown rather than a factual wrong answer. The canonical-positive
samples inherit their dataset labels and were not all independently reviewed
for entailment. This is a frozen diagnostic pool, not a training-ready campaign
or an automatic semantic reward model. No reward, parser or evaluation metric
changes. A broader fresh training-only collection needs question/target review
before generation and variant review afterward. Its environment decision awaits
the independent reranking pilot result.

The compact record is `artifacts/hotpot_qwen35_rl_data_gates_review.json`.
`shared-regression-review.json` retains the case-specific evidence and limits;
`frozen-training-pool.json` retains every included and held group. The scripts
rerun these checks without generating answers or updating weights.

### Accepted longer-rollout memory preflight

Account 1 accepted private notebook
`ekanshkhullar/ta-hotpot-qwen35-rl-memory` version 1 at 15:44:44 IST on 5 December.
Accepted source SHA256 is
`5da80dd51caa7ff45808e42cd20ca04a1af48f9444844bd3f825e74c26689b38`.
All 40 returned source files and scientific input must match the frozen build
before result review. Pulled notebook source already matches byte for byte, with
private visibility and the exact existing account-1 mechanics dataset. Input
SHA256 remains
`44346a32bc4dc1849e08f5937c6e9a18fd60af00fad8692b9211a841af5a1ee3`.
There is no new data upload, development scoring or deployment candidate.

The new `rl_memory.py` builds explicitly synthetic workloads from the eight
verified training trajectories. It repeats public conditioning and sampled action
tokens into separate mask blocks. These are not on-policy rollouts, valid new
task labels or generated retrieval chains. Source rewards supply gradient signs
only. The three profiles are 1,536 history tokens with 256 action targets,
2,816 history tokens with 1,536 action targets, and 3,072 history tokens with
1,536 action targets. The middle profile uses the production prompt, action and
observation budget dimensions. The last exceeds the production initial-prompt
cap and is a context stress test only. Dense action positions matter because
vocabulary projection memory grows with their count.

Each profile starts from the original ordinary-SFT adapter and fresh AdamW,
caches old and ordinary-SFT reference probabilities, accumulates eight episodes,
and attempts one disposable update. Checks require finite gradients, exact
initial old/current probabilities, actual Adam steps, true adapter changes,
unchanged base weights and fresh-base probability reloads. One long episode per
successful profile is reloaded exactly, along with all eight original baseline
probability traces. An out-of-memory or persistent overflow stops larger
profiles and preserves the failure, partial adapter and optimizer. No replacement
run or automatic memory workaround is included. A separate saved-step census
also checks partial optimizer states, including a failure after an Adam step.

All 199 project and new checks pass. Six focused memory checks include real tiny
hybrid updates, reloads, an injected OOM stop, dense action masks and tamper
rejection. The real tokenizer preflight reconstructs all eight parent episodes
and all three workload hashes. The provenance self-test checks 40 exact files,
input adapter checksums and rejection of a modified returned source. Internal
runtime cap is 2,700 seconds and notebook cap is 3,600 seconds. Test outputs are
stress-only and cannot replace the reference adapter.

The initial observed state is queued. The corrected account-2 reranking and
citation pilot also remains queued, with no evaluated questions. Its earlier
wall-clock completion forecast is superseded by that queue delay. Neither
RUNNING nor successful submission establishes evaluation or optimizer progress.
Run-local checks retain conditional execution estimates and actual observations;
there is no completion automation, duplicate launch or claimed GPU result yet.

## December 2026 retrieval, reasoning, Stage 1 RFT, Stage 2 Dr. GRPO, and final 500-test evaluation

On 5 to 6 December 2026, five root causes behind the `161/256` locked-dev plateau were isolated and resolved on `Qwen/Qwen3.5-9B` (revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`):

1. **Passage truncation:** The 96-token passage cap truncated 44.7% (229/512) of gold supporting HotpotQA paragraphs; raising the cap to 256 tokens (`src/posttrain/rl/env_upgrade.py`) reduced truncation to 0.6% (3/512).
2. **Hard search-limit aborts:** Replacing hard `search_limit` empty-string termination with a single graceful final-answer turn (`SEARCH_LIMIT_NOTICE`, masked as `action=False`) eliminated all empty aborts.
3. **Multi-hop retrieval:** Replacing BM25-only with Hybrid BM25 + dense `BAAI/bge-small-en-v1.5` RRF (`top_k=20`) + `BAAI/bge-reranker-v2-m3` (`k=3`) added +10.55 pp EM over 256-token BM25 alone; `k=5` regressed -1.95 pp vs `k=3` (`artifacts/hotpot_qwen35_k5_gated_review.json`).
4. **Explicit `<think>` reasoning and single-model adapter gating:** Bare-tag `ordinary-SFT128` emitted zero non-tag reasoning characters across all 256 dev questions, whereas untouched 9B with `explicit_think_2shot` (`B1`) reached 93.4% complete support visibility. Combining untouched 9B `<think>+<search>` gathering with `ordinary-SFT128` final extraction (`G2`, `artifacts/hotpot_qwen35_gated_v2_review.json`) reached `204/256` (79.69% EM, 0.8747 F1, 0 aborts).
5. **Unseen multi-hop harvest, Stage 1 `<think>`-RFT SFT, and Stage 2 Native-BF16 Dr. GRPO:** Screening 512 disjoint unseen HotpotQA training questions (`artifacts/hotpot_qwen35_rft_rl_pool_review.json`) yielded 427 unique verified `<think>+<search>+<answer>` trajectories (167 with searches), 58 unseen mixed-EM RL groups (41 low-F1 `< 0.5`), and 84 mixed-F1 groups. Four Stage 1 Kaggle SFT ablations (`artifacts/hotpot_qwen35_think_rft_sft_review.json`) peaked at `S1-427` (1 balanced epoch, `r=8`, `lr=1e-5`, 0 FP16 overflows: `201/256` = 78.52% EM, 0.8623 F1). Stage 2 Native-BF16 Multi-Turn Dr. GRPO / DAPO on Colab `NVIDIA A100-SXM4-40GB` (`scripts/run_stage2_colab_drgrpo.py`, `artifacts/hotpot_qwen35_stage2_drgrpo_review.json`, 80 updates, `G=4`, `length_norm=64.0`, `lr=1e-5`, `beta=0.02`, `abstention_penalty=0.15`, `19.89 GiB` peak VRAM, `29.47` compute units used) produced `stage2_drgrpo_step_060` (`202/256` = 78.91% EM, 0.8682 F1, 0 aborts, 12% fewer search calls than Stage 1 BF16).

### Locked 256-question dev progression (hash `3a07a3ac...`, 20,855 docs)

| Stage / Arm | Type | EM | F1 | Support visible | Calls | Aborts | 64-q distractor control (all / searched) | Delta vs V0 (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `V0` (`ordinary-SFT128`, 96-tok BM25) | Single adapter, 0 `<think>` | 161/256 (62.89%) | 0.7069 | 42.2% | 140 | 14 | n/a | baseline |
| `A1` (`ordinary-SFT128`, 256-tok BM25) | Single adapter, 0 `<think>` | 170/256 (66.41%) | 0.7478 | 60.2% | 104 | 3 | n/a | +3.52 pp [-0.39, +7.42] |
| `B0` (untouched 9B zero-think, Hybrid+Rerank `k=3`) | Base model | 191/256 (74.61%) | 0.8336 | 89.8% | 69 | 0 | n/a | +11.72 pp |
| `B1` (untouched 9B `<think>`, Hybrid+Rerank `k=3`) | Base model | 194/256 (75.78%) | 0.8357 | 93.4% | 92 | 0 | +9.38 pp [+3.12, +17.19] / +26.09 pp | +12.89 pp [+6.64, +18.75] |
| `A3` (`ordinary-SFT128`, Hybrid+Rerank `k=3`) | Single adapter, 0 `<think>` | 197/256 (76.95%) | 0.8483 | 89.1% | 31 | 0 | +6.25 pp [+1.56, +12.50] / +50.00 pp | +14.06 pp [+8.98, +19.53] |
| `S1-427` (Stage 1 `<think>`-RFT, 1 ep `r=8`) | Single unified `<think>` | 201/256 (78.52%) | 0.8623 | 93.0% | 90 | 0 | +10.94 pp [+4.69, +20.31] / +31.82 pp (`r16-1ep`) | +15.62 pp [+9.77, +21.48] |
| **`stage2_drgrpo_step_060`** (Stage 2 Dr. GRPO) | **Single unified `<think>` RL** | **202/256 (78.91%)** | **0.8682** | **93.0%** | **81** | **0** | **+10.94 pp [+3.12, +18.75] / +33.33 pp** | **+16.02 pp [+10.55, +21.88]** |
| **`G2`** (`gated-v2`, `B1` search -> `SFT128` answer) | **Dual-phase adapter-gated** | **204/256 (79.69%)** | **0.8747** | **93.4%** | **92** | **0** | inherits `B1` evidence | **+16.80 pp [+11.72, +22.27]** |

Note on `stage2_drgrpo_step_060` vs `B1` on locked 256-dev: +3.12 pp [+0.39, +6.25] (+11/-3, +0.0325 F1). Account 2 reranking + citation sidecar (`khullarekansh/ta-hotpot-qwen35-rerank-citations` v2, 128 dev) achieved 29/29 (100%) syntax-valid citations and 13/13 (100%) complete support cited when visible.

### One-shot held-out 500-question final HotpotQA test evaluation

After freezing `stage2_drgrpo_step_060` (SHA256 `ae5fc75f...`), `G2`, `V0` (SHA256 `67dab8bb...`), and untouched `Qwen/Qwen3.5-9B`, we ran a single one-shot held-out evaluation across the 500 reserved HotpotQA validation test questions in `data/eval/test_ids.json` (400 bridge, 100 comparison; 0 overlap with `eval_ids`, `locked_256_dev`, or the 512-question training pool) over a matched-difficulty 20,855-paragraph open-book corpus (data SHA256 `23b96fcc...`, 0 missing gold titles), executed in parallel across Kaggle Accounts 3, 4, and 5 (`0.0` Colab compute units used; verified artifact `artifacts/hotpot_qwen35_final_500_test_review.json`):

| Arm | EM (500 test) | F1 | Bridge EM (400) | Comp EM (100) | Support visible | Calls | Aborts | Abstentions | Delta vs Raw 9B (95% CI) | Delta vs V0 (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `base_raw_96_bm25` (Raw untouched 9B, 96-tok BM25) | 142/500 (28.40%) | 0.3645 | 25.50% | 40.00% | 160/500 (32.0%) | 149 | 191 | 193 | baseline | -18.60 pp [-22.40, -14.80] |
| `v0_sft128_96_bm25` (`V0`, 96-tok BM25) | 235/500 (47.00%) | 0.5782 | 40.75% | 72.00% | 188/500 (37.6%) | 275 | 37 | 53 | +18.60 pp [+14.80, +22.40] | baseline |
| `b1_base_think_upgraded` (Untouched 9B `<think>`, Hybrid+Rerank `k=3`) | 291/500 (58.20%) | 0.7291 | 55.25% | 70.00% | 453/500 (90.6%) | 225 | 1 | 16 | +29.80 pp [+25.40, +34.20] | +11.20 pp [+7.40, +15.00] |
| **`stage2_drgrpo_step_060`** (Single unified `<think>` RL, Hybrid+Rerank `k=3`) | **293/500 (58.60%)** | **0.7295** | **55.50%** | **71.00%** | **446/500 (89.2%)** | **175** | **0** | **15** | **+30.20 pp [+25.80, +34.60]** | **+11.60 pp [+7.60, +15.40]** |
| **`g2_gated_v2`** (Adapter-gated `B1` search -> `SFT128` answer, Hybrid+Rerank `k=3`) | **304/500 (60.80%)** | **0.7566** | **57.75%** | **73.00%** | **453/500 (90.6%)** | **225** | **0** | **6** | **+32.40 pp [+28.00, +36.80]** | **+13.80 pp [+10.20, +17.20]** |

Key paired contrasts on the 500 held-out test questions (2,000 bootstrap resamples):
- `stage2_drgrpo_step_060` vs `base_raw_96_bm25`: **+30.20 pp [+25.80, +34.60]** (+164/-13, +0.3650 F1), eliminating all 191 hard aborts and raising complete support visibility from 32.0% to 89.2%.
- `stage2_drgrpo_step_060` vs `v0_sft128_96_bm25`: **+11.60 pp [+7.60, +15.40]** (+85/-27, +0.1512 F1) with 36% fewer search calls (`175` vs `275`) and 0 aborts (down from 37). Held-out 64-q matched-length distractor control: +4.69 pp [-1.56, +12.50] overall (+4/-1) and +15.00 pp [-5.00, +35.00] on the 20 searched control questions.
- `stage2_drgrpo_step_060` vs `b1_base_think_upgraded`: +0.40 pp [-1.60, +2.40] (+15/-13, +0.0004 F1) with 22% fewer search calls (`175` vs `225`) and 0 aborts.
- `g2_gated_v2` vs `base_raw_96_bm25`: **+32.40 pp [+28.00, +36.80]** (+171/-9, +0.3921 F1).
- `g2_gated_v2` vs `v0_sft128_96_bm25`: **+13.80 pp [+10.20, +17.20]** (+80/-11, +0.1784 F1).
- `g2_gated_v2` vs `b1_base_think_upgraded`: +2.60 pp [-0.20, +5.40] (+33/-20, +0.0275 F1), cutting abstentions from 16 to 6.
- `g2_gated_v2` vs `stage2_drgrpo_step_060`: +2.20 pp [-1.00, +5.40] (+37/-26, +0.0271 F1). Both final systems remain available as frozen options: `g2_gated_v2` maximizes held-out EM/F1 (`60.80% EM`, `0.7566 F1`), while `stage2_drgrpo_step_060` delivers a single unified `<think>` RL adapter with 22% fewer search calls (`58.60% EM`, `0.7295 F1`, 0 aborts).
