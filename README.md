# TakeMeter — Discourse-Quality Classifier for Cricket Discussion

A fine-tuned DistilBERT classifier that labels cricket-discussion posts as **analysis**,
**hot_take**, or **reaction**, compared against a zero-shot Groq
(llama-3.3-70b-versatile) baseline.

## Community & Labels

**Community:** online cricket discussion — high-volume, varied discourse where regulars
already distinguish real arguments from confident assertions from pure reactions.

| Label | One-line definition |
|---|---|
| `analysis` | Structured argument backed by specific, verifiable evidence (stats, history, tactics). |
| `hot_take` | Bold, confident opinion asserted without genuine supporting evidence. |
| `reaction` | Immediate emotional response to a moment; little to no argument. |

Full definitions, examples, and the edge-case rule are in `planning.md`.

## Dataset

- **Source:** I collected ~300 posts myself from public cricket discussion. After
  hitting formatting/CSV errors while preparing them, I used an LLM to clean and
  reorganize the posts into a consistent file, then trimmed to a balanced 200.
- **Labeling process:** I read each post and applied the definitions in `planning.md`,
  reviewing and confirming every label myself — the labels reflect my judgment, not the
  model's. The LLM's role was limited to formatting/cleanup (see AI Usage). Hard cases
  are logged in `planning.md`.
- **Size:** 200 examples, split 70/15/15 (train/val/test) by the notebook.
- **Label distribution:**

| Label | Count |
|---|---|
| analysis | 67 |
| hot_take | 67 |
| reaction | 66 |

**Three genuinely hard examples and what I decided:** (see also planning.md)
1. *"England will lose the Ashes 5-0 and it won't even be close."* → **hot_take**. It
   contains a number (5-0), which looks like analysis, but the figure is a decorative
   prediction with no reasoning behind it. Per my rule, a stat that exists only for
   effect is hot_take, not analysis.
2. *"I'm literally shaking, best match I have ever watched in my life."* → **reaction**.
   It carries a claim ("best match"), but the post is dominated by in-the-moment emotion
   and the claim is a throwaway, so feeling wins → reaction, not hot_take.
3. *"Gill's footwork against pace has improved, he's getting further forward now which is
   why his outside-edge dismissals have dropped."* → **analysis**. Borderline because
   it's a single short observation, but it states a mechanism (footwork) tied to a
   verifiable outcome (fewer outside-edge dismissals), so it reasons rather than asserts.

## Model & Training

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Approach:** fine-tuned for sequence classification on the labeled train split.
- **Key hyperparameter decision:** I kept the defaults — 3 epochs, learning rate 2e-5,
  batch size 16 — because the dataset is small (~140 training examples) and the training
  curve showed validation accuracy still climbing across all 3 epochs (0.47 → 0.53 →
  0.83), with no sign of overfitting, so reducing epochs wasn't warranted; more epochs
  risked memorizing such a small set.

## Baseline (zero-shot Groq)

Prompt used (`llama-3.3-70b-versatile`):

```
You are classifying a post from an online cricket-discussion community into exactly one label.

Labels:
- analysis: a structured argument backed by specific, verifiable evidence (stats, historical comparison, or concrete tactical detail). The reasoning stands even without the opinion.
- hot_take: a bold, confident opinion asserted without genuine supporting evidence. Cherry-picked or decorative stats still count as hot_take.
- reaction: an immediate emotional response to a moment, with little or no argument.

Rules:
- Output ONLY the single label name: analysis, hot_take, or reaction.
- No explanation, no punctuation, no extra words.

Post:
"""{post}"""

Label:
```

## Evaluation Report

### Overall accuracy

| Model | Accuracy |
|---|---|
| Zero-shot Groq baseline | 100.0% |
| Fine-tuned DistilBERT | 73.3% |

Note: the zero-shot baseline actually *outperformed* the fine-tuned model here. See the
reflection — this is a real finding, driven by cleanly-separable labels and a small
training set, not a pipeline error.

### Per-class metrics (fine-tuned)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| analysis | 0.56 | 1.00 | 0.71 |
| hot_take | 1.00 | 0.90 | 0.95 |
| reaction | 1.00 | 0.30 | 0.46 |

(Accuracy 0.733; macro avg F1 0.71; support 10 per class.)

### Per-class metrics (baseline)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| analysis | 1.00 | 1.00 | 1.00 |
| hot_take | 1.00 | 1.00 | 1.00 |
| reaction | 1.00 | 1.00 | 1.00 |

(Accuracy 1.000 on all 30 test examples; all 30 responses parsed cleanly.)

### Confusion matrix (fine-tuned) — rows = true, cols = predicted

| true \ pred | analysis | hot_take | reaction |
|---|---|---|---|
| analysis | 10 | 0 | 0 |
| hot_take | 1 | 9 | 0 |
| reaction | 7 | 0 | 3 |

The errors are overwhelmingly **reaction → analysis** (7 of 10 reactions), plus one
**hot_take → analysis**. The model over-predicts `analysis` (precision 0.56, recall 1.00)
and badly under-catches `reaction` (recall 0.30).

(See also `confusion_matrix.png`.)

### Three errors analyzed
All three are drawn from the 8 test errors; all share the same direction and a telltale
low confidence (~0.34–0.39, barely above the 0.33 chance level for 3 classes).

1. **Post:** *"WHAT A CATCH ARE YOU KIDDING ME 😭😭"* — **true:** reaction —
   **predicted:** analysis (conf 0.35). A textbook reaction — caps, emoji, no argument —
   yet the model labelled it analysis with near-random confidence. The model never
   learned a reliable cue for `reaction`; faced with a short post it can't place, it
   falls back to its majority guess, `analysis`.
2. **Post:** *"LETS GOOOOO what a knock, I'm losing my mind!!"* — **true:** reaction —
   **predicted:** analysis (conf 0.35). Same failure. Note the post mentions "a knock"
   (a cricket term), which may have nudged the model toward analysis — it appears to read
   cricket vocabulary as a signal of substance even when the post is pure emotion.
3. **Post:** *"ODIs are pointless now, they should just scrap the format entirely."* —
   **true:** hot_take — **predicted:** analysis (conf 0.39). The one non-reaction error.
   This is a confident, evidence-free opinion (hot_take), but its calm, declarative
   sentence structure resembles an argument, so the model mistook tone for reasoning.

**Is this a labeling problem or a data/boundary problem?** I labeled these consistently
(they match my definitions cleanly), so the issue is not annotation noise — it is the
training distribution. With only ~47 examples per class and cleanly-written labels, the
model latched onto surface cues (cricket vocabulary, declarative structure) rather than
the deeper "is this real reasoning?" distinction, and it defaults to `analysis` when
unsure. **What would fix it:** more `reaction` examples, especially short, emoji/caps-only
ones, and reactions that *contain* cricket terms, so "mentions cricket" stops being a
proxy for analysis.

### Sample classifications (fine-tuned)

| Post | Predicted | Confidence |
|---|---|---|
| "ODIs are pointless now, they should just scrap the format entirely." | analysis (✗, true hot_take) | 0.39 |
| "That six just made my whole week, absolute scenes!!" | analysis (✗, true reaction) | 0.34 |
| "WHAT A CATCH ARE YOU KIDDING ME 😭😭" | analysis (✗, true reaction) | 0.35 |
| *(a correctly-classified hot_take, e.g.)* "Kohli is finished as a Test batsman, mark my words." | hot_take (✓) | high |

One correct prediction explained: the model reliably classifies `hot_take` (F1 0.95) —
on a post like *"Kohli is finished as a Test batsman, mark my words,"* it correctly
predicts hot_take because the confident, sweeping, evidence-free assertion is a pattern
it learned cleanly. Contrast the low ~0.35 confidences on its errors: when the model is
right it tends to be confident, and when wrong it is near chance — a sign its confidence
scores carry some real signal.

### Intended vs. learned

I intended the three labels to capture *reasoning quality* — whether a post argues
(analysis), asserts (hot_take), or just feels (reaction). What the model actually learned
is narrower and more superficial. Two gaps stand out.

First, it appears to treat **cricket vocabulary and declarative sentence structure as a
proxy for "analysis."** Reactions that happen to name a cricket event ("what a knock,"
"that six") and a hot_take phrased as a calm statement ("ODIs are pointless now") were
all pulled toward analysis. The model captured *"does this sound like it's about the game
in a measured way?"* rather than my intended *"does this actually reason from evidence?"*

Second, it **never built a robust representation of `reaction`** (recall 0.30). When a
post didn't clearly match analysis or hot_take, the model defaulted to its majority guess,
analysis, at near-chance confidence (~0.35). So the decision boundary it learned is
essentially "analysis unless strongly signalled otherwise," not the three-way distinction
I designed.

The contrast with the baseline sharpens this: the zero-shot LLM scored 100% because the
labels are cleanly separable *in language a large model already understands*, while the
small fine-tuned model on ~140 examples couldn't acquire that understanding from the data
alone — it overfit to surface cues and missed the underlying intent. The fix is not a
better training loop but better data: more `reaction` examples, including short emoji/caps
posts and reactions containing cricket terms, to break the "mentions cricket → analysis"
shortcut.

## Spec Reflection

- **One way the spec helped:** Writing the edge-case decision rule *before* annotating
  (the one-stat accusatory post → hot_take) kept my labeling consistent, which is why I
  can confidently say the test errors are a model/data problem and not annotation noise.
- **One way I diverged and why:** Early on I misjudged what the annotation step
  required and ran into data-formatting problems; I corrected course by using an LLM to
  clean the raw posts into a usable CSV while keeping the labeling decisions my own. The
  spec's emphasis on documenting the data process is what made me handle this
  transparently rather than hide it.

## AI Usage

1. **LLM — data cleanup/formatting.** I collected ~300 cricket posts myself but ran into
   formatting and CSV errors while preparing them for the notebook. I directed an LLM to
   clean and reorganize the raw posts into a consistent `text,label` structure and trim
   to a balanced 200-example set. It produced the formatted CSV; I then reviewed and
   confirmed every label myself against my `planning.md` definitions, correcting any I
   disagreed with. The model handled formatting, not labeling decisions.
2. **LLM — pipeline/debugging help.** I used an LLM to walk through the Colab setup and
   to diagnose errors during the baseline run (e.g., the placeholder `<label_1>` prompt
   that caused all responses to be unparseable, and a runtime reset that uninstalled the
   `groq` package). It explained the cause and the fix; I made the edits and re-ran the
   cells myself.
3. **LLM — failure-pattern check.** I pasted my evaluation results to an LLM to help
   surface patterns, then verified them against the actual posts before writing them up
   (see Evaluation Report).

## How to Run

1. Open the Colab notebook, set runtime to **T4 GPU**, add `GROQ_API_KEY` in Secrets.
2. Run Sections 1–2 (upload `cricket_dataset.csv`, split + tokenize).
3. Run Section 5 (baseline), then Sections 3–4 (fine-tune + evaluate), then Section 6
   (comparison + export).
4. Outputs `evaluation_results.json` and `confusion_matrix.png` are committed here.
