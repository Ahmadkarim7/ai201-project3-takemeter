# TakeMeter — Planning

> Design decisions for a fine-tuned discourse-quality classifier on cricket discussion.

## 1. Community

**Chosen community:** online cricket discussion (e.g., r/Cricket and cricket match threads).

Cricket discourse is high-volume, text-heavy, and varies enormously in quality within a
single thread — the same match thread contains rigorous tactical breakdowns, confident
evidence-free hot takes, and pure emotional reactions side by side. That natural variety
is exactly what a classification task needs: the labels map onto a distinction regulars
already make ("that's a real read on the game" vs. "that's just a hot take" vs. "lol same").

## 2. Labels (3 labels)

- **analysis** — A structured argument backed by specific, verifiable evidence:
  statistics, historical comparison, or concrete tactical observation. The reasoning
  would still stand if you stripped out the opinion framing.
  - Example A: "Bumrah's average drops in the powerplay because the new ball still
    swings before the lacquer wears off."
  - Example B: "India lost this Test because they kept bowling short on a slow, low
    pitch. On surfaces like this you have to pitch it up."

- **hot_take** — A bold, confident opinion stated without genuine supporting evidence.
  It might be correct, but the post asserts rather than argues. Decorative or
  cherry-picked stats that exist only to sound credible still count as hot_take.
  - Example A: "Kohli is finished as a Test batsman, mark my words."
  - Example B: "T20 has completely ruined cricket and anyone who disagrees doesn't
    understand the game."

- **reaction** — An immediate emotional response to a specific moment. Little to no
  argument; the post is expressing a feeling in real time.
  - Example A: "WHAT A CATCH ARE YOU KIDDING ME 😭😭"
  - Example B: "I'm literally shaking, best match I have ever watched in my life."

## 3. Hard edge cases

**The one-stat accusatory post.** Example:
"Kohli is finished — his average since 2020 is under 30."

This sits between **analysis** (it cites a stat) and **hot_take** (bold, accusatory).

**Decision rule:** If the evidence is specific, verifiable, and would support the claim
even with the opinion framing removed → **analysis**. If the stat is vague,
cherry-picked, or decorative — just enough to *sound* credible — → **hot_take**. The
post above uses one selected stat for rhetorical effect rather than as part of an
argument, so → **hot_take**.

**Second edge case — reaction with a buried claim.** "That umpire decided the match,
worst officiating I've ever seen." This is emotional (reaction) but contains an
assertion (hot_take). **Rule:** if the post is dominated by in-the-moment feeling and
the claim is a throwaway → **reaction**. If the claim is the point and the emotion is
just tone → **hot_take**.

## 4. Data collection plan

- **Source:** I collected roughly 300 posts myself from public cricket discussion. While
  preparing the data I ran into formatting/CSV errors, so I used an LLM to clean and
  reorganize the posts into a consistent `text,label` file, then trimmed to a balanced
  200. I reviewed and confirmed every label myself against the definitions below — the
  labels are my own judgment, not the model's. (See the README AI Usage section.)
- **Target per label:** ~67 each (200 total) — achieved a near-balanced set.
- **If a label is underrepresented:** pull more from threads that skew toward it —
  match threads for reaction, strategy/discussion posts for analysis — until every
  label is ≥20%.

## 5. Evaluation metrics

- **Overall accuracy** — headline number, but not sufficient alone because it hides
  which boundary fails.
- **Per-class precision / recall / F1** — the real signal. I expect the
  analysis ↔ hot_take boundary to be the hard one, so per-class F1 shows if a class
  collapses.
- **Confusion matrix** — to read the *direction* of errors (e.g., analysis predicted as
  hot_take), pinpointing the boundary the model hasn't learned.

## 6. Definition of success

- **Minimum useful:** fine-tuned model beats the zero-shot Groq baseline on overall
  accuracy AND every class has F1 ≥ 0.55 (no class collapses).
- **Good enough to deploy:** overall accuracy ≥ 0.75 and analysis ↔ hot_take confusion
  below 25% of analysis cases — i.e., it reliably tells a real argument apart from a
  confident assertion.

---

## AI Tool Plan

- **Label stress-testing:** gave an LLM the three definitions + edge-case rule and asked
  for boundary posts; tightened definitions before annotating.
- **Annotation assistance:** I used an LLM to *clean and reformat* my collected posts
  into a consistent CSV after I hit formatting errors. The LLM did not decide labels — I
  reviewed and confirmed every label myself against my definitions. Disclosed in the
  README AI Usage section.
- **Failure analysis:** after training, paste misclassified test examples into an LLM,
  ask for patterns (label pair confused, length, sarcasm), then verify each myself.
