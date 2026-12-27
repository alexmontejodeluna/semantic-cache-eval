# When can an assistant reuse an answer it already gave?

Companies keep the answers of their AI assistant to save calls to the model: if a question looks like an old one, the old answer is served. The trouble is
that "When were Tesla's patents restored?" and "Which entity decided to restore Tesla's patents?" look alike too. The customer gets a fluent, correct
answer to a question they didn't ask, and nothing in the logs says so.

This is a cache that checks whether the stored answer belongs to *this* question, and a measurement of what it saves and what it gets wrong.

**[Try the demo (English and Spanish)](https://alexmontejodeluna.github.io/semantic-cache-eval/)**: set how strict the cache is and see who gets somebody else's answer.

![Calls saved against wrong answers, for each check](docs/tradeoff.png)

## What I found

I allowed one wrong answer in every 100 requests at most, and set the threshold of each check on other questions. Then I measured on new ones, with half of the
requests asking something that had been asked before.

**Questions about documents, in Spanish** (paragraphs of Wikipedia)

<!-- documents -->
| What says yes | Calls saved per 100 | Wrong answers per 100 | Added time |
|---|---:|---:|---:|
| Same words | 3.0 (2.2–3.7) | 0.0 (0.0–0.0) | – |
| Similarity | 29.0 (27.5–30.5) | 1.0 (0.3–1.8) | 3 ms |
| Similarity + differences found by code | 29.9 (28.3–31.7) | 1.0 (0.3–1.9) | 3 ms |
| **Learned check** (chosen) | 49.7 (48.6–50.8) | 1.0 (0.3–2.0) | 73 ms |
| 2B model as judge | 42.9 (41.4–44.4) | 1.2 (0.5–2.0) | 740 ms |
| 4B model as judge | 49.2 (48.1–50.3) | 1.4 (0.7–2.2) | 1.9 s |
| Learned check + 4B judge | 50.3 (49.4–51.3) | 0.9 (0.2–1.9) | 2.0 s |
<!-- /documents -->

**Messages from customers of a bank, in English**

<!-- bank -->
| What says yes | Calls saved per 100 | Wrong answers per 100 | Added time |
|---|---:|---:|---:|
| Same words | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | – |
| **Similarity** (chosen) | 14.4 (12.5–16.3) | 1.3 (0.8–1.8) | 3 ms |
| Similarity + differences found by code | 13.1 (11.4–15.0) | 1.3 (0.8–1.8) | 3 ms |
| Learned check | 12.8 (11.1–14.6) | 0.8 (0.4–1.1) | 73 ms |
| 2B model as judge | 8.9 (7.3–10.7) | 1.2 (0.6–2.0) | 740 ms |
| 4B model as judge | 11.1 (9.3–12.9) | 0.9 (0.5–1.4) | 1.9 s |
| Learned check + 4B judge | 15.7 (13.7–17.9) | 1.0 (0.5–1.6) | 2.0 s |
<!-- /bank -->

- **Similarity alone leaves most of the saving on the table.** To stay within the limit it has to be so strict that it only reuses 56% of the questions about documents
  that it could. No accents and two typing slips are enough for it to miss: it reuses 11% of the questions typed in a hurry, and the learned check 98%.
- **A small learned check does the work of a language model.** It is a logistic regression over fourteen numbers: two similarities, shared words, what the code finds
  different, and whether one question follows from the other according to a small inference model. It saves as much as asking a 4B model, and it takes 73 ms instead of 1.9 s.
- **With real customers there is much less to save, and nothing clearly beats similarity.** People describe their problem in their own way, and a bank has many problems that sound
  alike. The best check saves 16 calls in 100 and similarity 14.
- **A threshold picked by eye is a trap.** With a similarity of 0.90 on e5, a common encoder, the documents would get 7.7 wrong answers per 100 requests and the bank 44.

By the rule I wrote before measuring, the choice for documents is **the learned check**. For the bank it is plain **similarity**: the learned check with
the 4B judge saves a little more, but in 95.8% of the resamples, and the rule asked for 97.5%. It is a narrow call: similarity went over the limit there, with 1.3 wrong answers per
100, and that combination stayed at 1.0.

### The limit is not a guarantee

A threshold that spends the whole limit on the design set goes over it about half of the times, and that is what happened: 7 of the 12 did.
If the limit matters, leave room. With a threshold set at half the limit, all of them stay under one wrong answer per 100, and the learned check hardly loses anything on documents. There, most intervals still reach past the limit:

<!-- margin -->
| With the stricter threshold | Documents: saved | wrong | Bank: saved | wrong |
|---|---:|---:|---:|---:|
| Similarity | 22.7 | 0.2 (0.0–0.5) | 9.1 | 0.4 (0.2–0.7) |
| Similarity + differences found by code | 28.3 | 0.6 (0.1–1.2) | 8.5 | 0.4 (0.2–0.7) |
| Learned check | 49.2 | 0.9 (0.2–1.8) | 9.3 | 0.4 (0.2–0.7) |
| 2B model as judge | 39.1 | 0.6 (0.2–1.1) | 3.3 | 0.3 (0.1–0.5) |
| 4B model as judge | 47.2 | 0.5 (0.1–1.1) | 9.5 | 0.7 (0.3–1.1) |
| Learned check + 4B judge | 49.6 | 0.7 (0.1–1.6) | 10.8 | 0.3 (0.1–0.5) |
<!-- /margin -->

And it depends on the traffic. The fewer questions are repeated, the more look-alikes there are for each good match: with the learned check on documents, wrong answers go
from 0.4 per 100 requests when 80% had been asked before to 1.6 when only 20% had.

## Who may see an answer

A cache shared by everybody is also a way to leak. Here an answer is only found again by requests with the same tenant, the same permissions, the same version of the
documents and the same instructions. Questions about oneself ("where is my order?") are never shared between people, even word for word. Without a tenant, nothing is kept.

That detector is strict on purpose: it also holds back "how do I activate my card", which has one answer for everybody. If your assistant only gives general help, pass your own.

## Use it

It is a proxy that speaks the OpenAI format. Put it in front of the model and point your application at it:

```bash
pip install -e ".[serve]"
answercache serve --upstream http://localhost:8080 --db answers.db     # the first time it downloads 600 MB of models, pinned by SHA-256

curl -si localhost:8090/v1/chat/completions -H "X-Tenant: shop" -H "X-Audience: public" -H "X-Documents: 2026-12" \
  -H "Content-Type: application/json" -d '{"model": "m", "messages": [{"role": "user", "content": "¿Cuánto tarda un envío a Canarias?"}]}'
```

| Header | Direction | What it is |
|---|---|---|
| `X-Tenant`, `X-Audience`, `X-Documents`, `X-User` | request | who asks and what they may read; your backend sets them, never the browser |
| `X-Answer-Cache: bypass` | request | always ask the model |
| `X-Answer-Cache` | response | `hit`, `miss`, `bypass` or `audit` |
| `X-Answer-Cache-Why`, `-Similarity`, `-Id` | response | why it was not reused, how alike it was, and the id to report it |

- It uses the learned check with the stricter threshold; `--check code` needs only the encoder.
- `DELETE /answers/{id}` stops serving an answer that somebody reported.
- `--audit 0.02` also asks the model about 2% of the hits and counts how many differ. `GET /metrics` has it in Prometheus format.
- Conversations with several turns, tools, pictures, streaming or a high temperature go straight to the model.
- The check in code needs no model: `answercache compare "¿Dónde empieza el delta?" "¿Cuándo se formó el delta?"`

## An alarm proposed by somebody else

In [a pull request](https://github.com/alexmontejodeluna/ai-assistant-monitoring-eval/pull/1) to an earlier project of mine, Massimiliano Brighindi proposed an alarm for loose
caches: remember the length and the confidence of each answer, and ring when the same answer comes back with other retrieval scores. He froze the rule and asked for an
independent check that included *correct* reuses. This is it, on questions he had not seen:

<!-- alarm -->
| 1,000 streams of 1,000 requests | Streams in which it rang | Answers reused | Right without the cache, wrong with it | The other way round |
|---|---:|---:|---:|---:|
| No cache | 0 | 0 | 0 | 0 |
| A cache that is always right | 1,000 | 775 | 40 | 39 |
| A loose cache (similarity 0.90) | 1,000 | 779 | 72 | 32 |
<!-- /alarm -->

It never rang without a cache. It also rang in every stream of the cache that is always right, which is what he had warned about: it detects *reuse*, not error. It tells
you that a cache was switched on, not that it is a bad one. The last two columns are the reason to care. The assistant behind the cache is right 63% of the time, so reusing its
answer to the same question changes a right answer for a wrong one as often as the opposite. The loose cache breaks more than it mends.

His second idea was to review first the hits in which the type of question changes (place, time or other). With 116 reviews, 10% of the hits of the loose cache, that finds
42 wrong reuses. Starting with the least similar finds 76, and starting with the lowest scores of the learned check, 113. In the replay where he found the idea it came out ahead.
His patterns look for accents, which nobody types in a hurry, but the order is the same without those requests: 42, 72 and 83 out of 85 reviews.

## What this doesn't show

- **The rewordings were written by a model.** A 4B model wrote two versions of each Spanish question, and I read all 1,108 with an AI assistant before measuring. We took out the ones that
  asked for something else: 77 of the 554 written "as somebody else would say it", 14%. If you test a cache with paraphrases made by a model, read them. People who ask the same thing
  use more varied words than these, and the bank is a better picture of that.
- **The labels of the bank are not perfect.** I read the 39 wrong reuses of the check chosen for the bank: 17 ask the same as the stored message, with another label ("Is there a transfer fee?" and
  "Is there a charge for transfers?"). They still count as wrong in the tables. The list is in [`data/bank_review.json`](data/bank_review.json).
- **The learned check was fitted for these two sets.** With your own questions, fit it again: the one for documents was fitted on 184 questions and their rewordings.
- **One question at a time.** Nothing here measures conversations, or answers that go out of date before their version of the documents changes.
- The share of repeated questions is a choice of mine. Look at yours before counting the savings.

## Reproduce it

```bash
pip install -e ".[study]"
python -m answercache.rewrite                      # rewordings, needs llama-server with the 4B model
python -m answercache.bench documents design       # what each check says; the same with `bank`
python -m answercache.study design                 # thresholds and learned check
python -m answercache.bench documents test && python -m answercache.answers
python -m answercache.study && python -m answercache.alarm && python -m answercache.timing
python -m answercache.plotting && python -m answercache.demo && python -m answercache.report
```

On two CPU cores it takes about nine hours, and it goes on from where it stopped. The question, the data, the checks and the decision rule were published before
measuring the test set: [specs/spec.md](specs/spec.md) and the history of this repository.

| Where | What |
|---|---|
| [`cache.py`](src/answercache/cache.py), [`service.py`](src/answercache/service.py) | the cache and the proxy |
| [`checks.py`](src/answercache/checks.py) | differences found by code, the learned check, the judges |
| [`study.py`](src/answercache/study.py) | thresholds, intervals and the decision rule |
| [`alarm.py`](src/answercache/alarm.py) | the check of the alarm |
| [`data/review.json`](data/review.json) | the rewordings that were taken out |
| [`report.py`](src/answercache/report.py) | fails in CI if a figure of this page doesn't match the results |

## Data and licence

Code under MIT. XQuAD (Google DeepMind, CC BY-SA 4.0) and Banking77 (PolyAI, CC BY 4.0) are downloaded and checked by SHA-256. The models are Qwen3.5 2B and 4B
(Apache 2.0), multilingual-e5-small (MIT), paraphrase-multilingual-MiniLM-L12-v2 (Apache 2.0) and mDeBERTa-v3-base-xnli-multilingual (MIT). Everything ran on a CPU, and no
question left the computer.

— Alejandro Montejo de Luna
