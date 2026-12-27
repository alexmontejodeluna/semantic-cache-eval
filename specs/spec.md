# When can an assistant reuse an answer it already gave?

Written on 27 December 2026, before any check was asked about the test questions.

## The problem

An answer cache saves the model call when somebody asks what was already answered. Word for word it hardly ever happens, so caches look for
a *similar* question. "Where does the delta start?" and "When was the delta formed?" are similar too. The customer gets a fluent, correct answer to
a question they did not ask, and nothing in the logs says so.

**Question for whoever decides:** how many calls can be saved if at most 1 in 100 requests may get somebody else's answer, and what has to
check the match?

## Data

- **Documents.** XQuAD in Spanish: questions about 240 paragraphs of Wikipedia, with their answers. Four questions per paragraph, so the
  look-alikes are real and written by people. Three rewordings of each one: a second translation from English by a 4B model, the same question as somebody else
  would write it in a chat (same model), and the question typed in a hurry (code). The rewordings are read one by one, with an AI assistant, before
  measuring. Those that ask for something else are taken out and listed in `data/review.json`.
- **Bank.** Banking77: real messages from customers of a bank, in English, labelled with one of 77 intents. Two messages with the same intent count
  as the same question. The labels have mistakes and some intents overlap, so part of the "wrong" reuses here are arguable.
- Design and test share no topic (documents) and no message (bank). The paragraphs of the live traffic of `ai-assistant-monitoring-eval` are out of the
  test set, because two of the ideas tested here were designed by looking at them.

## Set-up

The cache holds one half of the questions and then the other. A request is **known** if its question is stored, and **new** if it isn't.
The cache proposes the closest stored question (multilingual-e5-small) and a check says yes or no:

| Check | What it is |
|---|---|
| same words | the text without capitals, accents and punctuation |
| similarity | cosine of e5, or of a model trained on paraphrases (MiniLM) |
| similarity + code | and no difference in numbers, names, type of question or negation |
| learned | logistic regression on both similarities, shared words, the differences found by code and an inference model (mDeBERTa) |
| judge 2B, judge 4B | a local model that is asked if both questions ask for the same; its probability of "yes" |

**Added on 27 December after the design set was measured and before the test set was:** *learned + 4B*, the learned check with the opinion of the 4B judge
as one more number. It goes last in the table, as the dearest one. On the design set it saved more than the others in the bank. The most confident "wrong"
reuses of the bank were messages that ask the same and have different labels ("Is there a money transfer fee?", "Is there a charge for transfers?"), so the
wrong reuses of the chosen check in the bank's test set will be read one by one and reported apart. The rule does not change because of that. A threshold that spends the whole limit on the design set will go over it about half of the times, so each check is
also reported with the threshold that gave at most 0.5 wrong answers per 100 on the design set.

## What is measured

Per 100 requests, with half of them known: **calls saved** and **wrong answers**, that is, answers that belong to another question with another answer.
Then the same for any other share of known requests. Intervals by resampling paragraphs or intents, 2,000 times.

## Decision rule

1. The threshold of each check is the lowest one that gives at most **1 wrong answer per 100 requests** on the design set. It is not touched afterwards. Each set
   (documents, bank) has its own thresholds. The learned check is fitted on the design set too, and its threshold comes from scores of topics (or
   intents) that were left out of the fit.
2. On the test set, the check that saves most calls wins. A check that costs more (in the order of the table) has to save more than each cheaper one in
   at least 97.5% of the resamples; if it doesn't, the cheaper one stays.
3. A check whose wrong answers on the test set go over 1 per 100, interval included, is reported as not keeping its promise.
4. The time of the check is subtracted from the time of the call it saves.

## An alarm proposed by somebody else

In a pull request to `ai-assistant-monitoring-eval`, Massimiliano Brighindi proposed an alarm for loose caches: keep the length and the confidence of each
answer, and ring when they come back with different retrieval scores. He asked for an independent check with correct reuses. I run it as he froze it:

- streams of 200 + 1,000 requests with no cache, with a cache that only makes right reuses, and with a loose cache (similarity 0.90);
- alarms, and wrong answers before the alarm;
- his second idea, to review first the hits in which the type of question differs, against reviewing first the least similar ones, with the same number
  of reviews: **10% of the hits**.

My expectation, written now: the alarm detects reuse, not error, so it will ring as often with a cache that works well.

## After measuring

- `study.compare` applies the decision rule. It gives the **learned check** for documents and **similarity** for the bank. *Learned + 4B* saved more than the learned check on
  documents in 97.2% of the resamples and more than similarity in the bank in 95.8%; the rule asked for 97.5%.
- Item 3: with the interval included, no check except "same words" keeps the limit when its threshold spends all of it on the design set.
- My expectation about the alarm was right: it rang in all the streams with a cache that only makes right reuses.
- The wrong reuses of the bank were read after measuring: `data/bank_review.json`.
