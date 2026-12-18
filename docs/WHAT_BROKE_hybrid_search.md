# What broke: hybrid search over the regulations

Written while building `copilot/regsearch/`. All numbers are on the blind set (150 answerable questions written
by a separate agent from the paragraph text, plus 25 the regulations don't answer) unless marked dev.

## 1. "Hybrid" was not the big win. The reranker was.

The pitch for hybrid search is that dense vectors catch paraphrases BM25 misses. Here hybrid beat BM25 by
6 points (66.0% to 72.0% in the top 5, CI 0.0 to +12.7): real, but small. A cross-encoder reranking the top 30
added 10.7 more. Once the reranker runs, it barely matters whether BM25 or hybrid chose the 30 candidates
(82.0% vs 82.7%). If I could keep only one piece, I'd keep the reranker.

The cost: 10x the latency on CPU (p50 about 1 second vs 116 ms). Fine for an analyst tool, too slow for a chat
reply at scale without a GPU or a smaller pool.

## 2. Half the misses are the right section, wrong paragraph

Of the 26 questions where the gold paragraph wasn't in the top 5, 13 had a top hit from the same section; of
the 50 found at rank 2 to 5, 33 lost rank 1 to a neighbour in the same section. Regulations are written as a rule
followed by numbered comments that repeat its words, so "right topic" is easy and "right paragraph" is hard.

This is exactly where a wrong citation looks most believable, so the citation check was tested on it: citing a
true sentence to a sibling paragraph of the same section was blocked 98.7% of the time, and citing a sibling's
sentence to the right paragraph 95.9%.

It also shows the limit of retrieval. "Customer told us 5 days after the card was stolen, what do they owe?"
brings back all three liability tiers ($50, $500, unlimited) in the top 3, ranked unlimited first. Picking the
$500 tier means doing date arithmetic, which is the synthesizer's job, not the retriever's.

## 3. The "don't answer" threshold is fragile

A threshold on the reranker's top score, picked on the dev set, declined 88% of unanswerable blind questions
and wrongly declined 11% of answerable ones. Two failure types:

- **Calibration across phrasing.** The 5-days-after-theft question above was declined (top score -1.0) even
  though the right paragraphs were ranked 1 to 3. A keyword phrasing ("consumer liability for stolen debit card reported after two business days") scores +7.1. Cross-encoder
  scores aren't comparable across phrasings, so one absolute threshold is the wrong tool.
- **Domain look-alikes get through.** "HIPAA rules for a hospital sharing patient records" scored 2.8 and was
  answered from the FCRA's medical-information rules; "state usury cap" matched a Reg Z comment; "overdraft fee
  per item under bank policy" matched the Reg E overdraft opt-in comments.

Not fixed. Next: decline on agreement (BM25 and dense both rank the paragraph highly) or a small classifier
on question type, then re-pick on a larger dev set.

## 4. My own test harness was wrong first

The first run of the citation fault injection said the check caught only 67% of changed numbers. The checker
was fine. My injector stripped punctuation from numbers like "1026.4" and then searched for "10264", so the
"fault" never changed the sentence and was counted as a miss. After an assert that every fault really changes the
text: 95.3%. The remaining 4.7% are numbers changed to a value that also appears elsewhere in the same paragraph.

## 5. Embedding 6,493 paragraphs on CPU took 40 minutes, and the first run died silently

The first background job produced no output and no file for 25 minutes before I noticed it had stalled. Now it
embeds in batches with progress lines and caches the vectors (float16, keyed by a hash of the text and model).

## Caveats

- Questions were written by an agent reading the paragraph, so they share some words with it. That favours BM25
  (keyword-style questions: BM25 69.8% vs natural 64.5%). Real analyst queries are probably harder.
- "Clean claims kept 100%" is easy because the claims are copied sentences. A generative model that paraphrases
  would fail the 70% word-overlap rule more often; that run needs an API key.
- Gold is a single paragraph. A looser score that also accepts another official comment on the same
  paragraph moves hybrid + rerank from 82.7% to 84.0% in the top 5. (Corrected Dec 18: an earlier version of
  this line said it also accepted the rule paragraph a comment explains. It did not: comment ids repeat the
  section number, so the check only linked comments to sibling comments. The ai-launch-gate case study uses a
  fixed check that does link rules and their comments.)
- Regulation text is a public summary corpus, not legal advice, and it is a snapshot of consumerfinance.gov
  as of Dec 17, 2026.
