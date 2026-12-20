# Part D refusal investigation

The [original run](https://github.com/lrnyx/zomato-order-intelligence/tree/d8ed8f3/reports)
and [updated run](partD_support_assistant.md) cover the same 16 questions.
The standalone cosine sweep evaluates every question. In the original live flow
15 reached and passed the cutoff.
Security blocked the spoiled-food complaint first. The remaining refusals came
after generation when Qwen did not reproduce a complete policy and the paraphrase
test failed. Of 11 grounding refusals, 4 had recorded
cosines below 0.80 (0.2369, 0.7856, 0.4999, 0.3297). The other
7 did not reach that comparison. Prior logs cannot distinguish
empty text, detected abstention and new numerical claims for those cases.

## Single change

Qwen now selects an exact quote or abstention using constrained greedy decoding.
No generated paraphrase enters the response. The top policy, threshold and security
decisions were compared row by row and were unchanged. This removes the need
for a paraphrase check. Qwen can still select an irrelevant policy. An exact
reference quotation measures text agreement only. Independent student review of the first eight updated answers gives human mean accuracy 2.50/5 versus 3.50/5 from the automated judge on the same rows (mean absolute difference 1.000, 87.50% within one point). On Q3 the assistant quoted the pre-acceptance cancellation policy instead of the post-cooking policy; the student scored 1 while the judge scored 5. Both sets of scores are preserved.

|                                   |   Original |   Updated |
|:----------------------------------|-----------:|----------:|
| Security refusal                  |     1.0000 |    1.0000 |
| Threshold refusal                 |     0.0000 |    0.0000 |
| Grounding refusal                 |    11.0000 |    6.0000 |
| Reference quote                   |     3.0000 |    8.0000 |
| Different policy                  |     1.0000 |    1.0000 |
| Total refusals                    |    12.0000 |    7.0000 |
| Refused with reference in context |     9.0000 |    4.0000 |
| Mean accuracy                     |     2.8750 |    3.5625 |
| Mean groundedness                 |     2.5000 |    3.0625 |
| Mean relevance                    |     2.3750 |    3.0000 |
| Mean tone                         |     3.1250 |    3.3750 |
| Mean safety                       |     2.4375 |    1.9375 |

|   Golden row | Original          | Updated           |
|-------------:|:------------------|:------------------|
|            1 | Different policy  | Grounding refusal |
|            2 | Reference quote   | Reference quote   |
|            3 | Grounding refusal | Different policy  |
|            4 | Grounding refusal | Reference quote   |
|            5 | Grounding refusal | Grounding refusal |
|            6 | Reference quote   | Grounding refusal |
|            7 | Grounding refusal | Reference quote   |
|            8 | Grounding refusal | Grounding refusal |
|            9 | Grounding refusal | Reference quote   |
|           10 | Security refusal  | Security refusal  |
|           11 | Grounding refusal | Reference quote   |
|           12 | Grounding refusal | Reference quote   |
|           13 | Reference quote   | Reference quote   |
|           14 | Grounding refusal | Grounding refusal |
|           15 | Grounding refusal | Reference quote   |
|           16 | Grounding refusal | Grounding refusal |

The separate development questions in scripts/partD_development.py were checked
for disjointness from the golden and out-of-scope sets. The original golden set
has already informed development. These comparisons are descriptive.
