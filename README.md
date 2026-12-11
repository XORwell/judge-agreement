# judge-agreement

Measure whether an LLM judge agrees with a human **before** you let it gate anything.

Model-graded evaluation is convenient: point a model at an output, get a score,
put the score in a dashboard. The step that usually goes missing is the one that
turns that score into a measurement, namely checking how well the judge agrees
with the people whose judgement it is standing in for. Without it you do not
know whether a fall from 0.85 to 0.78 is a regression or noise.

This package computes the agreement statistics for that check, with no
dependencies, and gives you an exit code so the check can live in CI.

```console
$ judge-agreement report examples/ratings-quality-scores.csv --level ordinal
examples/ratings-quality-scores.csv: 20 items, 2 raters
  human: 20 rated, 0 missing
  judge: 20 rated, 0 missing

metric                           value  95% CI            interpretation
percent agreement                0.300  [+0.10, +0.50]
Cohen's kappa                    0.111  [-0.13, +0.36]    slight
Scott's pi                       0.098  [-0.18, +0.35]    slight
weighted kappa (quadratic)       0.139  [-0.29, +0.49]    slight
Krippendorff alpha (ordinal)     0.162  n/a               slight
```

```console
$ judge-agreement gate examples/ratings-quality-scores.csv --metric weighted --min 0.60
weighted: 0.139 (slight), point estimate 0.139, threshold 0.60 -> FAIL
This judge does not agree with the reference well enough to gate a release.
Use its score as a trend, or improve the rubric.
$ echo $?
1
```

The same judge on the same corpus, asked to assign a **category** instead of a
quality score:

```console
$ judge-agreement report examples/ratings-categories.csv
metric                           value  95% CI            interpretation
percent agreement                0.850  [+0.70, +1.00]
Cohen's kappa                    0.799  [+0.57, +1.00]    substantial
Scott's pi                       0.799  [+0.57, +1.00]    substantial
Krippendorff alpha (nominal)     0.804  n/a               almost perfect
```

That gap is the point of the package. The example files are synthetic, but the
shape is taken from a real run of mine: rating 524 IETF Internet-Drafts with an
LLM, agreement on category assignment held up at roughly 0.65, agreement on
quality scores collapsed to roughly 0.13, and the quality scores were dropped
from the results. Same model, same prompt discipline, same corpus. The task
decides whether a judge is usable, not the model.

## Install

```bash
pip install git+https://github.com/XORwell/judge-agreement
```

Or from a clone, which is what you want for the test suite:

```bash
git clone https://github.com/XORwell/judge-agreement && cd judge-agreement
pip install -e ".[test]"
pytest
```

Python 3.11 or newer. No runtime dependencies, no network calls. Not on PyPI:
the package is small enough to vendor and the name is not worth claiming for a
tool this size.

## Input format

Long form, one row per rating. Missing ratings are simply absent rows, which
matters when the judge rated everything and the humans rated a sample:

```csv
item,rater,rating
q01,human,pass
q01,judge,pass
q02,human,fail
q02,judge,pass
```

Wide form works too, one column per rater:

```csv
item,human,judge
q01,pass,pass
q02,fail,pass
```

## Which metric

| Situation | Use |
|---|---|
| Two raters, unordered labels (pass/fail, category names) | `cohen` |
| Two raters, one of them heavily skewed toward one label | `scott` |
| Two raters, ordered categories (1..5 quality, low/medium/high) | `weighted` with `--weights quadratic` |
| Three or more raters, complete coverage | `fleiss` |
| Any number of raters, missing ratings, ordinal or interval scale | `alpha` with `--level` |
| Reporting to someone who will act on the number | any of the above, **with the interval** |

Notes that save time later:

- **Percent agreement on its own flatters every judge.** A judge that answers
  "pass" to everything agrees with a 50/50 human half the time. That is why the
  report prints it without an interpretation label.
- **Ordered categories deserve weighted kappa.** Nominal kappa cannot tell a
  one-step miss from a four-step miss; on a 1-to-5 quality scale that is most of
  the signal.
- **Negative values are real.** They mean systematic disagreement, not a bug.
- **The Landis and Koch labels** ("fair", "moderate", "substantial") are a
  convention from 1977 medical statistics. They are printed as orientation, not
  as a threshold your release can borrow. Pick the number your decision needs,
  then measure against it. `--use-lower-bound` compares the lower end of the
  bootstrap interval instead of the point estimate, which is the honest choice
  for a gate on a small sample.

## In CI

```yaml
- name: The judge still agrees with the human sample
  run: judge-agreement gate ratings.csv --metric weighted --min 0.60 --use-lower-bound
```

A practical loop: keep a small human-rated reference set, re-run the judge
against it whenever the judge model, its prompt or its rubric changes, and fail
the build when agreement drops below the threshold you chose. The judge's
scores on the full corpus stay a trend line; this check is what licenses you to
read that line at all.

## Library use

```python
from judge_agreement import cohen_kappa, weighted_kappa, bootstrap_ci, interpret

human = [4, 3, 5, 2, 3]
judge = [2, 3, 3, 4, 3]

k = weighted_kappa(human, judge, "quadratic")
lo, hi = bootstrap_ci(weighted_kappa, human, judge, weights="quadratic")
print(f"{k:.2f} ({interpret(k)}), 95% CI [{lo:.2f}, {hi:.2f}]")
```

Available: `percent_agreement`, `cohen_kappa`, `weighted_kappa`, `scott_pi`,
`fleiss_kappa`, `krippendorff_alpha`, `bootstrap_ci`, `interpret`.

## Correctness

The test suite checks the maths against hand-computed fixtures rather than
against another library: a 2x2 contingency table with kappa 0.40, a weighted
kappa of 0.80 computed term by term, a Fleiss kappa of -0.20, a Krippendorff
alpha of 8/15, plus invariants that random ratings land near zero and
systematic disagreement lands near minus one.

The CLI tests cover the input edge case that matters: a wide-form CSV row with
fewer columns than the header records a missing rating instead of shifting
ratings onto the wrong rater, and a row with extra columns is rejected outright.

That last invariant earned its place. An earlier version of the alpha
implementation normalised observed disagreement by the number of items instead
of the number of pairable values, which returned -1.02 for ratings drawn at
random. The number looked like strong systematic disagreement and was simply a
wrong denominator.

## License

MIT, see [LICENSE](./LICENSE). Vulnerability reports: see [SECURITY.md](./SECURITY.md).
