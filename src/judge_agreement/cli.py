"""Command line interface: read ratings, report agreement, optionally gate on it.

    judge-agreement report ratings.csv
    judge-agreement report ratings.csv --level ordinal --weights quadratic
    judge-agreement gate ratings.csv --metric cohen --min 0.60

Input is a CSV in long form with the columns item, rater, rating:

    item,rater,rating
    q01,human,pass
    q01,judge,pass
    q02,human,fail
    q02,judge,pass

Wide form works too, one column per rater, first column the item id.
Missing ratings are empty cells or absent rows, which the alpha path allows.
"""

from __future__ import annotations

import argparse
import csv
import sys

from judge_agreement import __version__, metrics

PAIRWISE = {"cohen": metrics.cohen_kappa, "scott": metrics.scott_pi,
            "percent": metrics.percent_agreement, "weighted": metrics.weighted_kappa}


def read_ratings(path: str) -> dict[str, list]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise SystemExit(f"{path}: empty file")
    header = [c.strip().lower() for c in rows[0]]
    body = rows[1:]
    if header[:3] == ["item", "rater", "rating"]:
        items, raters = [], {}
        for r in body:
            if len(r) < 3 or not r[0].strip():
                continue
            item, rater, rating = r[0].strip(), r[1].strip(), r[2].strip()
            if item not in items:
                items.append(item)
            raters.setdefault(rater, {})[item] = rating or None
        return {name: [vals.get(i) for i in items] for name, vals in raters.items()}
    # wide form: item id in column 0, one rater per remaining column
    names = [c.strip() for c in rows[0][1:]]
    out: dict[str, list] = {n: [] for n in names}
    for r in body:
        if not r or not r[0].strip():
            continue
        # A ragged row must not shift ratings onto the wrong rater: pad short
        # rows with missing values and reject rows that carry extra columns.
        cells = r[1:]
        if len(cells) > len(names):
            raise SystemExit(
                f"{path}: row {r[0].strip()!r} has {len(cells)} rating columns "
                f"but the header names {len(names)} raters")
        cells = cells + [""] * (len(names) - len(cells))
        for n, cell in zip(names, cells, strict=True):
            out[n].append(cell.strip() or None)
    return out


def maybe_numeric(ratings: dict[str, list]) -> dict[str, list]:
    """Turn rating strings into numbers when every value is numeric, so ordinal
    and interval levels order the categories the way a reader expects."""
    flat = [v for vs in ratings.values() for v in vs if v is not None]
    try:
        [float(v) for v in flat]
    except (TypeError, ValueError):
        return ratings
    def conv(v):
        if v is None:
            return None
        f = float(v)
        return int(f) if f.is_integer() else f
    return {k: [conv(v) for v in vs] for k, vs in ratings.items()}


def report(args) -> int:
    ratings = maybe_numeric(read_ratings(args.path))
    names = list(ratings)
    if len(names) < 2:
        raise SystemExit("need at least two raters")
    n_items = len(next(iter(ratings.values())))
    rated = {k: sum(v is not None for v in vs) for k, vs in ratings.items()}
    print(f"{args.path}: {n_items} items, {len(names)} raters")
    for k, c in rated.items():
        print(f"  {k}: {c} rated, {n_items - c} missing")

    print(f"\n{'metric':<30}{'value':>8}  {'95% CI':<18}interpretation")
    if len(names) == 2:
        a, b = ratings[names[0]], ratings[names[1]]
        rows = [("percent agreement", metrics.percent_agreement, {}),
                ("Cohen's kappa", metrics.cohen_kappa, {}),
                ("Scott's pi", metrics.scott_pi, {})]
        flat = [v for v in a + b if v is not None]
        if len({type(v) for v in flat}) == 1 and all(isinstance(v, (int, float)) for v in flat):
            rows.append((f"weighted kappa ({args.weights})", metrics.weighted_kappa,
                         {"weights": args.weights}))
        for label, fn, kw in rows:
            value = fn(a, b, **kw)
            try:
                lo, hi = metrics.bootstrap_ci(fn, a, b, n=args.bootstrap,
                                              seed=args.seed, **kw)
                ci = f"[{lo:+.2f}, {hi:+.2f}]"
            except ValueError:
                ci = "n/a"
            tag = "" if label == "percent agreement" else metrics.interpret(value)
            print(f"{label:<30}{value:>8.3f}  {ci:<18}{tag}")
    else:
        value = metrics.fleiss_kappa(ratings)
        print(f"{'Fleiss kappa':<30}{value:>8.3f}  {'n/a':<18}{metrics.interpret(value)}")

    alpha = metrics.krippendorff_alpha(ratings, args.level)
    print(f"{f'Krippendorff alpha ({args.level})':<30}{alpha:>8.3f}  {'n/a':<18}"
          f"{metrics.interpret(alpha)}")
    print("\nA point estimate without the interval is not a measurement. "
          "Landis and Koch labels are a 1977 convention, not a threshold "
          "your release can borrow: pick the number your decision needs.")
    return 0


def gate(args) -> int:
    ratings = maybe_numeric(read_ratings(args.path))
    names = list(ratings)
    if args.metric in PAIRWISE:
        if len(names) != 2:
            raise SystemExit(f"metric {args.metric} needs exactly two raters, got {len(names)}")
        fn = PAIRWISE[args.metric]
        kw = {"weights": args.weights} if args.metric == "weighted" else {}
        value = fn(ratings[names[0]], ratings[names[1]], **kw)
        try:
            lo, _ = metrics.bootstrap_ci(fn, ratings[names[0]], ratings[names[1]],
                                         n=args.bootstrap, seed=args.seed, **kw)
        except ValueError:
            lo = value
    elif args.metric == "alpha":
        value = lo = metrics.krippendorff_alpha(ratings, args.level)
    elif args.metric == "fleiss":
        value = lo = metrics.fleiss_kappa(ratings)
    else:
        raise SystemExit(f"unknown metric {args.metric}")

    basis = lo if args.use_lower_bound else value
    ok = basis >= args.min
    what = "lower CI bound" if args.use_lower_bound else "point estimate"
    print(f"{args.metric}: {value:.3f} ({metrics.interpret(value)}), "
          f"{what} {basis:.3f}, threshold {args.min:.2f} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("This judge does not agree with the reference well enough to gate a "
              "release. Use its score as a trend, or improve the rubric.")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="judge-agreement",
                               description=__doc__.split("\n")[0])
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("path", help="CSV with ratings, long or wide form")
    common.add_argument("--level", default="nominal",
                        choices=["nominal", "ordinal", "interval"],
                        help="measurement level for Krippendorff's alpha")
    common.add_argument("--weights", default="quadratic",
                        choices=["linear", "quadratic"],
                        help="weighting for weighted kappa on ordered categories")
    common.add_argument("--bootstrap", type=int, default=2000,
                        help="bootstrap resamples, 0 disables intervals")
    common.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("report", parents=[common], help="print every metric")
    r.set_defaults(func=report)

    g = sub.add_parser("gate", parents=[common],
                       help="exit non-zero when agreement is below a threshold")
    g.add_argument("--metric", default="cohen",
                   choices=["cohen", "scott", "weighted", "percent", "alpha", "fleiss"])
    g.add_argument("--min", type=float, default=0.60)
    g.add_argument("--use-lower-bound", action="store_true",
                   help="compare the lower CI bound instead of the point estimate")
    g.set_defaults(func=gate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
