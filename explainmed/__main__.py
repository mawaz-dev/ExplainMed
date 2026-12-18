"""ExplainMed research CLI; synthetic data only."""
import argparse
import json

from explainmed.dataset import export_dataset, read_records, summarize, verify_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="Generate a synthetic dataset")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--rows", type=int, default=1000)
    gen.add_argument("--output", required=True)
    inspect = commands.add_parser("inspect", help="Validate and summarize CSV")
    inspect.add_argument("csv")
    verify = commands.add_parser("verify", help="Reproduce and verify dataset provenance")
    verify.add_argument("directory")
    train = commands.add_parser("train", help="Train and evaluate a synthetic baseline")
    train.add_argument("directory")
    train.add_argument("--split-seed", type=int, default=2026)
    train.add_argument("--output", required=True)
    explain = commands.add_parser("explain", help="Explain a held-out fictional record")
    explain.add_argument("directory")
    explain.add_argument("model")
    explain.add_argument("--record-id", required=True)
    explain.add_argument("--output", required=True)
    audit = commands.add_parser("audit-explanation", help="Recompute and verify an explanation")
    audit.add_argument("directory")
    audit.add_argument("model")
    audit.add_argument("report")
    cal = commands.add_parser("calibrate", help="Audit fixed thresholds and calibration")
    cal.add_argument("directory")
    cal.add_argument("--split-seed", type=int, default=2026)
    cal.add_argument("--output", required=True)
    compare = commands.add_parser("compare", help="Compare fixed algorithms with training-only cross-validation")
    compare.add_argument("directory")
    compare.add_argument("--split-seed", type=int, default=2026)
    compare.add_argument("--folds", type=int, default=5)
    compare.add_argument("--output", required=True)
    cohorts = commands.add_parser("cohorts", help="Evaluate fictional cohorts with Wilson intervals")
    cohorts.add_argument("directory")
    cohorts.add_argument("--split-seed", type=int, default=2026)
    cohorts.add_argument("--output", required=True)
    shift = commands.add_parser("shift", help="Run controlled synthetic measurement stress tests")
    shift.add_argument("directory")
    shift.add_argument("--split-seed", type=int, default=2026)
    shift.add_argument("--noise-seed", type=int, default=123)
    shift.add_argument("--output", required=True)
    cf = commands.add_parser("counterfactual", help="Find a constrained fictional model witness")
    cf.add_argument("directory")
    cf.add_argument("--split-seed", type=int, default=2026)
    cf.add_argument("--record-id", required=True)
    cf.add_argument("--target-flag", type=int, choices=(0,1))
    cf.add_argument("--mutable", action="append", choices=("a","b","c_residual","history"))
    cf.add_argument("--output", required=True)
    reg = commands.add_parser("register", help="Publish a reproducible local experiment bundle")
    reg.add_argument("directory")
    reg.add_argument("--registry", required=True)
    reg.add_argument("--split-seed", type=int, default=2026)
    reg.add_argument("--noise-seed", type=int, default=123)
    reg.add_argument("--folds", type=int, default=5)
    reg.add_argument("--record-id")
    vr = commands.add_parser("verify-run", help="Verify a registered experiment and optionally replay it")
    vr.add_argument("directory")
    vr.add_argument("--replay", action="store_true")
    web = commands.add_parser("dashboard", help="Serve the loopback synthetic research dashboard")
    web.add_argument("directory")
    web.add_argument("--split-seed", type=int, default=2026)
    web.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        if args.command == "dashboard":
            from explainmed.dashboard import serve
            serve(args.directory, args.port, args.split_seed)
            return 0
        if args.command == "generate":
            result = export_dataset(args.output, seed=args.seed, rows=args.rows)
        elif args.command == "inspect":
            result = summarize(read_records(args.csv))
        elif args.command == "verify":
            result = verify_dataset(args.directory)
        elif args.command == "train":
            from explainmed.model import export_baseline
            result = export_baseline(args.directory, args.output, seed=args.split_seed)
        elif args.command == "explain":
            from explainmed.explanation import export_explanation
            result = export_explanation(args.directory, args.model, args.record_id, args.output)
        elif args.command == "calibrate":
            from explainmed.calibration import export_calibration
            result = export_calibration(args.directory, args.output, seed=args.split_seed)
        elif args.command == "compare":
            from explainmed.comparison import export_comparison
            result = export_comparison(args.directory, args.output, seed=args.split_seed, folds=args.folds)
        elif args.command == "cohorts":
            from explainmed.cohorts import export_cohorts
            result = export_cohorts(args.directory, args.output, seed=args.split_seed)
        elif args.command == "shift":
            from explainmed.shift import export_shift
            result = export_shift(args.directory, args.output, seed=args.split_seed, noise_seed=args.noise_seed)
        elif args.command == "counterfactual":
            from explainmed.counterfactual import export_counterfactual, COORDINATES
            result = export_counterfactual(args.directory, args.record_id, args.output, seed=args.split_seed, target_flag=args.target_flag, mutable=args.mutable or COORDINATES)
        elif args.command == "register":
            from explainmed.registry import register_experiment
            result = register_experiment(args.directory, args.registry, seed=args.split_seed, noise_seed=args.noise_seed, folds=args.folds, record_id=args.record_id)
        elif args.command == "verify-run":
            from explainmed.registry import verify_run
            result = verify_run(args.directory, replay=args.replay)
        else:
            from explainmed.explanation import audit_explanation
            result = audit_explanation(args.directory, args.model, args.report)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
