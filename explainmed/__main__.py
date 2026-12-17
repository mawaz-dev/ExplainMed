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
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            result = export_dataset(args.output, seed=args.seed, rows=args.rows)
        elif args.command == "inspect":
            result = summarize(read_records(args.csv))
        elif args.command == "verify":
            result = verify_dataset(args.directory)
        else:
            from explainmed.model import export_baseline
            result = export_baseline(args.directory, args.output, seed=args.split_seed)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
