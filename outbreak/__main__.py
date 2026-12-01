import argparse

from . import data, monitor, train


def main():
    parser = argparse.ArgumentParser(prog="outbreak", description="Outbreak Watch")
    parser.add_argument("command", choices=["download", "build", "train", "monitor", "serve"])
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "download":
        data.download(force=args.force)
    elif args.command == "build":
        data.build_features()
    elif args.command == "train":
        model, metrics = train.train(train.load_features())
        train.save(model, metrics)
        train.print_report(metrics)
    elif args.command == "monitor":
        monitor.print_report(monitor.run())
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("outbreak.api:app", port=args.port)


if __name__ == "__main__":
    main()
