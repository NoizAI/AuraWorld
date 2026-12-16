"""Launch a pilot worker from its frozen session snapshot."""
import argparse
from .session import PilotSession


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    PilotSession(args.session).advance(max_seconds=args.max_seconds)


if __name__ == "__main__":
    main()
