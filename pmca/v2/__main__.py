import json
import sys

from . import read


def run():
    try:
        response = read(sys.stdin.buffer)
    except (ValueError, RecursionError):
        print(json.dumps({"error": "invalid_request"}), file=sys.stderr)
        return 2
    sys.stdout.buffer.write(
        json.dumps(response, allow_nan=False, ensure_ascii=False).encode("utf-8", errors="backslashreplace") + b"\n"
    )
    return 3 if any(r["status"] == "unverified" for r in response["records"]) else 0


if __name__ == "__main__":
    sys.exit(run())
