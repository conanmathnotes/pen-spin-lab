"""Create a local, untracked unitree/ directory from the pinned upstream checkout.

This standard-library installer never changes the source checkout. The original
experiment used CRLF for eval.py but LF for both 365-byte policies. Accept only
the exact upstream Git blob or the exact archived bytes for the evaluator.
"""
import argparse
import hashlib
from pathlib import Path

from measure_examples import PINS, ROOT, check_inputs

GIT_EVAL_LF = "9130a1f182bdc7e12cc4635c536236ebbe925ad14209e1d6a874ff2af6d86205"
NOTICES = ("licenses/pen-spin.txt", "licenses/robot.txt")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(source, dest):
    # Validate every input before writing anything. Never execute downloaded code here.
    payload = {}
    for name, expected in PINS.items():
        data = (source / name).read_bytes()
        if name == "eval.py" and digest(data) == GIT_EVAL_LF:
            data = data.replace(b"\n", b"\r\n")
        if digest(data) != expected:
            raise ValueError(f"Unexpected {source / name}. Check the revision, line endings and Git LFS.")
        payload[name] = data
    for name in NOTICES:
        payload[name] = (source / name).read_bytes()
        if not payload[name].strip():
            raise ValueError(f"Empty upstream notice: {name}")
    if dest.exists() or dest.is_symlink():
        for name, data in payload.items():
            path = dest / name
            if not path.is_file() or path.read_bytes() != data:
                raise FileExistsError(
                    f"Existing {dest} differs. Use a clean working directory. No files were changed."
                )
    else:
        dest.mkdir()
        (dest / "licenses").mkdir()
        for name, data in payload.items():
            with (dest / name).open("xb") as file:
                file.write(data)
    check_inputs(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "upstream" / "unitree")
    args = parser.parse_args()
    prepare(args.source, ROOT / "unitree")
