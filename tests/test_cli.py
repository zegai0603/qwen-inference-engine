"""Bad flag values are rejected with a message, not a traceback."""
import subprocess
import sys
from pathlib import Path

BAD = ["--top-k=0", "--top-p=0", "--repetition-penalty=0", "--temperature=-1", "--max-len=-5", "--max-new-tokens=0"]


def test_bad_flags_are_rejected():
    for flag in BAD:
        run = subprocess.run([sys.executable, "-m", "engine", "chat", flag], cwd=Path(__file__).parent.parent,
                             capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert run.returncode != 0, flag
        assert flag.split("=")[0] in run.stderr and "Traceback" not in run.stderr, run.stderr
