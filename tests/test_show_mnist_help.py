import subprocess
import sys


def test_show_mnist_help_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/show_mnist.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0

