"""The small runnable example must run without data or downloads and show each kind of decision."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_example_shows_keep_clean_and_repair():
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "example.py")], cwd=ROOT, capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    decisions = [line.split()[1] for line in run.stdout.splitlines() if line.startswith("decision:")]
    assert decisions == ["keep", "clean", "repair"]
    assert "# car  removed" in run.stdout
    assert "# cat  kept" in run.stdout
