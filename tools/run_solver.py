"""Run the C++ template through the Python OMMX IO/evaluation bridge."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maintenance_test.template_runner import main

if __name__ == "__main__":
    main()
