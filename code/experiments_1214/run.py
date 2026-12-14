"""저장된 조건으로 후보 선별부터 CSV 검사까지 실행한다. 외부 API는 사용하지 않는다."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    if not __debug__:
        raise SystemExit("CSV 검증을 위해 -O 없이 실행하세요.")
    env = os.environ.copy()
    env.pop("SCENARIO_INITIAL", None)
    for task in ("replay", "local_reference", "extrapolate", "verify", "tablelab"):
        subprocess.run([sys.executable, str(here / (task + ".py"))], env=env, check=True)


if __name__ == "__main__":
    main()
