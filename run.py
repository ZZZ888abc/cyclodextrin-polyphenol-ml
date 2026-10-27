import os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    for args in [["train.py"],["predict.py"],["screen.py"],["-m","src.workflow"]]:
        subprocess.run([sys.executable,*args],cwd=ROOT,env=env,check=True)
