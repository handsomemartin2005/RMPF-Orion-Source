"""Run the registered experiment to completion, then audit its predictions."""
from pathlib import Path
import json
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
status=OUT/'queue_status.json'

def record(**kwargs):
    status.write_text(json.dumps(kwargs,indent=2),encoding='utf-8')

record(status='running',started_unix=time.time(),expected_jobs=45)
try:
    cmd=[sys.executable,'-u',str(HERE/'run.py'),'run','--output',str(OUT),
         '--prepared',str(HERE/'prepared'),'--epochs','30','--batch-size','8']
    with (OUT/'training.log').open('a',encoding='utf-8') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=HERE.parent)
    with (OUT/'audit.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,str(HERE/'analyze_results.py'),str(OUT)],
                       stdout=log,stderr=subprocess.STDOUT,check=True,cwd=HERE.parent)
    record(status='complete',finished_unix=time.time(),expected_jobs=45)
except Exception as exc:
    record(status='failed',error=repr(exc),finished_unix=time.time())
    raise
