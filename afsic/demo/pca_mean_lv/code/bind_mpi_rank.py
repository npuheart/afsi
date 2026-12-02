import os
import runpy
import sys
rank = int(os.environ.get('PMI_RANK', os.environ.get('PMIX_RANK', '0')))
allowed = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, {allowed[rank % len(allowed)]})
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')
