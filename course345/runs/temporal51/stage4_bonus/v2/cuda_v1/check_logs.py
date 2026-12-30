"""Verify final scheduler records, log measured telemetry and both training times."""
from pathlib import Path
import hashlib, json, datetime
O=Path(__file__).resolve().parent
def read(path):return json.loads((O/path).read_bytes())
def sha(path):return hashlib.sha256((O/path).read_bytes()).hexdigest()
state=read('state.json')
assert read('admitted.json')['pid']==state['pid']==103445
assert state['phase']=='complete' and state['locks_released']
assert read('cuda_verified.json')==dict(trainer=sha('train_paced.py'),passed=True)
events=[json.loads(r) for r in (O/'shared.log').read_text().splitlines() if r.startswith('{')]
assert events[-1]==state
assert [r['head'] for r in events if 'head' in r]==['trn','spn']
start=datetime.datetime.fromtimestamp(read('admitted.json')['time'],datetime.timezone.utc)
summary=dict(start=start.isoformat(),finish=state['time'],elapsed_s=(datetime.datetime.fromisoformat(state['time'])-start).total_seconds(),locks_released=True)
for name in ('trn','spn'):
    lines=(O/(name+'.log')).read_text().splitlines()
    readings=[s.split() for s in lines if s.startswith('duty ')]
    duration={}
    for seed in (5512,5513):
        path=Path('run'+str(seed))/name
        data=read(path/'done.json')
        duration[seed]=data['seconds']
        assert data['trainer_sha']==sha('train_paced.py')
        assert all(sha(path/k)==v for k,v in data['files'].items())
        assert abs(data['duty_active_s']*4-data['duty_sleep_s'])<1e-5
    summary[name]=dict(elapsed_s=duration,telemetry_samples=len(readings),peak_util_pct=max(int(r[5]) for r in readings),
        min_free_mib=min(int(r[7]) for r in readings),max_reserved_mib=max(int(r[9]) for r in readings),
        yields=lines.count('yield GPU'),active_s=data['duty_active_s'],sleep_s=data['duty_sleep_s'])
print(summary)
(O/'execution_receipt.json').write_text(json.dumps(summary,indent=2))
