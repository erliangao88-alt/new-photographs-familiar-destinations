"""Descriptive post-hoc check for short, repeating sequences at timeout."""
from collections import Counter
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def terminal_period(row):
    """Smallest exact period 1..8 in the last 24 action/landing observations."""
    if not row['timeout']:
        return None
    assert row['steps']==500 and not row['stop'] and not row['success']
    assert len(row['actions'])==500 and len(row['poses_xzyaw'])==501
    segment=list(zip(row['actions'][-24:],row['poses_xzyaw'][-24:]))
    for period in range(1,9):
        if segment[period:]==segment[:-period]:
            return period
    return None


def describe(rows):
    timeouts=[r for r in rows if r['timeout']]
    periods=Counter(r['period'] for r in timeouts if r['period'] is not None)
    return {'episodes':len(rows),'mean_steps':sum(r['steps'] for r in rows)/len(rows),
            'timeouts':len(timeouts),'timeout_rate':len(timeouts)/len(rows),
            'short_terminal_cycles':sum(periods.values()),
            'share_of_timeouts':sum(periods.values())/len(timeouts) if timeouts else None,
            'shortest_period_steps_histogram':dict(sorted(periods.items()))}


def main():
    p=HERE/"unpacked"
    files={'main_actor':p/'actor.jsonl','main_sf':p/'sf.jsonl',
           'extra_actor':p/'extra_actor.jsonl','extra_sf':p/'extra_sf.jsonl'}
    if not files['main_actor'].exists(): files['main_actor']=p/'actor_stage/formal-00-of-01.jsonl'
    result={'definition':'Among 500-step timeouts, last 24 pairs of (action, resulting x/z/yaw) repeat exactly with a period from 1 to 8. Numeric coordinates are compared without rounding; all 24 transitions are required. This is a descriptive endpoint diagnostic.',
            'period_examples':{'1':'same action and landing every step','2':'two alternating action/landing pairs'},'groups':{}}
    for name,file in files.items():
        groups={}
        with file.open('rb') as f:
            for line in f:
                row=json.loads(line)
                group=row['group']
                record={key:row[key] for key in ('goal','trial','steps','timeout')}
                record['period']=terminal_period(row)
                groups.setdefault(group,[]).append(record)
        rows=sum(groups.values(),[])
        assert len(rows)==(6800 if name.startswith('main') else 800)
        assert len(set((r['goal'],r['trial']) for r in rows))==len(rows)
        result['groups'][name]={'all':describe(rows),**{g:describe(v) for g,v in groups.items()}}
    d=p/'statistics'; d.mkdir(exist_ok=True)
    (d/'timeout_cycles.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__': main()
