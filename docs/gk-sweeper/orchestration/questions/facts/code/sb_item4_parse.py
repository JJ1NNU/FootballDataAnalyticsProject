import json, glob, collections, pandas as pd, numpy as np, os
from multiprocessing import Pool
SETP={'Corner','Free Kick','Throw-in','Goal Kick','Kick Off'}
DECIDE={'Pass','Shot','Dispossessed','Miscontrol'}
SKIP_OWN={'Carry','Dribble'}
SKIP_OPP={'Pressure','Duel'}
TOUCH=DECIDE|SKIP_OWN  # base-list ball events; by another player => 0
OPP_TOUCH_A={'Block','Interception','Clearance','Goal Keeper','Ball Recovery'}
def label(ev,i,ver,log):
    r=ev[i]; pid=r['player']['id']; tid=r['team']['id']; pos=r['possession']
    for e in ev[i+1:]:
        if e['possession']!=pos or e['period']!=r['period']: return 0,'possession_end'
        t=e['type']['name']; who=('self' if e.get('player',{}).get('id')==pid else
             ('mate' if e.get('team',{}).get('id')==tid else 'opp'))
        if who=='self':
            if t in DECIDE: return int(t=='Shot'),'decide_'+t
            if t in SKIP_OWN: continue
        elif who=='opp' and t in SKIP_OPP: continue
        if who!='self' and t in TOUCH: return 0,f'other_touch_{who}_{t}'
        # out-of-list event
        if log is not None: log[(who,t)]+=1
        if ver=='b': return 0,f'oolist_{who}_{t}'
        if (who=='opp' and t in OPP_TOUCH_A) or (who=='mate' and t=='Ball Receipt*') or (who=='self' and t=='Foul Won'):
            return 0,f'oolist_{who}_{t}'
        continue
    return 0,'match_end'
def proc(fn):
    ev=json.load(open(fn)); byid={e['id']:e for e in ev}; mid=int(os.path.basename(fn)[:-5])
    rows=[]; logs={'a':collections.Counter(),'b':collections.Counter(),'self_all':collections.Counter()}
    st=collections.Counter()
    for i,e in enumerate(ev):
        if e['type']['name']!='Ball Receipt*': continue
        st['receipt']+=1
        if 'ball_receipt' in e and e['ball_receipt'].get('outcome'): continue
        st['success']+=1
        ps=[byid[k] for k in e.get('related_events',[]) if k in byid and byid[k]['type']['name']=='Pass']
        if not ps: st['no_pass']+=1; continue
        pt=ps[0]['pass'].get('type',{}).get('name')
        if pt in SETP: st['setpiece']+=1; continue
        if 'location' not in e: st['noloc']+=1; continue
        la,ra=label(ev,i,'a',logs['a']); lb,rb=label(ev,i,'b',logs['b'])
        # all out-of-list events by the receiver before a decision (version a scan, full)
        rows.append((mid,e['location'][0],e['location'][1],la,lb,ra,rb))
    return rows,logs,st
if __name__=='__main__':
    fs=sorted(glob.glob('/home/user/FootballDataAnalyticsProject/data/raw/statsbomb/events/*.json'))
    with Pool(3) as p: R=p.map(proc,fs)
    rows=[r for x in R for r in x[0]]
    df=pd.DataFrame(rows,columns=['match_id','sx','sy','y_a','y_b','reason_a','reason_b'])
    df.to_parquet('pshot_labels.parquet')
    st=sum((x[2] for x in R),collections.Counter()); print(st)
    for v in 'ab':
        c=sum((x[1][v] for x in R),collections.Counter())
        t=pd.Series({f'{k[0]}|{k[1]}':n for k,n in c.items()}).sort_values(ascending=False); t.to_csv(f'oolist_{v}.csv'); print(v,'\n',t.head(40).to_string())
