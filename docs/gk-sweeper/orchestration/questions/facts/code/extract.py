"""Extract IDSSE tracking/events into compact npz/pickle (scratch only)."""
import sys, glob, pickle, time
import numpy as np
from kloppy import sportec

RAW = '/home/user/FootballDataAnalyticsProject/data/raw/idsse/'
OUT = '/tmp/claude-0/-home-user-FootballDataAnalyticsProject/e6d4318b-0a90-591a-9e11-690c0746cdee/scratchpad/facts/cache/'

def run(mid):
    t0 = time.time()
    d = RAW + mid + '/'
    meta = glob.glob(d + '*matchinformation*')[0]
    import os
    if os.path.exists(OUT + mid + '_meta.pkl'): return
    have = os.path.exists(OUT + mid + '_trk.npz')
    ds = sportec.load_tracking(meta_data=meta, raw_data=glob.glob(d + '*positions*')[0], only_alive=False, limit=(1 if have else None))
    teams = ds.metadata.teams
    players = [p for t in teams for p in t.players]
    pidx = {p.player_id: i for i, p in enumerate(players)}
    n, P = len(ds.frames), len(players)
    xy = np.full((n, P, 2), np.nan, dtype=np.float32)
    ball = np.full((n, 3), np.nan, dtype=np.float32)
    period = np.zeros(n, np.int8); ts = np.zeros(n); alive = np.zeros(n, bool)
    own = np.full(n, -1, np.int8); fid = np.zeros(n, np.int64)
    tid = {t.team_id: k for k, t in enumerate(teams)}
    for i, f in enumerate([] if have else ds.frames):
        period[i] = f.period.id; ts[i] = f.timestamp.total_seconds(); fid[i] = f.frame_id
        alive[i] = f.ball_state is not None and f.ball_state.value == 'alive'
        if f.ball_owning_team is not None: own[i] = tid[f.ball_owning_team.team_id]
        if f.ball_coordinates is not None:
            b = f.ball_coordinates; ball[i] = (b.x, b.y, b.z if b.z is not None else np.nan)
        for p, pd in f.players_data.items():
            if pd.coordinates is not None:
                xy[i, pidx[p.player_id]] = (pd.coordinates.x, pd.coordinates.y)
    pmeta = [dict(pid=p.player_id, name=p.name, team=tid[p.team.team_id], pos=str(p.starting_position),
                  starting=bool(p.starting), jersey=p.jersey_no) for p in players]
    if not have: np.savez_compressed(OUT + mid + '_trk.npz', xy=xy, ball=ball, period=period, ts=ts, alive=alive, own=own, fid=fid)
    trk_or = str(ds.metadata.orientation); trk_per = [(p.id, p.start_timestamp.total_seconds(), p.end_timestamp.total_seconds()) for p in ds.metadata.periods]
    del ds; import gc; gc.collect()
    ev = sportec.load_event(event_data=glob.glob(d + '*events*')[0], meta_data=meta)
    evs = []
    for e in ev.events:
        r = dict(type=str(e.event_type.value if hasattr(e.event_type,'value') else e.event_type), name=e.event_name,
                 period=e.period.id, ts=e.timestamp.total_seconds(),
                 team=tid[e.team.team_id] if e.team else -1, pid=e.player.player_id if e.player else None,
                 x=e.coordinates.x if e.coordinates else np.nan, y=e.coordinates.y if e.coordinates else np.nan)
        rc = getattr(e, 'receiver_coordinates', None)
        r['ex'] = rc.x if rc else np.nan; r['ey'] = rc.y if rc else np.nan
        ct = getattr(e, 'card_type', None); r['card'] = str(ct) if ct else None
        r['result'] = str(e.result) if getattr(e, 'result', None) else None
        evs.append(r)
    with open(OUT + mid + '_meta.pkl', 'wb') as fh:
        pickle.dump(dict(players=pmeta, teams=[(t.team_id, t.name, str(t.ground)) for t in teams], events=evs,
                         ev_orientation=str(ev.metadata.orientation), trk_orientation=trk_or,
                         periods=trk_per,
                         ev_periods=[(p.id, str(p.start_timestamp), str(p.end_timestamp)) for p in ev.metadata.periods]), fh)
    print(mid, n, P, time.time() - t0, flush=True)

if __name__ == '__main__':
    for m in sys.argv[1:]: run(m)
