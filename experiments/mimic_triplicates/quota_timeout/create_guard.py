"""Build a one-function candidate from the pinned version without modifying the original."""
from pathlib import Path
import hashlib
import difflib

ORIG='d299e0c206d4ef0f04c3f2b69842163f496b57ecc00dbc1ee6d9cd79d63c2102'

def build(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ORIG:
        raise ValueError('unrecognized quota guard')
    src=raw.decode()
    before="""    return [r['slot']-1 for r in sorted(rows,key=priority,reverse=True)
            if usable(r,now) and cooldown.get(r['slot']-1,0)<=now]"""
    after="""    # fetch() returns only slot and error on a failed quota lookup.
    # Filter before priority() reads the balances. Empty means hold and re-query.
    eligible = [r for r in rows if usable(r,now) and cooldown.get(r['slot']-1,0)<=now]
    return [r['slot']-1 for r in sorted(eligible,key=priority,reverse=True)]"""
    if src.count(before)!=1:raise ValueError('unexpected rank implementation')
    new=src.replace(before,after)
    compile(new,'lib/plan_budget.py','exec')
    return new, ''.join(difflib.unified_diff(src.splitlines(keepends=True),new.splitlines(keepends=True),fromfile='a/lib/plan_budget.py',tofile='b/lib/plan_budget.py'))

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    src,change=build(here.parent/'slotstage1/ops_slots/plan_budget.py')
    (here/'plan_budget.py').write_text(src)
    (here/'rank.patch').write_text(change)
    print(ORIG,hashlib.sha256(src.encode()).hexdigest())
