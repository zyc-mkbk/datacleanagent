from iso_cache import propose, EXPECTED
import pytest
import pandas as pd
import datetime as dt

RAW=('import pandas as pd\n\n'+EXPECTED).encode()

def test_strings_and_datetime():
    before={}
    after={}
    exec(RAW,before)
    exec(propose(RAW),after)
    a,b=before['parse_dt'],after['parse_dt']
    data=['',None,'2021-02-29 00:00:00','2024-02-29 01:02:03.05','2023-01-02T06:07:08',
          '2022-04-01',' 2022-01-01 06:06:06','not-a-date','2022-04-01 00:00:00+08:00',
          '0000-00-00 00:00:00','2200-01-02 23:59:59.123456',dt.datetime(2020,1,1)]
    for s in data*3:
        x,y=a(s),b(s)
        assert type(x) is type(y) and x==y
    stats=after['_dca_parse_cached'].cache_info()
    assert stats.hits>0 and stats.maxsize==65536
    before_size=stats.currsize
    for s in ['now','today','',None,'2022-12-31 23:59:50Z','2023-01-01 00:00:01\n']:
        b(s)
    assert after['_dca_parse_cached'].cache_info().currsize==before_size


@pytest.mark.parametrize('bad',[
    RAW.replace(b'coerce',b'raise'), RAW.replace(b'import pandas as pd',b''),
    RAW+b'\nparse_dt = str\n', RAW+b'\nx = parse_dt\n', RAW+b'\npd = None\n',
    RAW+b'\n_dca_other = 1\n', RAW+b'\npd.to_datetime = str\n',
    RAW+EXPECTED.encode(), RAW.replace(b'def parse_dt',b'@func\ndef parse_dt'),
    RAW.replace(b't: str',b't: int'),
])
def test_no_rewrite(bad):
    assert propose(bad) is None
