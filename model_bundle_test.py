from pathlib import Path
import tempfile,json,hashlib
from model_bundle import ensure_model
h=lambda b:hashlib.sha256(b).hexdigest()
with tempfile.TemporaryDirectory() as d:
    r=Path(d);a=b'first';b=b'second';(r/'a').write_bytes(a);(r/'b').write_bytes(b)
    (r/'bundle.json').write_text(json.dumps(dict(sha256=h(a+b),parts=[dict(name='a',sha256=h(a)),dict(name='b',sha256=h(b))])))
    p=ensure_model(r);assert p.read_bytes()==a+b
    p.write_bytes(b'wrong');assert ensure_model(r).read_bytes()==a+b
    p.unlink();(r/'b').write_bytes(b'corrupt')
    try:ensure_model(r)
    except ValueError:pass
    else:raise AssertionError('Corrupted model part accepted')
    assert not p.exists() and not list(r.glob('best-*.tmp'))
print('PASS model assembly, recovery and corrupt-part rejection')
