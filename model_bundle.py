"""Restore the bundled model from verified repository parts before packaging."""
from pathlib import Path
import hashlib,json,os,tempfile

def ensure_model(directory):
    directory=Path(directory);target=directory/'best.pt'
    manifest=directory/'bundle.json'
    if not manifest.exists():return target
    info=json.loads(manifest.read_text())
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        return h.hexdigest()
    if target.exists() and digest(target)==info['sha256']:return target
    fd,name=tempfile.mkstemp(prefix='best-',suffix='.tmp',dir=directory)
    temporary=Path(name)
    try:
        with os.fdopen(fd,'wb') as out:
            for item in info['parts']:
                source=directory/item['name']
                if source.parent!=directory or digest(source)!=item['sha256']:
                    raise ValueError('Bundled model part failed integrity check')
                with source.open('rb') as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''):out.write(chunk)
        if digest(temporary)!=info['sha256']:raise ValueError('Bundled model hash mismatch')
        temporary.replace(target)
    finally:temporary.unlink(missing_ok=True)
    return target

if __name__=='__main__':
    print(ensure_model(Path(__file__).resolve().parent/'models'))
