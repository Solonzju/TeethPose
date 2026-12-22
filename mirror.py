import hashlib, json, os, subprocess, zipfile, sys
from pathlib import Path
manifest=json.loads(Path('official.json').read_text())
part=manifest[int(sys.argv[1])-1]
name=part['name']
subprocess.run(['curl','--fail','--location','--retry','3','--max-time','600','--silent','--show-error','--output',name,part['url']],check=True)
with open(name,'rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=part['sha256']:
        raise ValueError('Official ZIP checksum mismatch')
with zipfile.ZipFile(name) as z:
    checked=set()
    for info in z.infolist():
        p=Path(info.filename)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError('Unsafe archive path')
        if p.suffix.lower() not in ['.obj','.json']: continue
        if p.name in checked or hashlib.sha256(z.read(info)).hexdigest()!=part['files'][p.name]:
            raise ValueError('File mismatch: '+p.name)
        checked.add(p.name)
    assert len(checked)==len(part['files'])==600
    print('Matched local 600 files:',name, z.namelist()[:3],flush=True)
subprocess.run(['gh','release','upload','teeth3ds-v1',name,'--repo','Solonzju/TeethPose'],check=True,env={**os.environ,'GH_TOKEN':os.environ['UPLOAD_TOKEN']})
