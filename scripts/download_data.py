"""Download and verify the processed data attached to the SOAR GitHub release."""
import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()

def main():
    manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf8'))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',nargs='+',choices=manifest['datasets'],default=manifest['datasets'])
    args=parser.parse_args()
    for asset in manifest['assets']:
        if asset['dataset'] not in set(args.dataset)|{'shared'}:
            continue
        entries={x['path']:x for x in asset['files']}
        if all((ROOT/name).is_file() and sha256(ROOT/name)==x['sha256'] for name,x in entries.items()):
            print(asset['dataset']+': already verified',flush=True)
            continue
        url='https://github.com/'+manifest['repository']+'/releases/download/'+manifest['release_tag']+'/'+asset['asset']
        with tempfile.TemporaryDirectory(prefix='soar-data-') as tmp:
            path=Path(tmp)/asset['asset']
            print('Downloading '+url,flush=True)
            urllib.request.urlretrieve(url,path)
            if sha256(path)!=asset['sha256']:
                raise ValueError('Archive checksum mismatch: '+asset['asset'])
            with tarfile.open(path,'r:gz') as archive:
                members=archive.getmembers()
                if len(members)!=len(entries) or {x.name for x in members}!=set(entries):
                    raise ValueError('Archive contents do not match the manifest')
                for member in members:
                    target=(ROOT/member.name).resolve()
                    if not member.isfile() or ROOT not in target.parents:
                        raise ValueError('Invalid archive member: '+member.name)
                    if target.exists():
                        if sha256(target)==entries[member.name]['sha256']:
                            continue
                        raise FileExistsError('Existing file differs; preserve or move it first: '+str(target))
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(member) as source,target.open('wb') as destination:
                        shutil.copyfileobj(source,destination)
                    if sha256(target)!=entries[member.name]['sha256']:
                        raise ValueError('Extracted file checksum mismatch: '+member.name)
            print(asset['dataset']+': verified',flush=True)

if __name__=='__main__':
    main()
