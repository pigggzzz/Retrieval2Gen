from segment import segment
import hashlib,json,re,subprocess,time,concurrent.futures as cf
from pathlib import Path
def curl(url,*args):
 return subprocess.check_output(['curl','-fsSL','--retry','5','--connect-timeout','45','--speed-limit','100','--speed-time','180',*args,url])
def model(pair):
 repo,rev=pair
 info=json.loads(curl(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true'))
 assert info['sha']==rev
 root=Path('cache/hub/models--'+repo.replace('/','--'))
 for item in sorted(info['siblings'],key=lambda x:x['size']):
  name=item['rfilename']
  if not name.endswith(('.json','.txt','.metadata','.safetensors','.bin','.jinja')) or name.startswith(('onnx/','openvino/')):continue
  assert not name.startswith('/') and '..' not in Path(name).parts
  dest=root/'snapshots'/rev/name
  if dest.exists():continue
  dest.parent.mkdir(parents=True,exist_ok=True)
  lfs=item.get('lfs')
  key=lfs['sha256'] if lfs else item['blobId']
  assert re.fullmatch('[a-f0-9]{40,64}',key)
  blob=root/'blobs'/key
  blob.parent.mkdir(exist_ok=True)
  tmp=blob.with_suffix('.part')
  print('fetch',repo,name,item['size'])
  if not tmp.exists() or tmp.stat().st_size!=item['size']:
   segment(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',tmp,item['size'])
  h=hashlib.sha256() if lfs else hashlib.sha1(f"blob {item['size']}\0".encode())
  with tmp.open('rb') as f:
   while b:=f.read(2**20):h.update(b)
  if h.hexdigest()!=key:
   tmp.rename(blob.with_suffix('.bad'))
   raise ValueError(name)
  tmp.replace(blob)
  dest.symlink_to(blob.resolve())
 print('verified',repo)
pairs=re.findall(r'repo: (\S+)\s+revision: (\w+)',Path('configs/models.yaml').read_text())
assert len(pairs)==5
for attempt in range(5):
 with cf.ThreadPoolExecutor(5) as pool:
  jobs=[pool.submit(model,p) for p in pairs]
  errors=[j.exception() for j in jobs if j.exception()]
 if not errors:break
 print(errors)
 time.sleep(15)
else:raise SystemExit(1)
Path('runs/setup/models.ok').touch()
