from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,time
def segment(url,tmp,size):
 start=tmp.stat().st_size if tmp.exists() else 0
 step=24*1024**2
 def get(a):
  b=min(a+step,size)
  chunk=tmp.with_suffix('.'+str(a)+'.chunk')
  for i in range(8):
   mirror=i%3!=2
   source=url.replace('huggingface.co','hf-mirror.com') if mirror else url
   opts=['--noproxy','*'] if mirror else []
   r=subprocess.run(['curl','-fsSL',*opts,'--connect-timeout','20','--max-time','240','--range',f'{a}-{b-1}','--max-filesize',str(b-a),'-o',str(chunk),source])
   if r.returncode==0 and chunk.stat().st_size==b-a:return chunk
   time.sleep(2+i)
  raise RuntimeError(chunk)
 with ThreadPoolExecutor(4 if size>2000000000 else 1) as workers,tmp.open('ab') as w:
  for chunk in workers.map(get,range(start,size,step)):
   w.write(chunk.read_bytes());w.flush();chunk.unlink()
   print('received',tmp.parent.parent.name,w.tell(),size,flush=True)
