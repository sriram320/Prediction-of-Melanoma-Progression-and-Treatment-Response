# thumbnails of the 2,096 Queensland ISIC dermoscopy photos we never downloaded: fetched into memory, only a 24x16 thumbnail is kept
import sys,time,urllib.request,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
S=sys.argv[1]; sys.path.insert(0,S)
from uq_thumb import thumb
R='D:/MAJOR__PROJECT_WEB_DEV/training/data/'
I=pd.read_parquet(R+'isic_serial/meta/ISIC_metadata.parquet',columns=['isic_id','attribution']); I=I[I.attribution.str.contains('Diamantina',na=False)]
ids=I[~I.isic_id.isin(pd.read_csv(R+'v3/images.csv').isic_id)].isic_id.tolist(); t0=time.time(); st=[0,0]
def one(i):
    for k in range(5):
        try:
            b=urllib.request.urlopen(f'https://isic-archive.s3.amazonaws.com/images/{i}.jpg',timeout=60).read()
            assert b.endswith(b'\xff\xd9'); t,s=thumb(b); st[0]+=1; st[1]+=len(b)
            if st[0]%100==0: print(st[0],len(ids),f'{st[1]/1e9:.2f} GB {time.time()-t0:.0f} s',flush=True)
            return i,t,s
        except Exception as e:
            err=repr(e)[:100]; time.sleep(2*(k+1))
    print('FAILED',i,err,flush=True); return i,None,None
if __name__=='__main__':
    with ThreadPoolExecutor(16) as p: r=list(p.map(one,ids))
    ok=[x for x in r if x[1] is not None]; np.savez(S+'/uq/thumb_isic.npz',names=np.array([x[0] for x in ok]),thumbs=np.stack([x[1] for x in ok]),sizes=np.array([x[2] for x in ok])); print('DONE',len(ok),'of',len(ids))
