import zipfile,io,re,sys
from xml.etree.ElementTree import iterparse
import pandas as pd
P=r'D:\DATASET DOWNLOAD\866990d01449152d_NIMARE-A11453_A11453.zip'; OUT=sys.argv[1]; N='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
z=zipfile.ZipFile(P); R='866990d01449152d_NIMARE-A11453_A11453/data/'
def col(r):
    k=0
    for c in re.match('[A-Z]+',r)[0]: k=k*26+ord(c)-64
    return k-1
def read(name):
    x=zipfile.ZipFile(io.BytesIO(z.read(R+name))); ss=[]
    for _,e in iterparse(x.open('xl/sharedStrings.xml')):
        if e.tag==N+'si': ss.append(''.join(t.text or '' for t in e.iter(N+'t'))); e.clear()
    rows=[]
    for _,e in iterparse(x.open('xl/worksheets/sheet1.xml')):
        if e.tag==N+'row':
            d={}
            for c in e.findall(N+'c'):
                v=c.find(N+'v'); t=c.get('t')
                if t=='inlineStr': d[col(c.get('r'))]=''.join(q.text or '' for q in c.iter(N+'t'))
                elif v is not None: d[col(c.get('r'))]=ss[int(v.text)] if t=='s' else v.text
            if d: rows.append(d)
            e.clear()
    h=rows[0]; w=max(max(r) for r in rows)+1; f=pd.DataFrame([[r.get(k) for k in range(w)] for r in rows[1:]],columns=[h.get(k,f'col{k}') for k in range(w)]); return f
for short,n in(('people',"Participant's Metadata.xlsx"),('high','Dermoscopic Images/HighRisk Dermoscopic images.xlsx'),('general','Dermoscopic Images/General Dermosopic images.xlsx'),('tile_general','Tile Images/General Tile images with link to dermoscopic images.xlsx'),('tile_high','Tile Images/HighRisk Tile images with link to dermoscopic images.xlsx')):
    f=read(n); f.to_pickle(f'{OUT}/{short}.pkl'); print('=====',short,f.shape)
    for c in f.columns:
        s=f.loc[:,c]; s=s.iloc[:,0] if getattr(s,"ndim",1)>1 else s; u=s.nunique(); print(f'   {str(c)[:60]!r}: {s.notna().sum():,} filled, {u:,} different',dict(s.value_counts().head(12)) if u<=30 else list(s.dropna().iloc[:3]))
