import sys,re,zipfile
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8'); O=sys.argv[1]
a=pd.concat([(lambda f:f.loc[:,~pd.Index([str(c) for c in f.columns]).duplicated()])(pd.read_pickle(f'{O}/{n}.pkl')).assign(group=n) for n in('general','high')]); idc=a.columns[0]; a=a.rename(columns={idc:'file'})
print('all diagnoses (rows):',a.Diagnosis.value_counts().to_dict())
z=zipfile.ZipFile(r'D:\DATASET DOWNLOAD\866990d01449152d_NIMARE-A11453_A11453.zip'); jpg=[i.filename.split('/')[-1] for i in z.infolist() if i.filename.lower().endswith('.jpg')]
print('table rows',len(a),'different names',a.file.nunique(),'| images in archive',len(jpg),'different',len(set(jpg)),'| in table not archive',len(set(a.file)-set(jpg)),'| in archive not table',len(set(jpg)-set(a.file)))
print('  examples',sorted(set(a.file)-set(jpg))[:4],sorted(set(jpg)-set(a.file))[:4])
d=a[a.duplicated('file',keep=False)]; g=d.groupby('file'); print('repeated rows:',len(d),'names',g.ngroups,'| with conflicting diagnosis',int((g.Diagnosis.nunique()>1).sum()))
P=re.compile(r'^((General|HighRisk)\d+)_(Lesion\w+?)_visit(\d+)(.*)\.jpg$',re.I)
m=a.file.str.extract(P); print('names not understood:',a.file[m[0].isna()].unique()[:10],int(m[0].isna().sum()),'| extra text after visit:',m[4].value_counts().head(8).to_dict())
a['patient'],a['lesion'],a['visit']=m[0],m[0]+'_'+m[2],pd.to_numeric(m[3]); a=a.dropna(subset=['lesion']); a.to_pickle(f'{O}/derm.pkl')
inside=a[a.file.isin(set(jpg))]
L=inside.groupby('lesion').agg(patient=('patient','first'),group=('group','first'),visits=('visit','nunique'),images=('file','nunique'),dx=('Diagnosis',lambda s:sorted(set(s))))
L['mel']=L.dx.map(lambda s:'melanoma' in s); L['anymel']=L.dx.map(lambda s:any('melanoma' in x for x in s)); L.to_pickle(f'{O}/lesions.pkl')
print(f"\nDERMOSCOPY: {len(L):,} lesions, {L.patient.nunique()} patients, {inside.file.nunique():,} images | 2+ visits {int((L.visits>1).sum()):,} | visits per lesion {L.visits.value_counts().sort_index().to_dict()}")
print(f"  melanoma lesions {int(L.mel.sum())} ({L[L.mel].patient.nunique()} patients), other names with melanoma {int((L.anymel&~L.mel).sum())}; with 2+ visits {int((L.mel&(L.visits>1)).sum())} | visits {L[L.mel].visits.value_counts().sort_index().to_dict()} | by group {L[L.mel].group.value_counts().to_dict()}")
print('  lesions with more than one diagnosis over visits',int((L.dx.map(len)>1).sum()),'melanoma ones:',L[L.mel].dx.astype(str).value_counts().to_dict())
print('  tissue-tested lesions (diagnosis other than benign)',int(L.dx.map(lambda s:s!=['benign']).sum()))
for n in('tile_general','tile_high'):
    try: t=pd.read_pickle(f'{O}/{n}.pkl')
    except FileNotFoundError: print(n,'not read yet'); continue
    print('\n=====',n,t.shape,[str(c) for c in t.columns]); print(t.head(2).T.to_string())
