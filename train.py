import json,joblib,csv,os,pandas as pd,numpy as np,sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from preprocessing import bersihkan
SEED=42
os.makedirs('models',exist_ok=True); os.makedirs('results',exist_ok=True)
d=pd.read_csv('data/dataset_intent_mahasiswa.csv')
assert d.teks.isna().sum()==0
dup=int(d.teks.duplicated().sum())
tr,va,te=[],[],[]
for k,g in d.groupby('intent'):   # split per grup kalimat dasar
    ids=np.random.RandomState(SEED).permutation(g.grup.unique())
    tr+=list(ids[:7]); va+=list(ids[7:8]); te+=list(ids[8:])
tr,va,te=[d[d.grup.isin(x)] for x in (tr,va,te)]
fb=pd.read_csv('data/umpan_balik.csv'); hard=pd.read_csv('data/uji_sulit.csv')
def latih(df,clf,C,slang):
    p=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.95,max_features=3000,sublinear_tf=True)),
                ('clf',LinearSVC(C=C,random_state=SEED) if clf=='svm' else MultinomialNB(alpha=C))])
    return p.fit([bersihkan(x,slang) for x in df.teks],df.intent)
def prediksi(p,df,slang): return p.predict([bersihkan(x,slang) for x in df.teks])
def f1(p,df,slang): return round(f1_score(df.intent,prediksi(p,df,slang),average='macro'),4)
val=[{'model':m,'param':c,'val_f1':f1(latih(tr,m,c,False),va,False)} for m in ('svm','nb') for c in (0.1,0.5,1.0)]
best={m:max((r for r in val if r['model']==m),key=lambda r:r['val_f1']) for m in ('svm','nb')}
pilih=max(best.values(),key=lambda r:r['val_f1'])
hasil={'n':len(d),'dup':dup,'split':[len(tr),len(va),len(te)],'validasi':val,'pilih':pilih,'test':{}}
for m,r in best.items():
    p=latih(tr,m,r['param'],False)
    hasil['test'][m]={'f1':f1(p,te,False),'acc':round(accuracy_score(te.intent,prediksi(p,te,False)),4)}
labels=sorted(d.intent.unique()); errs=[]
for ver,df,slang in (('v1',tr,False),('v2',pd.concat([tr,fb]),True)):
    p=latih(df,pilih['model'],pilih['param'],slang)
    joblib.dump({'pipeline':p,'slang':slang,'versi':ver},f'models/model_{ver}.joblib')
    yh=prediksi(p,hard,slang)
    hasil[ver]={'test_f1':f1(p,te,slang),'sulit_f1':f1(p,hard,slang),'sulit_benar':int((yh==hard.intent).sum()),'fitur':len(p[0].vocabulary_)}
    if ver=='v1':
        hasil['cm']=confusion_matrix(te.intent,prediksi(p,te,slang),labels=labels).tolist()
        v1=yh
    else:
        errs=[{'teks':t,'benar':a,'v1':b,'v2':c} for t,a,b,c in zip(hard.teks,hard.intent,v1,yh) if a!=b]
hasil.update(labels=labels,kasus=errs,n_sulit=len(hard),n_fb=len(fb))
json.dump(hasil,open('results/hasil_evaluasi.json','w'),indent=1)
pd.DataFrame(val).to_csv('results/hasil_validasi.csv',index=False)
json.dump({'seed':SEED,'model':pilih,'tfidf':'(1,2), min_df=2, max_df=0.95, sublinear','sklearn':sklearn.__version__},open('models/config.json','w'),indent=1)
json.dump({l:l.replace('tanya_','Pertanyaan ') for l in labels},open('models/label_map.json','w'),indent=1)
