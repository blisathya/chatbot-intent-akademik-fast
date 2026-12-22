import joblib,time,re,csv,os,datetime
import numpy as np
from preprocessing import bersihkan
JAWAB={'tanya_jadwal':'Cek jadwal di portal akademik atau pengumuman prodi.','tanya_nilai':'Cek KHS di portal akademik; hubungi dosen bila nilai belum muncul.','tanya_krs':'Lihat kalender akademik dan konsultasikan dengan pembimbing akademik.','tanya_beasiswa':'Pantau pengumuman beasiswa di bagian kemahasiswaan.','tanya_dosen':'Hubungi sekretariat prodi untuk informasi dosen.','tanya_administrasi':'Datang ke loket administrasi fakultas pada jam kerja.','tanya_lainnya':'Silakan hubungi layanan informasi fakultas.'}
def muat(ver='v2'): return joblib.load(f'models/model_{ver}.joblib')
def prediksi(m,teks):
    t0=time.perf_counter()
    if not teks or not teks.strip(): return {'error':'Input kosong. Tulis pertanyaan Anda.'}
    if len(teks)>300: return {'error':'Maksimal 300 karakter.'}
    x=bersihkan(teks,m['slang']); p=m['pipeline']
    if not x or p[0].transform([x]).nnz==0: return {'error':'Pertanyaan tidak dikenali. Gunakan kalimat lain seputar akademik.'}
    c=p[1]
    s=p.decision_function([x])[0] if hasattr(c,'decision_function') else p.predict_log_proba([x])[0]
    o=np.sort(s); i=p.predict([x])[0]
    return {'intent':i,'jawaban':JAWAB[i],'ragu':bool(o[-1]-o[-2]<0.3),'ms':(time.perf_counter()-t0)*1000}
def catat(teks,h,koreksi='',ver='v2'):
    os.makedirs('logs',exist_ok=True); f='logs/log_demo.csv'; baru=not os.path.exists(f)
    with open(f,'a',newline='') as o:
        w=csv.writer(o)
        if baru: w.writerow(['waktu','teks_anonim','intent','ms','koreksi','versi'])
        w.writerow([datetime.datetime.now().isoformat(timespec='seconds'),re.sub(r'\S+@\S+|\d{4,}','[x]',teks),h.get('intent','ditolak'),round(h.get('ms',0),2),koreksi,ver])
