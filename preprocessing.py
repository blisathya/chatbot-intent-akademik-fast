import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from functools import lru_cache
_st=StemmerFactory().create_stemmer()
_SW=set(StopWordRemoverFactory().get_stop_words())|{'tolong','mohon','info','pak','bu','halo','admin','permisi','mau','tanya','ya'}
SLANG={'kpn':'kapan','brp':'berapa','gmn':'bagaimana','dmn':'di mana','blm':'belum','jdwl':'jadwal','bsk':'besok','bsw':'beasiswa','dosbing':'dosen pembimbing','krsan':'krs','kluar':'keluar','dah':'sudah','tgl':'tanggal','perpus':'perpustakaan','max':'maksimal'}
_stem=lru_cache(maxsize=5000)(_st.stem)
def bersihkan(t,slang=False):
    t=re.sub(r'https?://\S+|@\w+',' ',t.lower()); t=re.sub(r'[^a-z\s]',' ',t).split()
    if slang: t=' '.join(SLANG.get(w,w) for w in t).split()
    return ' '.join(_stem(w) for w in t if w not in _SW)
