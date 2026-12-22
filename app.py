import streamlit as st
from inferensi import muat,prediksi,catat,JAWAB
st.title('Chatbot Intent Akademik FAST')
st.caption('Jangan memasukkan NIM, nama, atau data pribadi.')
ver=st.sidebar.selectbox('Versi model',['v2','v1'])
m=st.cache_resource(muat)(ver)
q=st.text_input('Pertanyaan Anda')
if st.button('Kirim'):
    h=prediksi(m,q); catat(q,h,ver=ver); st.session_state.r=(q,h,ver)
if 'r' in st.session_state:
    q,h,v=st.session_state.r
    if 'error' in h: st.warning(h['error'])
    else:
        st.success(f"Intent: {h['intent']}"); st.write(h['jawaban']); st.caption(f"Waktu respons {h['ms']:.1f} ms")
        if h['ragu']: st.info('Model kurang yakin, mohon periksa hasilnya.')
        k=st.selectbox('Jika salah, pilih intent yang benar',['(sudah benar)']+list(JAWAB))
        if st.button('Simpan masukan'): catat(q,h,k,v); st.success('Tersimpan.')
