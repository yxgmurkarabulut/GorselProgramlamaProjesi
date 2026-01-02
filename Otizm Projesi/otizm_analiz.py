import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import os
from datetime import datetime

st.set_page_config(
    page_title="Otizm Analiz Platformu", 
    layout="wide", 
    page_icon="🧬"
)
try:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import accuracy_score, roc_curve, auc
    sklearn_installed = True
except ImportError:
    st.error("⚠️ 'scikit-learn' eksik! Terminale 'pip3 install scikit-learn' yazın.")
    sklearn_installed = False

if 'df' not in st.session_state: st.session_state['df'] = None
if 'models_trained' not in st.session_state: st.session_state['models_trained'] = False

@st.cache_data
def load_data_smart():
    files = {"Yetişkin": "Adult_ASD.csv", "Çocuk": "Children_ASD.csv", "Ergen": "adolescent_ASD.csv", "Genç": "Young_ASD.csv"}
    combined_data = []
    
    for group_name, file_name in files.items():
        try:
            try: df = pd.read_csv(file_name, encoding='utf-8')
            except: df = pd.read_csv(file_name, encoding='latin1')
            
            df.columns = df.columns.str.lower().str.strip()
            new_cols = {}
            
            for col in df.columns:
                if 'family' in col or 'austim' in col: new_cols[col] = 'Family_mem_with_ASD'
                elif 'sex' in col or 'gender' in col: new_cols[col] = 'Sex'
                elif 'age' in col: new_cols[col] = 'Age_Years'
                elif 'jundice' in col or 'jaundice' in col: new_cols[col] = 'Jaundice'
                elif col.startswith('a') and any(char.isdigit() for char in col):
                    num = ''.join(filter(str.isdigit, col))
                    if num and 1 <= int(num) <= 10: new_cols[col] = f'A{num}'
                elif 'asd' in col or 'class' in col or 'trait' in col: new_cols[col] = 'ASD_traits'
            
            df.rename(columns=new_cols, inplace=True)
            df['Age Group'] = group_name
            combined_data.append(df)
        except: continue

    if combined_data:
        full_df = pd.concat(combined_data, ignore_index=True)
        if 'ASD_traits' in full_df.columns:
            full_df['ASD_traits'] = full_df['ASD_traits'].astype(str).str.strip().str.title()
            full_df['ASD_Target'] = full_df['ASD_traits'].map({'Yes': 1, 'No': 0, '1': 1, '0': 0})
        
        full_df['Sex_Code'] = full_df['Sex'].astype(str).str.lower().map({'m': 1, 'f': 0, 'male': 1, 'female': 0}) if 'Sex' in full_df.columns else 0
        full_df['Jaundice_Code'] = full_df['Jaundice'].astype(str).str.lower().map({'yes': 1, 'no': 0}) if 'Jaundice' in full_df.columns else 0
        full_df['Family_Code'] = full_df['Family_mem_with_ASD'].astype(str).str.lower().map({'yes': 1, 'no': 0}) if 'Family_mem_with_ASD' in full_df.columns else 0
        
        if 'Age_Years' in full_df.columns: full_df['Age_Years'] = pd.to_numeric(full_df['Age_Years'], errors='coerce')
        
        score_cols = [f'A{i}' for i in range(1, 11)]
        for col in score_cols:
            if col in full_df.columns:
                full_df[col] = pd.to_numeric(full_df[col], errors='coerce')
        
        req_cols = score_cols + ['Age_Years', 'ASD_Target']
        existing = [c for c in req_cols if c in full_df.columns]
        return full_df.dropna(subset=existing) 
    return None

if st.session_state['df'] is None: st.session_state['df'] = load_data_smart()
df = st.session_state['df']


def train_models(data):
    feature_cols = [f'A{i}' for i in range(1, 11)] + ['Age_Years', 'Sex_Code', 'Jaundice_Code', 'Family_Code']
    valid_features = [c for c in feature_cols if c in data.columns]
    X = data[valid_features]
    y = data['ASD_Target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }
    
    results = {}; trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = accuracy_score(y_test, model.predict(X_test))
        trained_models[name] = model
        
    return results, trained_models, X_test, y_test, valid_features

if df is not None and sklearn_installed and not st.session_state['models_trained']:
    acc, models, X_test, y_test, valid_feats = train_models(df)
    st.session_state.update({'model_acc': acc, 'trained_models': models, 'test_data': (X_test, y_test), 'valid_features': valid_feats, 'models_trained': True})

st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3063/3063176.png", width=100)
st.sidebar.title("Otizm Analiz Platformu")
st.sidebar.markdown("---")
page = st.sidebar.radio("Menü:", ["📊 Grafikler (Analiz)", "🧪 ML Laboratuvarı", "📝 Ön Tanı & Risk Testi", "📂 Veri Seti"])

if page == "📊 Grafikler (Analiz)":
    st.title("📊 Genel Veri Analizi")
    if df is not None:
        st.subheader("1. İlişki Haritası (Korelasyon)")
        st.plotly_chart(px.imshow(df[[f'A{i}' for i in range(1, 11)]].corr(), text_auto=True, color_continuous_scale='RdBu_r', aspect="auto"), use_container_width=True)
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Otizm Dağılımı")
            st.plotly_chart(px.pie(df, names='ASD_traits', hole=0.4, color='ASD_traits', color_discrete_map={'Yes':'#ef553b', 'No':'#636efa'}), use_container_width=True)
        with c2:
            st.subheader("Cinsiyet Dağılımı")
            st.plotly_chart(px.pie(df, names='Sex', hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel), use_container_width=True)
        st.markdown("---")
        st.subheader("3. Yaş ve Risk Yoğunluğu")
        st.plotly_chart(px.violin(df[df['Age_Years'] < 100], y="Age_Years", x="ASD_traits", color="ASD_traits", box=True, points="all", color_discrete_map={'Yes':'#ef553b', 'No':'#636efa'}), use_container_width=True)


elif page == "🧪 ML Laboratuvarı":
    st.title("🧪 ML Laboratuvarı")
    if st.session_state['models_trained']:
        t1, t2 = st.tabs(["🏆 Model Başarısı", "📈 ROC Eğrisi"])
        with t1:
            res_df = pd.DataFrame(list(st.session_state['model_acc'].items()), columns=['Model', 'Başarı Puanı'])
            res_df['Başarı Puanı'] *= 100
            st.plotly_chart(px.bar(res_df, x='Model', y='Başarı Puanı', color='Model', text_auto='.1f'), use_container_width=True)
            st.markdown("---")
            st.subheader("🔑 En Belirleyici Faktörler")
            rf = st.session_state['trained_models']['Random Forest']
            imp_df = pd.DataFrame({'Faktör': st.session_state['valid_features'], 'Önem': rf.feature_importances_}).sort_values('Önem', ascending=False)
            st.plotly_chart(px.bar(imp_df, x='Önem', y='Faktör', orientation='h', color='Önem', color_continuous_scale='Viridis'), use_container_width=True)
        with t2:
            mod = st.session_state['trained_models']['Random Forest']
            X_test, y_test = st.session_state['test_data']
            fpr, tpr, _ = roc_curve(y_test, mod.predict_proba(X_test)[:, 1])
            st.plotly_chart(px.area(x=fpr, y=tpr, title=f'AUC = {auc(fpr, tpr):.2f}', labels=dict(x='Yanlış Pozitif', y='Doğru Pozitif')), use_container_width=True)

elif page == "📝 Ön Tanı & Risk Testi":
    st.title("📝 Otizm Tarama ve Risk Analizi")
    with st.form("ai_form"):
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Yaşınız:", 1, 100, 20)
        gender = c2.selectbox("Cinsiyet:", ["Erkek", "Kadın"])
        jaundice = c3.selectbox("Doğumda Sarılık?", ["Hayır", "Evet"])
        family = c4.selectbox("Ailede Otizm?", ["Hayır", "Evet"])
        st.markdown("---")
        qs = ["1. Küçük sesleri fark ederim.", "2. Bütüne odaklanırım.", "3. Çoklu görev yapabilirim.", "4. İşim bölünürse hemen dönebilirim.", "5. İmaları kolay anlarım.", "6. Sıkılma belirtisini anlarım.", "7. Niyetleri anlamam.", "8. Kategorize etmeyi severim.", "9. Yüz ifadelerini okurum.", "10. Niyetleri anlamakta zorlanırım."]
        vals = []; raw_answers = {}; agree = [0, 6, 7, 9]
        c1, c2 = st.columns(2)
        for i, q in enumerate(qs):
            with c1 if i < 5 else c2:
                ans = st.radio(q, ["Katılıyorum", "Katılmıyorum"], horizontal=True, key=i)
                score = 1 if (i in agree and ans=="Katılıyorum") or (i not in agree and ans=="Katılmıyorum") else 0
                vals.append(score); raw_answers[f"Soru_{i+1}"] = score
        submitted = st.form_submit_button("RİSK ANALİZİ YAP VE KAYDET 💾", type="primary")
        if submitted:
            input_data = vals + [age, 1 if gender=="Erkek" else 0, 1 if jaundice=="Evet" else 0, 1 if family=="Evet" else 0]
            model = st.session_state['trained_models']['Random Forest']
            prob = model.predict_proba(np.array(input_data).reshape(1, -1))[0][1] * 100
            res = "YÜKSEK RİSK" if prob > 50 else "DÜŞÜK RİSK"
            if prob > 50: st.error(f"⚠️ SONUÇ: {res} (%{prob:.1f})"); st.progress(int(prob))
            else: st.success(f"✅ SONUÇ: {res} (%{prob:.1f})"); st.progress(int(100-prob))
            
            save_file = "yeni_kullanici_verileri.csv"
            new_entry = {"Tarih": datetime.now().strftime("%Y-%m-%d %H:%M"), "Yas": age, "Cinsiyet": gender, "Sonuc": res, "Skor": f"%{prob:.1f}", **raw_answers}
            new_df = pd.DataFrame([new_entry])
            if not os.path.exists(save_file): new_df.to_csv(save_file, index=False, encoding='utf-8-sig')
            else: new_df.to_csv(save_file, mode='a', header=False, index=False, encoding='utf-8-sig')
            st.toast("Yeni kullanıcı verisi başarıyla kaydedildi!", icon="💾")

elif page == "📂 Veri Seti":
    st.title("📂 Veri Yönetim Paneli")
    
    tab_ana, tab_yeni = st.tabs(["📚 Orijinal Eğitim Verileri", "👤 Yeni Kayıtlı Kullanıcılar"])
    
    with tab_ana:
        st.subheader("Sistemi Eğiten Ana Veri Seti")
        st.dataframe(df.sort_index(ascending=False), use_container_width=True)
        
    with tab_yeni:
        st.subheader("Sizin Testinizden Geçen Kişiler")
        if os.path.exists("yeni_kullanici_verileri.csv"):
            user_data = pd.read_csv("yeni_kullanici_verileri.csv")
            st.dataframe(user_data.sort_index(ascending=False), use_container_width=True)
            
            csv = user_data.to_csv(index=False).encode('utf-8-sig')
            st.download_button("💾 Yeni Verileri Excel/CSV Olarak İndir", csv, "toplanan_veriler.csv", "text/csv")
        else:
            st.info("Henüz yeni bir kullanıcı kaydı yapılmadı. 'Tanı Testi' sayfasından ilk kaydı oluşturabilirsiniz.")