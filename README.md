# 👗 VTON - Beden Duyarlı Sanal Giydirme

3B vücut haritalama, segmentasyon, ANSUR tabanlı ölçeklendirme ve ısı haritası (darlık/bolluk) analizi yapan modüler bir Virtual Try-On pipeline'ı.

---

## 🚀 HD render için ücretsiz GPU sunucusu (Kaggle)

HD AI render (CatVTON + çok açılı MV-VTON) Kaggle'ın ücretsiz T4 GPU'sunda çalışır:

1. Kaggle'da *Create → New Notebook* → **File → Import Notebook** → `colab/kaggle_vton_server.ipynb`
2. *Session options*: **GPU T4 x2**, **Internet On** (telefon doğrulaması gerekir). Defteri **Private** bırakın.
3. **Run All** → son hücrenin yazdığı `https://....gradio.live` adresini uygulamadaki GPU sunucu adresi alanına yapıştırın.
4. İş bitince **Stop Session** (haftalık GPU kotası ≈30 saat).

Defter tek kaynaktan üretilir: `python colab/kaggle/build_notebook.py` (defteri elle düzenlemeyin).

> [!NOTE]
> - Hugging Face token'ı isteğe bağlıdır: Kaggle *Add-ons → Secrets* bölümüne `HF_TOKEN` olarak ekleyin. Token'ı koda yazmayın.
> - Sunucu adresi verilmezse HD render Hugging Face `yisol/IDM-VTON` alanını (günlük ücretsiz kota) kullanır.

---

## 📂 Paket Yapısı

```text
VTON/
├── vton/                      # pip install -e . ile kurulan paket
│   ├── __init__.py            # VTONEngine, SegFormerNode ... (lazy import)
│   ├── paths.py               # Tüm dosya yollarının tek merkezi
│   ├── engine.py              # VTONEngine - orkestrasyon
│   ├── renderer.py            # IDM-VTON HD render (HF_TOKEN ortam değişkeni)
│   ├── extractor.py           # rembg ile kıyafet ayıklama
│   ├── calibration.py         # RandomForest kalibrasyon yardımcıları
│   ├── nodes/
│   │   ├── segmentation.py    # Node-01: SegFormer segmentasyon
│   │   ├── body_mesh.py       # Node-02: 3B gövde tensörü
│   │   └── heatmap.py         # Node-03: darlık/bolluk ısı haritası
│   ├── scraper/
│   │   ├── pipeline.py        # vton_otonom_boru_hatti
│   │   ├── trendyol.py        # Selenium scraper + beden tablosu önbelleği
│   │   └── calibration.py     # Manken cm/piksel kalibrasyonu
│   └── models/
│       └── ansur.py           # ANSUR 3B çevre -> 2B genişlik
├── app.py                     # Gradio arayüzü
├── CLAUDE.md                  # AI / Geliştirici mimari ve dosya rehberi
├── colab/kaggle/              # Ücretsiz Kaggle GPU sunucusu (CatVTON + MV-VTON) kaynakları
├── pyproject.toml
├── requirements.txt
├── beden_tablolari.json       # Marka bazlı beden tablosu önbelleği
├── vton_calibration_memory.json
├── dataset/ansur/             # ANSUR II veri seti
└── goruntu/                   # Kullanıcı ön/arka/yan + manken görselleri ve maskeler
```

Dosya yolları `vton/paths.py` üzerinden repo köküne göre çözülür. Farklı bir veri klasörü için `VTON_HOME` ortam değişkenini ayarlayabilirsiniz.

---

## 💻 Yerel Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python app.py
```

Tek bir modülü test etmek için: `python -m vton.nodes.segmentation`, `python -m vton.scraper.pipeline` vb.
