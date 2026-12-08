# Kabin360

Sanal giydirme araştırma projesinin web uygulaması. Yüklediğin üç fotoğraftan (ön, arka, yan) ve mezura
ölçülerinden bir **3B manken** üretir; ürün bağlantısından ya da kendi kıyafetinden deneme yapar; gardırop,
istek listesi, kombin ve kombin günlüğü tutar. Arayüz Türkçedir. Çalışma adı "Kabin360"dır
(`web/frontend/index.html` ve `src/App.tsx` içinde değiştirilebilir).

## Tek komutla çalıştırma

Depo kökünde (PowerShell):

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m web.server
```

Adres: <http://127.0.0.1:8000>. Sunucu derlenmiş ön yüzü (`web/frontend/dist`) de sunar. İlk açılışta örnek
veri tohumlanır, mankeni olmayan profiller için manken ve eksik uyum analizleri arka planda üretilir
(üst çubukta ilerleme görünür). Mevcut Gradio uygulaması (`app.py`, port 7860) ayrı çalışmaya devam eder.

Ön yüzü yeniden derlemek / geliştirmek için:

```powershell
cd web\frontend
npm install          # sürümler package.json'da birebir sabit
npm run build        # dist/ üretir (FastAPI bunu sunar)
npm run dev          # http://localhost:5173, /api ve /media sunucuya vekillenir
```

Testler: `.\.venv\Scripts\python.exe -m pytest web\tests -q` (hızlı; gerçek veriye dokunmaz, sahte deneme
koşucusu kullanır).

## Ekranlar

| Yol | Ekran |
|---|---|
| `/` | **Kabin**: solda ürün kaynakları (bağlantı, kendi kıyafetin, gardırop, istek listesi, katalog; Üst/Alt/Elbise), ortada 360° platformda 3B manken (Ön/Yan/Arka, sürükleyerek döndürme, Giydirilmiş/Manken/Isı haritası, beden hapları), sağda "Görünümün" (önerilen beden, bölge uyumu, "neden bu beden") |
| `/gardirop` | Askı (rail) ve ızgara görünümü, kategori ve sahip/denedim filtresi, renk paleti |
| `/istek-listesi` | İstek listesi |
| `/kombinler` | Kombin kur, mankende gör, etiketle |
| `/kombin-gunlugu` | Aylık takvim, gün başına kombin, not ve vesile etiketi, planlama |
| `/profil` | Fotoğraf yükleme, ölçüler, 3B manken üretimi (Blender mi Python yedeği mi, ölçü uyumu tablosu), GPU sunucu adresi |

Klavye: `1/2/3` = Ön/Yan/Arka, `G/M/H` = Giydirilmiş/Manken/Isı haritası.

## Mimari

- `web/backend/` (paket `web.backend`): FastAPI. `api.py` rotalar, `jobs.py` iş kuyruğu, `store.py` JSON depo
  (atomik), `lock.py` paylaşılan `goruntu/` klasörü kilidi, `scenes.py` görüntüleyici sahnesi.
- **Sunucu süreci torch/vton yüklemez.** Ağır işler alt süreçte çalışır: manken (`cli.py`), giydirilmiş gövde
  (`cli.py`), uyum analizi (`workers/analyze.py`), deneme (`workers/tryon.py`), bağlantıdan çekme
  (`workers/fetch.py`). Alt süreçler CPU'da çalışır (`CUDA_VISIBLE_DEVICES=-1`); deneme ve çekme işleri
  `out/goruntu.lock` kilidini alır (`scripts/kabin_test.py` ile aynı sözleşme), yani sıra beklemek normaldir.
- `web/backend/mannequin/`: silüetlerden 3B geometri (numpy), mezura ölçüsüne eşleme, Blender son işlemi ya da
  Python yedek yolu, fotoğraflardan projektif doku.
- `web/frontend/`: Vite + React + TypeScript, three.js (`@react-three/fiber`). Fontlar yerelden; çalışma anında
  dış ağ yok. Görüntüleyici gölgelendiricisi ön/yan/arka dokuları yüzey yönüne göre karıştırır.
- Veri: `out/web_data/` (git dışı). Kişisel fotoğraflar ve üretilen mankenler yalnız orada tutulur.

## Blender

Blender (5.x doğrulandı) bulunursa (`BLENDER_EXE`, PATH ya da `C:\Program Files\Blender Foundation\`) ham ağ
başsız (`-b`) kipte voxel remesh + yumuşatma + decimate ile temizlenir ve yanına `.blend` dosyası yazılır.
Bulunamazsa Python yedek yolu (marching cubes + Taubin) kullanılır; Profil ekranı hangisinin kullanıldığını
gösterir. Üretimi pencereli izlemek için `web/backend/blender/remesh_glb.py --show` kipi vardır
(`PROGRESS.md` §6).

## Sınırlar

- HD (GPU) render: Profil > Ayarlar'a sunucu adresi girilirse denemeler HD istenir; geliştirme sırasında
  denenmedi. Adres boşsa yerel mod.
- Trendyol/DeFacto bağlantısı veri setinde yoksa gerçek ağ çekişi yapılır (kazıyıcı hattı); geliştirmede
  denenmedi. Veri setindeki ürünler yerelden anında eklenir.
- Fiyat gösterilmez (veri yok).


## Şablon manken (MPFB) ve lisanslar

Ara açılarda (sürükleme/geçiş) silüet gövdesi yerine, kullanıcının boy/göğüs/bel/basen ölçüsüne uyan pürüzsüz, mat
taş-bej bir **şablon manken** gösterilir; tam Ön/Yan/Arka'da yine fotoğraf dokulu silüet gövdesi görünür.

- Üretim: `web/backend/blender/template_mannequin.py` — Blender 5.x başsız (`-b`), MPFB 2 ile kadın taban gövde, makro
  kaydırıcılar (boy, kilo, göğüs, oran) Gauss-Newton ile ölçüye oturtulur, halka başına radyal ince ayarla ölçü tam tutar,
  hafif A-pozu, yumuşatılmış yüz. Çıktı: `template.glb` + `template.blend` + `template.json` (mankenin klasöründe).
- İzleme kipi: `mannequin/template.py → show_command(...)` komutu ile Blender penceresinde adımlar tek tek izlenir.
- Kurulum (depoya eklenmez, `out/tools/mpfb/` ya da `KABIN360_MPFB`): MPFB 2 eklentisi (extensions.blender.org) ve
  "makehuman system assets" paketi (CC0) indirilip `out/tools/mpfb/bl_user/` altındaki yalıtılmış Blender kullanıcı
  klasörüne kurulur. Kurulu değilse şablon üretilmez, uygulama yalnız silüet gövdesiyle çalışır.
- Lisanslar: **MPFB GPL-3.0'dır ve yalnız araç olarak çalıştırılır** (kodu uygulamaya karıştırılmaz); üretilen
  gövde ve "makehuman system assets" varlıkları **CC0**'dır.
- Ölçü etiketi: motor manken fotoğrafı olmayan kumaş ölçü tahminlerini "fotoğrafsız: düşük güven" diye işaretlerse
  Kabin'de ürün ölçüsü "≈ … (yaklaşık)" gösterilir.
- Şablon stili: göğüs/göbek/kasık/kalça yumuşatılmış mağaza formu, el parmakları voxel ile birleştirilmiş, mat beyaz-taş
  malzeme. Giydirilmiş ürün varsa ara açıda şablonun ilgili bölgesi ürünün ortanca rengiyle boyanır (bölge sınırları
  giydirilmiş sonucun etiketlerinden: üst → omuzdan etek ucuna + kol ucu, alt → belden paçaya, elbise → ikisi);
  ürün yoksa nötr kalır. Şablon dosyasındaki tepe noktası rengi kol/bacak üyeliğini taşır (R=kol, G=bacak).

## Kabin orta alanı: Görünüm ve 3B Uyum (güncel yön)

- **Görünüm** sekmesi: HD giydirme sonucu 2B görüntüleyicide (Ön/Yan/Arka, yakınlaştırma/kaydırma, "önce/sonra", ısı haritası). En-boy oranı korunur.
- **3B Uyum** sekmesi: şablon manken + beden kabuğu + ölçü halkaları. Fotoğraf yansıtma yok; 3B yalnız beden/uyum içindir.
- Kabuk yarıçapı = vücut yarıçapı + max(0, etkin pay)/(2π); etkin pay motorun kumaş esnekliği toleransıyla (`fit.effective_ease_cm`, ısı haritasıyla aynı kural) hesaplanır. Renk skalası `vton/nodes/heatmap.py` ile aynıdır. Tabloda değeri olmayan bölge gri "veri yok".
- Eski silüet/projeksiyon yolu kapalıdır: `KABIN360_SILHOUETTE=1` (sunucu) ve `?silhouette=1` (arayüz) ile açılır.
- Bilinen fark: alt giyimde ısı haritası bel çevresini kemerin oturduğu hizada (kalçaya yakın) ölçer; kabuk tablo/doğal bel değerini kullanır.
