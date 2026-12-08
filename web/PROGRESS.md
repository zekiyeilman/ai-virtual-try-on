# Kabin360 — İlerleme ve Devir Notu

> Son güncelleme: 2026-12-05 (KT1–KT6 tamamlandı, bkz. §7). Bu dosya, işi devralacak agent'ın **yalnız bu dosyayı ve koddaki yorumları
> okuyarak** devam edebilmesi için yazıldı. Önce §1 (kurallar), sonra §5 (kalan işler) okunmalı.

**Durum özeti:** Kilometre taşı 1'in arka uç yarısı ve kilometre taşı 2'nin (3B manken) arka ucu bitti ve gerçek
veriyle çalıştı. Kullanıcı 1'in mankeni Blender yoluyla üretildi; ölçüler tutuyor. **Henüz yok:** FastAPI uygulaması
(rotalar), iş kuyruğu, deneme/bağlantı işçileri, React ön yüzü, testler, README. Sunucu henüz çalıştırılamaz.

---

## 1. Görev, gereksinimler ve kısıtlar (ilk brif)

### 1.1 Ne isteniyor
Mevcut sanal giydirme araştırma projesi (Türkçe tez + gelecekte ürün) için yeni, gösterişli bir web uygulaması.
**Bütün kullanıcı arayüzü metinleri Türkçe.** Çalışma adı **"Kabin360"** (sonradan değiştirilebilir olsun).

Kullanıcının sözleri (çeviri): "Sitem çok gelişmiş olsun. Yüklediğim kullanıcı fotoğrafı Blender ile ölçülere çok
doğru oturan bir 3B mankene dönüşsün; döndürülebilsin ama ekstra açı üretmeye gerek yok — ön/arka/yan
görünüşlerden türetmek yeter. Uygulamada: verilen bağlantıdan ürün deneme ya da kendi kıyafetimi yükleme; gardırop
(sahip olduklarım ya da denediklerim); istek listesi; kombinler; kombin günlüğü olsun; kıyafetleri 3B mankende
görüp seçebileyim. Ekstra bir şey eklersen ekle ve sonra söyle."

### 1.2 Ekranlar (Türkçe gezinme)
- **Kabin** (ana ekran, ilham: "HER FASHION" 3 sütun):
  - Sol = kaynaklar: ürün bağlantısı yapıştır → çek; kendi kıyafet fotoğrafını yükle; gardırop / istek listesi /
    katalog ızgarasından seç; kategori sekmeleri **Üst / Alt / Elbise-Tulum**.
  - Orta = yuvarlak 360° platform üzerinde 3B manken; **Ön / Yan / Arka** görünüş düğmeleri (yumuşak kamera
    geçişi), sürükleyerek döndürme, kip seçici **Giydirilmiş / Manken / Isı haritası**, beden hapları **XS–XXL**.
  - Sağ = **"Görünümün"** paneli: seçili parça(lar), önerilen beden, bölge başına uyum özeti (ısı haritası
    verisinden), eylemler (**Gardıroba ekle, İstek listesine ekle, Kombine ekle**), kısa **"neden bu beden"**
    açıklaması.
- **Gardırop**: sahip olunan + denenen + yüklenen parçalar; **askı (rail) görünümü** (ilham "Batch Merch":
  yatay askıda asılı kıyafetler, üzerine gelince kalkar/sallanır) + ızgara; kategori filtreleri.
- **İstek Listesi**.
- **Kombinler**: parçalardan kombin kur; mankende gör.
- **Kombin Günlüğü**: ALTA tarzı ay takvimi, gün başına kombin küçük resmi, not ve vesile etiketleri.
- **Profil**: Kullanıcı 1 / Kullanıcı 2 / yeni profil; ön/arka/yan fotoğraf yükleme; boy/göğüs/bel/basen/cinsiyet;
  3B manken üret (ve hangi yolla üretildiğini göster: **"Blender ile üretildi" / "Python yedek yolu"**);
  ayarlar: HD render için GPU sunucu adresi.

### 1.3 Tasarım
Özgün tasarım (ilham görselleri: ALTA takvimi, HER FASHION kabin düzeni, Meu Look sıcak gardırop planlayıcı,
Batch Merch askı). **Başka markaların logo/adlarını kopyalama yok** (ZARA/H&M logosu vb. yok); desteklenen
mağazalar düz metin olarak geçebilir: **DeFacto, Trendyol, Koton**. Görünüm: rafine, editoryal, nötr (fildişi/kırık
beyaz zemin, siyaha yakın mürekkep, tek ölçülü vurgu rengi), serif başlıklar + sade sans gövde, bol boşluk, yumuşak
gölgeler, yuvarlak kartlar, ince hareket. **Emoji yok, gradyan dalgaları yok.** Erişilebilir: gerçek düğme/etiket,
görünür odak, 4.5:1 kontrast, telefon genişliğinde çalışır. İstenirse `ui-ux-pro-max` / `ui-styling` skill'leri.

### 1.4 Mimari kararı (brifte verildi)
- Her şey **yeni `web/`** klasöründe:
  - `web/backend/` — FastAPI (paket `web.backend`), `python -m web.server` ile http://127.0.0.1:8000;
    derlenmiş ön yüzü de sunar (**tek komutla her şey**).
  - `web/frontend/` — Vite + React + TypeScript; `three` + `@react-three/fiber` + `@react-three/drei`;
    react-router; fontlar yerelden (@fontsource) — **çalışma anında CDN yok**. **Paket sürümleri birebir sabit.**
    Geliştirme: `npm run dev` (/api → :8000 vekil), üretim: `npm run build` → FastAPI sunar.
  - Veri: `out/web_data/` (zaten `out/` ile git dışı). Kişisel fotoğraflar ve üretilen ağlar yalnız orada.
- **3B manken fikri** (uygulandı, §3): silüetlerden geometri (numpy vektörel), Blender (varsa) son işlem, aynı
  kadrajdaki deneme sonuçlarının projektif dokulanması. Ön/Yan/Arka hizalarında görüntü fotoğrafa benzemeli.
- **Deneme işleri**: bağlantıdan ürün çekme (app'teki `linkten_veri_cek` mantığı + kazıyıcı hattı), kendi kıyafeti
  yükleme, deneme işi (profil, ürün, beden, kalıp, görünüşler) `scripts/kabin_test.py` gibi gerçek hattı çalıştırır,
  ilerleme sorgulama, sonuç "denendi" parçası olarak 3 sonuç + ısı haritası + öneriyle saklanır.

### 1.5 KESİN KISITLAR
1. **Dokunulmayacak dosyalar:** `vton/`, `scripts/`, `tests/`, `app.py`, `CLAUDE.md`, `colab/`. Başka bir agent
   (fotoğraf düzeltme) bunlarda çalışıyor. Motorda eksik varsa `web/backend/` içinde **adaptör** yaz ve rapora yaz.
2. **goruntu/ kilidi:** hat `goruntu/` klasörüne dosya yazar. `out/goruntu.lock` — `scripts/kabin_test.py` ile **aynı
   sözleşme** (atomik `O_EXCL`, içerik `{"pid","owner","t"}`, mtime 30 dk'dan eskiyse bayat). kabin_test saatlerce
   kilidi dönüşümlü tutacak; **kilidi beklemek normal**. Bizim uygulama: `web/backend/lock.py` (heartbeat ile).
3. **Gerçek deneme/motor işi geliştirmede yasak**, yalnız **en fazla BİR kısa yerel mod (Kaggle'sız) duman testi**,
   aynı kilidi alarak ve `kabin_test.py` süreci yokken (psutil ile bak). Akışı tohum sonuçlar / sahte koşucu ile
   geliştir. **Kaggle GPU sunucusunu çağırma.** (Bu duman testi henüz YAPILMADI.)
4. Yerel GPU küçük (4 GB) ve paylaşımlı: modeller tembel yüklensin; bizim alt süreçler `CUDA_VISIBLE_DEVICES=-1`
   ile CPU'da (Windows'ta boş değer yok sayılır, **"-1"** olmalı).
5. **git commit/push yok.** Hiçbir yere yükleme yok. `.env` içindeki HF_TOKEN yazdırılmaz.
6. Python: her zaman `<depo>\.venv\Scripts\python.exe`, ortam
   `PYTHONIOENCODING=utf-8`. Node v21.2 + npm 10.2. trimesh 4.5.3 .venv'e kuruldu (saf Python). Küçük saf Python
   bağımlılıkları kurulabilir. Mevcut Gradio uygulaması (`app.py`, port 7860) çalışmaya devam etmeli; bizimki ek.
7. Kişisel veri: Kullanıcı 2 fotoğrafları (`goruntu/user2_*.png`) kişisel — yalnız `out/web_data/` altına kopyalandı.
8. CLAUDE.md kuralları: piksel döngüsü yok (numpy/cv2 vektörel), modeller `get_global_models()` tekil kaydından,
   dosya adlarında Türkçe karakter yok (`on`, `arka`, `yan`), göreli `goruntu/` yerine `vton.paths.goruntu`.
9. **Fiyat uydurma yok** (veri setinde fiyat yok → fiyat gösterilmez).
10. **Blender ek istekleri (koordinatör):** otomatik yol `-b` ile aynen kalsın; `remesh_glb.py --show` izleme
    kipi (bitti, §3.4); **her manken üretiminde GLB yanına .blend** (bitti); GUI'yi agent kendisi açmaz; ilk gerçek u1
    mankeni üretilince izleme komutu "main"e gönderilir (**GÖNDERİLDİ**, 2026-12-02) ve buraya yazılır (§6).

### 1.6 Bitiş koşulları
- Her kilometre taşından sonra bu dosyaya kısa Türkçe durum notu.
- Testler `web/tests/` (pytest; hızlı: geometri, kayıt matematiği, API duman testi TestClient ile, kilit
  davranışı) + `npm run build`; sonda mevcut test takımı bir kez: `.venv\Scripts\python.exe -m pytest tests -q`
  (değiştirmeden, bir şey bozmadığımızı göstermek için).
- Arayüzün gerçekten çizildiğini doğrula: sunucuyu başlat, sayfaları/API'yi getir; başsız tarayıcıyla Kabin ekran
  görüntüsü (Chrome 158 + selenium 4.49 .venv'de var; WebGL için `--use-angle=swiftshader` gerekebilir).
- `web/README.md` (Türkçe): ne olduğu, tek komutla çalıştırma, mimari, Blender notu.
- **Son rapor (Türkçe, ≤ 350 kelime):** ekran ekran ne bitti, tam çalıştırma komutu + URL, manken Blender mı yedek
  mi, eklenen ekstralar, bilinen eksikler/hatalar, motor ihtiyaçları; doğrulanmayanlar dürüstçe.

---

## 2. Veri kaynakları (hazır, GPU gerektirmez)

- Kullanıcı 1 fotoğrafları `goruntu/user_{on,arka,yan}.jpg` (2528×1696; yan 2304×1856). Boy 164, göğüs 92, bel 60,
  basen 89. Kullanıcı 2: `goruntu/user2_*.png` (170/100/84/114, kişisel).
- 34 bitmiş HD deneme: `out/kabin_test/<ürün>_u1_<beden>_files/temp_result_{on,arka,yan}.jpg` — **kullanıcı
  fotoğrafıyla birebir aynı kadraj**. `temp_result_<v>_heatmap.jpg` = [fotoğraf genişliğinde kaplama | sağda kesit
  paneli] (ön: 2454 = 1696 + 758 piksel). `koton_4157796` için XS/M/XXL üç beden var. `trendyol_839830316`'nın
  `_files` klasörü yok (yalnız birleşik görsel) → tohumlanmadı.
- `temp_result_<v>_cmask.png` CatVTON boyama maskesidir, **giysi silüeti değildir** (kolları/omuzları da kapsar);
  silüet için sonuç görüntüsünde SegFormer kullanılır.
- Ürün verisi `dataset/defacto/<id>/ground_truth.json` (6078 ürün; ad, garment_type, fit_type_app,
  fabric_stretch_app, size_table, model_gt, images). Adlarda noktasız-ı bozulması var ("Slım Fıt") → `names.py`.
- SegFormer etiketleri (mattmdjaga/segformer_b2_clothes): 0 arka plan, 2 saç, 4 üst giyim, 5 etek, 6 pantolon,
  7 elbise, 8 kemer, 9/10 ayakkabı, 11 yüz (gövde derisi de 11 olabilir), 12/13 bacak, 14/15 kol, 16 çanta, 17 atkı.
- Kullanıcı 1'in yan fotoğrafında yüz **sola** bakar (MediaPipe: burun x < kulak x) → kayıt aynalar, yan kamera +x.

---

## 3. Mimari ve kararlar (yapılanlar, dosya dosya)

### 3.1 Genel
- **Sunucu süreci torch/vton yüklemez.** Ağır işler (segmentasyon, motor, uyum analizi) alt süreçte çalışır:
  GPU belleği paylaşımlı ve küçük; iş bitince bellek boşalır; çöken iş sunucuyu düşürmez. Sunucu süreci yalnız
  numpy/cv2/scipy/skimage/trimesh ile çalışan işleri (doku çevirme, kombin birleştirme) yapabilir.
- **Depoyu yalnız sunucu yazar** (`db.json`, atomik). Alt süreçler sonucu `--out-json` dosyasına yazar; sunucu
  işler. CLI elle kullanıldığında `--update-store` ile depoyu kendisi günceller (sunucu kapalıyken).
- Kişisel/üretilmiş her şey `out/web_data/` (git dışı). Şu an ~190 MB (tohum deneme görüntüleri kopyalandı ki
  diğer agent `out/kabin_test`'i yeniden üretse de veriler bozulmasın).

### 3.2 `web/backend/` dosyaları
| Dosya | Durum | Ne yapar |
|---|---|---|
| `config.py` | bitti | Yollar (`DATA_DIR` = `out/web_data`, `KABIN360_DATA` ile değişir — testler için), `GORUNTU_LOCK`, `LOCK_STALE_S=1800`, app seçenek metinleri, `category_of()` (`ust`/`alt`/`elbise`). |
| `store.py` | bitti, elle denendi | JSON depo; `tx()` bağlamı atomik kaydeder; `get/all/put/patch/delete/value/set_value`; `get_store()` tekil. |
| `lock.py` | bitti, **test yok** | `goruntu_lock(...)` bağlam yöneticisi: O_EXCL, bayat kilit silme, bekleme geri çağrısı `on_wait(info)`, 60 sn heartbeat (`os.utime`), yalnız kendi kilidini siler. `read_lock()` arayüzde "sırada/kimde" göstermek için. |
| `names.py` | bitti | `CURATED` (tohum ürünleri için kısa adlar), `clean_name` (noktasız-ı onarımı), `slug_title(url)` (Trendyol adı yoksa). |
| `fit.py` | bitti, **test yok** | Motorun eşikleriyle durum kodu (`dar/tam/rahat/bol`), `normalize_rows` (düz yarım ölçü → çevre), `explain()` = "Bu beden sana nasıl?" kartı (başlık + bölge cümleleri + "neden" + manken görünümü notu), `summarize()`. |
| `media.py` | bitti, tohumda çalıştı | `resolve_virtual('ds/<id>/<dosya>' \| 'data/<yol>')` güvenli yol (dışarı kaçış yok), `thumb()` önbellekli WebP, `make_cutout()` (RGBA kıyafet → kırpılmış WebP, askı görünümü için), `palette()` (k-ortalama baskın renkler). |
| `catalog.py` | bitti, **dizin henüz kurulmadı** | Veri seti dizini `out/web_data/cache/catalog_index.json` (ilk çağrıda arka planda kurulur, 6078 JSON okur), `search(q, category, gender, source, offset, limit)`, `record(pid)`. |
| `seed.py` | bitti, **çalıştırıldı** | Profiller u1+u2 (fotoğraflar `profiles/<id>/{on,arka,yan}.jpg`), 34 deneme (`tryons/<id>/result_<v>.jpg`, `heat_<v>.jpg`), 38 ürün (32 gardırop + 6 istek listesi), kesit görselleri + renkler, sahip olunanlar (`OWNED`), 5 kombin, 9 günlük kaydı (bugüne göreli; ileri tarihliler `planned`). |
| `scenes.py` | yazıldı, **çalıştırılmadı** | Görüntüleyici sahnesi: `body_scene(profile)`, `tryon_scene(tryon, profile)` (deneme dokularını isteğe bağlı üretir: `tryons/<id>/m_<imza>/tex_<v>.jpg`, `heat_<v>.jpg`; giydirilmiş ağ varsa onu verir), kombin: `composite_outfit(layers)` (alt katman taban, üst katman SegFormer giysi maskesiyle üstte), `composite_labels(layers)` (kombin silüeti). |
| `cli.py` | bitti; `seed` ve `mannequin` **çalıştı**; `dressed`, `dressed-all` **çalıştırılmadı** | Alt süreç giriş noktası (bkz. §6). `build_dressed_for(tryon, profile)` sonuç görüntülerini segmentler (`seg_<v>.npz` önbelleği) + giydirilmiş gövde + dokular. |
| `workers/analyze.py` | yazıldı; çekirdeği satır içi betikle doğrulandı, **dosya olarak çalıştırılmadı** | Uyum analizi adaptörü: `object.__new__(VTONEngine)` ile **model yüklemeden** motorun `recommend_for_product` + `fit_summary` kodu çalışır (3420726 için motorla aynı sonuç: önerilen L, manken görünümü XXL). Tüm bedenler için `by_size` + `recommended`. İçe aktarma ~26 sn → ürünleri tek alt süreçte toplu işle. Not: `ref_photo=None` (fotoğraf/DINO özniteliği yok) — tabloda olmayan ölçülerde motorun "tahmin" sütunu anlamsız çıkabiliyor; arayüz yalnız `used` (tablo) değerlerini gösterir, kaynak `tablo/tahmin` olarak işaretli. |

### 3.3 3B manken (`web/backend/mannequin/`) — **bitti, gerçek veriyle çalıştı**
Koordinat sözleşmesi (cm içte, GLB'de metre): Y yukarı (0 = taban, H = boy), +x = ön fotoğrafın sağı,
+z = yüzün baktığı yön (ön kamera), köken = kalça eklemi ortası. Kullanıcının sağ eli −x tarafındadır.
- `segment.py`: `analyze_image` (~1400 px boya indirip `get_global_models().get_semantic_map` + `detect_pose`),
  `analyze_file` (npz önbellek), `person_mask` (en büyük bileşen + küçük delik doldurma), etiket sabitleri.
- `registration.py`: `ViewReg` (yatay ölçek/köken/ayna + **parçalı doğrusal dikey eşleme**: baş üstü/taban = boy,
  omuz/kalça/diz/bilek iskelet noktaları ön görünüşün yüksekliklerine oturtulur). Arka fotoğraf aynalanır; yan
  fotoğrafın yönü burun–kulak ile (`side_faces_right`). `register_views`, `key_heights`.
- `geometry.py`: satır başına (0,6 cm) ön koşular → gövde/bacak/kol (kol = SegFormer 14/15); yan görünüşten
  derinlik aralığı (izlemeli ana koşu; at kuyruğu baş derinliği ≤ 1,3 × genişlik ile arkadan kırpılır).
  **Kol örtmesi**: yan fotoğrafta kol gövdenin bir kenarını örtüyorsa (kolla birleşik koşu taşar) o kenar iki değerin
  ortası sayılır. Gövde kesiti **süper-elips**; **mezura eşlemesi**: göğüs (en derin satır), bel (en dar), basen
  (önden en geniş) satırlarında çevre ölçüye eşitlenir: önce üs n ∈ [2,0; 2,8], yetmezse derinlik çarpanı k
  (**ön kenar sabit** → fotoğrafta görünen göğüs/karın profili korunur), profil satırlara yayılır.
  Bacaklar yaklaşık dairesel (b ≤ 1,12a), ayaklar tam derinlik; önde üst üste binen bacaklar iskelet zinciriyle
  ikiye bölünür; ağ altında 9 cm yumuşak geçiş (`blend_crotch`). Yaklaşık işaretli uzaklık alanı → Gauss (y'de
  1,4 cm) → marching cubes → Taubin. `measure_torso` = **kolsuz** gövde alanında kontur çevresi (mezura gibi;
  ellerin kalçaya değmesi ölçüyü bozmasın) + görüntüleyici için halka noktaları. Hedeften sapma > 0,3 cm ise hedef
  bir kez düzeltilip yeniden kurulur. `view_visibility`: köşe başına ±x/±z görünürlüğü (önünde dolu voksel varsa
  o yönün fotoğrafı boyanmaz — yandan bakışta gövdenin önündeki kol) → GLB `COLOR_0` (R=+x, G=−x, B=+z, A=−z).
- `textures.py`: doku pikseli → cm → kayıt tersi → kaynak piksel (`cv2.remap`), 2048 px yükseklik; silüet dışı en
  yakın kişi pikseliyle doldurulur (`bleed_fill`, gri saçak olmasın). Arka doku aynalı saklanır; **ön ve arka
  dokular aynı formülle (u = (x−x0)/(x1−x0)) okunur**, yan doku u = (z−z0)/(z1−z0); v = (y−y0)/(y1−y0)
  (three.js `flipY=true` ile doğru).
- `build.py`: `build_body` (analiz → kayıt → kesit → ağ → Blender/yedek → görünürlük → dokular → `meta.json`);
  `profile_signature` (fotoğraf + ölçü değişince yeni klasör = önbellek anahtarı); `postprocess_mesh`
  (`<stem>_raw.glb` → Blender varsa `<stem>.glb` + `<stem>.blend`); `finalize_glb` (görünürlük renkleri);
  `tryon_textures`, `heatmap_overlay` (ısı haritasının sol kısmı), `build_dressed` (deneme sonucu silüetleri +
  gövde hacmiyle **birleşim** → etek kloşu/geniş paça 3B'de görünür; gövdenin kayıt ve kesit profili aynen
  kullanılır). `meta.json`: `rects_m` (doku dikdörtgenleri), `textures`, `side_camera` ("+x"/"-x"), `keys_cm`,
  `calibration`, `shape_profile`, `legs_cm`, `measurements` (hedef/model/halka), `regs`, `pipeline`, `blend_file`.
- `blender_runner.py`: `find_blender()` (BLENDER_EXE → PATH → `C:\Program Files\Blender Foundation\Blender*`),
  `remesh_with_blender(..., blend=)`, `show_command(...)`, `blender_version()`.

**Ölçülen sonuç (Kullanıcı 1, gerçek çalıştırma):** `out/web_data/mannequins/u1/21809416c4c0/` — Blender 5.3.0
yolu, 123.412 üçgen, 41,6 sn (çoğu model yükleme). Mezura vs manken: göğüs 92 → 91,7; bel 60 → 60,1;
basen 89 → 88,9 cm. Yalnız fotoğraftan (eşlemesiz) çevreler: göğüs 87,8 / bel 73,3 / basen 93,4 idi.

### 3.4 Blender (`web/backend/blender/remesh_glb.py`) — bitti
- Otomatik: `blender -b --factory-startup -P remesh_glb.py -- --in X_raw.glb --out X.glb --blend X.blend
  --faces 150000 --voxel 0.006` → içe aktar → birleştir → Voxel Remesh (6 mm) → Laplacian (4 yineleme) →
  Decimate (≤150k üçgen) → yumuşak gölgeleme → GLB (malzemesiz, Y yukarı) + .blend. **Blender 5.3 ile doğrulandı**:
  sınırlar milimetre düzeyinde korunuyor, su geçirmez ağ.
- `--show`: pencereli; ham ağ içe aktarılır, `bpy.app.timers` ile ~2 sn arayla adımlar tek tek uygulanır (tel kafes
  açık), her adımda görünüm mankene odaklanır ve hafifçe döner, adım adı + üçgen sayısı mankenin üstünde metin
  nesnesi; sonda `.blend` kaydedilir, pencere açık kalır (`--interval` ayarlanabilir, `--out` verilirse GLB de
  yazar). Başsız kuru çalıştırmada hata yok; **zamanlayıcılı GUI adımları görsel olarak doğrulanmadı**.
- Python yedek yolu: aynı sözleşme (marching cubes + Taubin, voksel 0,6 cm → ~125–150k üçgen; fast_simplification
  kurulu değil, `decimate()` o yüzden çoğunlukla işlem yapmaz).

---

## 4. Tasarım ve ön yüz planı (henüz kod yok)

- **Sürümler (Node 21 uyumu önemli):** Vite **5.4.21** (Vite 6/7 `engines` Node 21'i dışlıyor), `@vitejs/plugin-react`
  4.3.4, React + react-dom 19.1.x (fiber 9: react ≥19 <19.4), `three` 0.17x–0.18x, `@react-three/fiber` 9.x,
  `@react-three/drei` 10.7.x, `react-router-dom` 7.x, TypeScript 5.9.3, `lucide-react` (ikonlar),
  `@fontsource/*` (ör. serif: Instrument Serif ya da Fraunces; sans: Inter — Türkçe glifler latin-ext alt kümesinde).
  `npm view <paket> version` ile sürümleri seçip **birebir** sabitle. drei `Environment` önayarları CDN'den HDR
  indirir → **kullanma**; ışıklar + `ContactShadows` yeter.
- **Görüntüleyici gölgelendiricisi** (özel `ShaderMaterial`): GLB yüklenince `geometry.setAttribute('vis',
  geometry.getAttribute('color'))`; uniform'lar `texOn/texArka/texYan`, `rectFront (x0,y0,x1,y1)`,
  `rectSide (z0,y0,z1,y1)` (metre, `meta.rects_m`), `mode` (0 porselen manken, 1 dokulu, 2 ısı). Ağırlıklar
  (nesne uzayı normali n): ön = max(n.z,0)^k·vis.b, arka = max(−n.z,0)^k·vis.a, yan = |n.x|^k·(n.x>0 ? vis.r : vis.g);
  renk = Σw·doku / Σw (Σw≈0 ise vis'siz ağırlık). Fotoğraf sadakati için dokulu renk ≈ doku × mix(1, lambert, 0.25).
  Yan doku iki yanda da kullanılır (simetri varsayımı).
- **Kamera:** dar FOV (~20°) perspektif, hedef y = boy/2. OrbitControls azimut θ: kamera (sinθ, ·, cosθ) → Ön θ=0,
  Arka θ=π, **Yan θ = +π/2 eğer `side_camera == "+x"`** (Kullanıcı 1 böyle), değilse −π/2. Geçiş: useFrame içinde
  azimutu yumuşak ara değerle. Platform: yuvarlak disk + `ContactShadows`; "360°" etiketi; otomatik döndürme düğmesi.
- **Ölçü halkaları** (ekstra): `scene.rings` (göğüs/bel/basen noktaları, metre) → drei `Line` + etiket
  "Göğüs 91,7 cm (hedef 92)". Manken kipinde göster.
- **Düzen:** masaüstü 3 sütun (sol ~340 px kaynaklar, orta görüntüleyici, sağ ~360 px "Görünümün"); tablette yan
  çekmeceler; telefonda alt sekme çubuğu + dikey yığın. Üst çubuk: serif "Kabin360" yazısı, Türkçe gezinme, sağda
  profil seçici. Renk: fildişi zemin (#F6F3EE civarı), mürekkep (#1C1B19), tek vurgu (ör. koyu zeytin/kiremit),
  ısı haritası renkleri yalnız ısı kipinde (kırmızı dar, sarı tam, yeşil bol) + metin açıklaması.
- **Gardırop askısı:** krom çubuk (CSS), kıyafet kesit görselleri (`product.cutout`, saydam WebP) askı kancası
  SVG'siyle asılı; üzerine gelince `transform-origin` kancada hafif sallanma/kalkma; `prefers-reduced-motion`'a uy.
  Kesiti olmayan ürünlerde kart + ürün fotoğrafı.
- **Kombin günlüğü:** ay ızgarası (Pzt başlangıçlı, Türkçe ay/gün adları), hücrede kombin kapak görüntüsü
  (`composite_on.jpg` ya da ilk denemenin `result_on.jpg` küçüğü, yüzden dize kırpılmış), gün tıklanınca yan panel:
  kombin seç, not, etiketler (İş, Günlük, Davet, Spor, Gezi, Hafta sonu, Kış…), "planlandı" (gelecek tarih) rozeti.

---

## 5. Kalan işler (kilometre taşı sırasıyla)

### KT1 (kalan): FastAPI + ön yüz iskeleti
1. `web/backend/jobs.py` — iş kuyruğu: iki iş parçacığı (kuyruk **"lock"**: deneme, bağlantı; kuyruk **"cpu"**:
   manken, giydirilmiş gövde, analiz, kombin). İş = alt süreç `[config.PYTHON_EXE, "-m", <modül>, ...]`, ortam
   `PYTHONIOENCODING=utf-8` (+ cpu işlerinde `CUDA_VISIBLE_DEVICES=-1`), çıktı `jobs/<id>/log.txt`, ilerleme
   `--progress jobs/<id>/progress.json` (0,5 sn'de bir okunur), sonuç `--out-json`; bitince depoya işlenir
   (manken → `profiles[id].mannequin = {status, version, pipeline, updated_at}`; giydirilmiş →
   `tryons[id].scene[sürüm] = {dressed: True}`; analiz → `products[pid].analysis[profil] = {...}`).
   İş kaydı: `{id, kind, status: queued|waiting_lock|running|done|error, progress, message, params, result,
   created_at, started_at, finished_at}`. Açılışta: tohum yoksa `seed()`; mankeni olmayan profil için manken işi;
   analizi olmayan ürünler için **tek toplu** analiz işi (`workers.analyze`, giriş JSON: items =
   [{product_id, record (ground_truth.json), profile}]); manken hazırsa giydirilmiş gövdesi olmayan denemeler.
2. `web/backend/api.py` + `app.py` (`create_app()`), `web/server.py` (`python -m web.server` → uvicorn
   127.0.0.1:8000). Önerilen rotalar:
   `GET /api/health`, `GET /api/state` (profiller, aktif profil, ayarlar, sayılar, kilit durumu `lock.read_lock()`),
   `GET/POST /api/profiles`, `PATCH /api/profiles/{id}`, `POST /api/profiles/{id}/activate`,
   `POST /api/profiles/{id}/photos/{view}` (multipart → `profiles/<id>/<view>.jpg`, manken durumunu "eski" yap),
   `POST /api/profiles/{id}/mannequin` (iş), `GET /api/scene?profile=&tryon=&outfit=` (`scenes.py`),
   `GET /api/catalog?q=&category=&gender=&offset=&limit=`, `GET /api/products/{id}` (+ `fit.summarize` ile beden
   kartları), `POST /api/products/upload` (görsel + kategori/kalıp/esneklik/ad → `products/<id>/`),
   `POST /api/products/fetch {url}` (iş), `GET /api/tryons?profile=`, `POST /api/tryons {product_id, profile_id,
   size, hd}` (iş), `GET/PUT/DELETE /api/wardrobe/{pid}` (owned, not), `GET/PUT/DELETE /api/wishlist/{pid}`,
   `GET/POST/PATCH/DELETE /api/outfits[/{id}]`, `GET /api/diary?month=YYYY-MM`, `PUT/DELETE /api/diary/{tarih}`,
   `GET /api/jobs`, `GET /api/jobs/{id}`, `GET/PATCH /api/settings`, `GET /api/img?src=ds/..|data/..&w=400`
   (`media.thumb`), statik `/media` = `out/web_data`, statik ön yüz `web/frontend/dist` + SPA geri dönüşü
   (`/api` ve `/media` dışındaki her yol `index.html`).
3. `web/frontend/` iskeleti: Vite + React + TS, router (Kabin `/`, Gardırop `/gardirop`, İstek Listesi `/istek-listesi`,
   Kombinler `/kombinler`, Kombin Günlüğü `/kombin-gunlugu`, Profil `/profil`), tasarım sistemi (CSS değişkenleri),
   API istemcisi, `vite.config.ts` içinde `/api` ve `/media` → `http://127.0.0.1:8000` vekili.
4. `.gitignore`: `web/frontend/node_modules/` **eklendi**; `dist/` zaten genel kuralla yok sayılıyor.

### KT2: 3B görüntüleyici
Ağ + dokular hazır (§3.3). Yapılacak: R3F görüntüleyici (§4), Ön/Yan/Arka geçişleri, üç kip, ölçü halkaları,
başsız Chrome ekran görüntüsüyle Ön/Yan/Arka'da fotoğrafa benzediğini kontrol. Ardından
`python -m web.backend.cli dressed --tryon 3517702_u1_M --update-store` ile **giydirilmiş gövdeyi ilk kez dene**
(hiç çalıştırılmadı) ve sonra `dressed-all` (34 deneme × ~10–15 sn + Blender ~7 sn; arka planda).
Bilinen geometri kusurları: kalça–uyluk geçişinde hafif "şort kenarı" izlenimi (gerçek WebGL'de bak; gerekirse
`blend_crotch` aralığını/üssünü artır), eller kürek gibi, baş kask gibi (saç dahil). Bunlar yan/arka hizada
dokuyla büyük ölçüde örtülüyor.

### KT3: Profil ekranı
Fotoğraf yükleme (ön/arka/yan; yön rehberi metni), ölçü formu, "3B mankeni üret" (iş + ilerleme), sonuç:
"Blender ile üretildi / Python yedek yolu", üçgen sayısı, **ölçü uyumu tablosu** (mezura vs manken, meta
`measurements` + yalnız fotoğraf `calibration.photo_only_cm`), ayarlar (GPU sunucu adresi; boşsa yerel mod).

### KT4: Deneme işi + bağlantıdan çekme (kilitli)
- `web/backend/workers/tryon.py` (alt süreç): `lock.goruntu_lock(purpose=..., on_wait=ilerleme "Sırada: paylaşılan
  klasör başka bir işte")` içinde: ürün görsellerini `goruntu/`'ya `scripts/kabin_test.py:stage_product` ile aynı
  planla yaz (`olcu_ref.jpg ← olcu_ref|on|duz_on`, `on.jpg ← duz_on|on`, `arka.jpg ← duz_arka|arka`,
  `yan.jpg ← yan`; yoksa arka/yan sil) → `import app` → `app.islem_baslat(ön, arka, yan (RGB), giysi=goruntu("on.jpg")
  RGB, boy, göğüs, bel, basen, cinsiyet, garment_type, fit, stretch, manken_bedeni, beden, use_ai,
  sunucu_url if use_ai else "", product_record=rec, use_ml_correction=True, progress=geri_çağrı)` (geri çağrı
  `progress(kesir, desc=...)` imzalı) → `goruntu/temp_result_*` + `temp_garment_extracted_*` dosyalarını
  `tryons/<id>/` altına kopyala (`result_<v>.jpg`, `heat_<v>.jpg`) → uyum: `app.engine.fit_summary(beden, um, gt,
  stretch)`, `app.engine.last_recommendation`, `last_waist_verdict`, `last_model_look`; tüm bedenler için
  `fit_summary(s, ...)` (öneri hesabı tüm bedenlerin dökümünü doldurur). Kendi yüklenen kıyafette
  `garment_img = yüklenen görüntü`, `product_record=None`. **Sahte koşucu**: `KABIN360_FAKE_TRYON=1` → kilit alınır,
  aynı ürünün (yoksa aynı kategorinin) tohum sonucu kopyalanır, ilerleme adımları taklit edilir (testler + geliştirme).
  Deneme bitince otomatik giydirilmiş gövde işi.
- `web/backend/workers/fetch.py`: DeFacto bağlantısı → ürün no (`-(\d{6,})` sonu) → `dataset/defacto/<no>` varsa
  **yerelden anında** içe aktar (ağsız, kilitsiz); yoksa kilit altında
  `vton.scraper.defacto.defacto_otonom_boru_hatti(url)` → `goruntu/{olcu_ref,on,arka,yan}.jpg` + `product_record`
  → `products/<no>/` altına kopyala. Trendyol → `vton.scraper.pipeline.vton_otonom_boru_hatti(url)` (ad dönmez →
  `names.slug_title`; motor bu ürünlerde `vton_calibration_memory.json`'daki `kazilan_gercek_olculer`'i okur →
  çekişte bu dosyanın kopyasını ürün klasörüne al, denemeden önce kilit altında geri yaz). Koton bağlantısı: yalnız
  veri setinde varsa (`koton_<no>`). Gerçek ağ çekişi geliştirmede denenmemeli (Akamai engeli riski) — raporda belirt.
- **Tek yerel duman testi** (isteğe bağlı, en fazla bir kez): kabin_test süreci yokken, kilitle, `hd=false`.

### KT5: Gardırop / İstek Listesi / Kombinler / Kombin Günlüğü
Veri tohumlu (§3.2 seed). Kombin sahnesi: katmanlar (alt → üst; elbise tek), `scenes.composite_outfit` için her
denemenin `seg_<v>.npz`'i gerekir (giydirilmiş gövde işi üretir) → yoksa önce o iş. Kombin ağı:
`build_dressed(body_dir, out, {}, H, analyses=composite_labels(layers))` → `outfits/<id>/m_<imza>/dressed.glb`,
dokular `tryon_textures(body_dir, out, composite_paths, "tex", masks)`.

### KT6: Ekstralar + cila + testler + README
Önerilen ekstralar (bitince raporda listele): 3B ısı haritası (kip zaten planlı), **beden karşılaştırması**
(koton_4157796 XS/M/XXL — beden hapları arasında geçiş ya da yan yana üç mini görünüm), "Bu beden sana nasıl?"
kartı (`fit.explain`), gardırop renk paleti (`product.colors` toplamı), mezura halkaları, klavye kısayolları
(1/2/3 = Ön/Yan/Arka, M/G/H = kip), boş durumlar. Testler (`web/tests/`): kayıt matematiği (row↔cm tersinirliği,
ayna), `row_runs`, `se_perimeter` (Ramanujan elipsiyle), `solve_shape` hedefi tutturur, sentetik silindir
silüetinden ağ çevresi ≈ hedef, `view_visibility` sentetik hacimde, kilit (al/bırak, bayat, başkasının kilidini
silmez, bekleme zaman aşımı), depo atomikliği, `names.clean_name`, API duman testi (TestClient, `KABIN360_DATA`
geçici klasör, `KABIN360_FAKE_TRYON=1`, `KABIN360_LOCK` geçici yol). Sonra `npm run build`, başsız Chrome ekran
görüntüsü, mevcut takım: `.venv\Scripts\python.exe -m pytest tests -q`. `web/README.md` (Türkçe).

### Bilinen sorunlar / tuzaklar
- (Düzeltildi) `geometry.rasterize` dolgu kesitlerindeki taşma/sıfıra bölme uyarıları `np.errstate` ile
  susturuldu; `-W error::RuntimeWarning` altında u1 kesitleri yeniden kurulup aynı çevreler (91,7/60,1/88,9) alındı.
  `pyflakes web` temiz; tüm `web.backend` modülleri içe aktarılabiliyor.
- `CUDA_VISIBLE_DEVICES=""` Windows'ta etkisiz; **"-1"** kullan (`cli.py` varsayılanı bu).
- Uyum analizinde motor içe aktarımı ~26 sn: ürün başına alt süreç açma, toplu çalıştır.
- `app` modülünü içe aktarmak Gradio arayüzünü kurar ve `VTONEngine()` modelleri yükler → yalnız deneme işçisinde.
- Yan fotoğraf yönü profile göre değişir: Yan düğmesinin azimutu her zaman `scene.side_camera`'dan okunmalı.
- `catalog.index()` ilk çağrıda boş döner ve arka planda kurar (6078 dosya); arayüz "katalog hazırlanıyor" göstermeli.
- Kullanıcı 2 için manken henüz üretilmedi (fotoğraflar kopyalandı): `cli mannequin --profile u2`.
- Diğer agent `out/kabin_test`'i yeniden üretebilir; tohum dosyaları `out/web_data/tryons/`'a kopyalandığı için
  etkilenmeyiz (yeniden tohumlamak için `db.json`'u silip `cli seed`).

---

## 6. Çalıştırma ve test komutları

```powershell
# (PowerShell, depo kökünde)
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"

& $py -m web.backend.cli seed                                   # örnek veri (bir kez; db.json varsa atlar)
& $py -m web.backend.cli mannequin --profile u1 --update-store  # Kullanıcı 1 mankeni (~40 sn, CPU + Blender)
& $py -m web.backend.cli mannequin --profile u2 --update-store  # Kullanıcı 2 (henüz çalıştırılmadı)
& $py -m web.backend.cli dressed --tryon 3517702_u1_M --update-store   # giydirilmiş gövde (DENENMEDİ)
& $py -m web.backend.cli dressed-all --profile u1 --update-store       # tüm denemeler (DENENMEDİ)

# Planlanan (henüz yok): tek komutla sunucu + derlenmiş ön yüz → http://127.0.0.1:8000
# & $py -m web.server
# cd web\frontend; npm install; npm run build        # geliştirme: npm run dev (/api → :8000)
# & $py -m pytest web\tests -q ; & $py -m pytest tests -q
```

**Blender izleme komutu** (ilk gerçek u1 mankeni; "main"e gönderildi — GUI'yi agent açmaz, kullanıcı çalıştırır):
```
"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --factory-startup -P "<depo>\web\backend\blender\remesh_glb.py" -- --in "<depo>\out\web_data\mannequins\u1\21809416c4c0\body_raw.glb" --show --blend "<depo>\out\web_data\mannequins\u1\21809416c4c0\body_izleme.blend"
```
Manken yeniden üretilirse klasör adı (imza) değişir: `out\web_data\mannequins\u1\<imza>\body_raw.glb`.
Komutu koddan almak için: `web.backend.mannequin.blender_runner.show_command(exe, raw_glb, blend_out)`.

Geliştirme önizlemesi (isteğe bağlı): proje dışında, oturum geçici klasöründe nokta bulutu önizleyicisi kullanıldı
(`preview.py`); kalıcı değildir. Gerçek kontrol WebGL görüntüleyicide yapılmalı.

---

## 7. Durum notları (kilometre taşı günlüğü)

- **2026-12-02 — KT1 (arka uç yarısı) + KT2 (manken arka ucu):** veri katmanı, tohum, kilit, uyum adaptörü,
  manken hattı (Python + Blender 5.3), `--show` izleme kipi, `.blend` kaydı tamam. u1 mankeni üretildi
  (Blender, 123.412 üçgen, ölçüler ±0,3 cm). Kalan: §5. Model değişikliği nedeniyle iş bu noktada devredildi.

- **2026-12-05 — KT1 (FastAPI + iskelet), KT2 (3B görüntüleyici), KT3 (Profil), KT5 (Gardırop/İstek/Kombin/Günlük), KT6 (test + README):**
  `jobs.py`, `api.py`, `app.py`, `web/server.py`; ön yüz Vite+React+TS (sürümler sabit: vite 5.4.21, react 19.1.10,
  three 0.178.0, fiber 9.8.2, drei 10.7.9); `python -m web.server` derlenmiş ön yüzü sunar. Ekran görüntüleri
  `out/web_data/screens/`. Görüntüleyici: özel gölgelendirici (ön/yan/arka doku karışımı), dönen platform.
  **Dirsek kopukluğu düzeltildi:** kök neden ağdaki kol kesitiydi — yan fotoğrafta kol sarkarken dirsekten sonra öne
  gelir ve ayrı koşular oluşur; eski kod koşuların birleşimini alıp kolu gövde ortasına atıyordu
  (`geometry._track_arm_depth`: koşular omuzdan aşağı izlenir, enterpole + yumuşatma). Ayrıca `segment.repair_arms`
  (iskelet kapsülüyle kayıp kol pikselleri). Arka görünüşte kalça/bacak kenarında doku saçakları (bleed_fill) var.
  `workers/tryon.py` ve `workers/fetch.py` yazıldı: **sahte koşucu** testlendi; gerçek motor/ağ yolu ve HD
  **denenmedi** (duman testi yapılmadı). Kullanıcı 2'nin yan fotoğrafı yakın çekim: manken ölçüleri mezuradan
  sapıyor (göğüs 131 / hedef 100), Profil ekranı uyarı gösterir. Giydirilmiş gövde işleri açılışta kuyruğa girer.
  Testler: `pytest web/tests -q` (15).
- **2026-12-05 (inceleme düzeltmeleri):** dokular artık BGRA WebP (`tex_*.webp`, `heat_*.webp`); alfa = geçerli piksel
  (kenar 7 px aşındırılmış + yumuşatılmış), gölgelendirici ağırlığı alfa⁴; boşluk doldurma bandı 600 px (duvar sızmaz).
  `segment.texture_mask`: yan görünüşte dirsek altı kol, arka görünüşte gövdeye binen el pikselleri dokudan çıkar.
  Baş bölgesinde ön/arka ağırlığı ×600 (yüz bulanıklığı). "Neden bu beden?" (`fit._why`): önerilen beden payı, mankendeki
  pay (ürün göğsü − manken göğsü) ve mankenle aynı bolluğu veren beden cm olarak yazılır. Bilinen: dirsek altı kol
  arkadan/yandan düz ten rengi akıntısı gibi görünür; yan profilde yüz detayı yok.
- **2026-12-05 (ara açı davranışı):** Fotoğraf dokusu yalnız tam Ön/Yan/Arka'da görünür (ortografik kamera, dokularla piksel hizalı).
  Sürükleme/otomatik dönme/geçişte doku hızla söner, mat bej mankene döner (başsız, özelliksiz); bırakınca en yakın görünüme
  ~300 ms'de oturur ve doku geri gelir (`Viewer.tsx` Rig + `photo` uniform). Isı haritası kipi de aynı kurala uyar (ara açıda
  nötr gövde; ısı renkleri o sırada gösterilmez). Ağ: kol–gövde ayrı parça idi (3 bileşen) → omuz köprüsü (`geometry.build_sections`)
  ile tek bileşen. Dirsek altı kol dokusu ön fotoğraftan doldurulur (`textures.fill_arms`).


- Şablon manken (MPFB 2, CC0 varlıklar; araçlar out/tools/mpfb, depo dışı): template_mannequin.py → template.glb/.json/.blend;
  Viewer ara açıda silüet gövdesini gizleyip şablonu gösterir (çapraz geçiş), halkalar şablonda; omuz kanatları: omuz
  kuşağında yan doku ağırlığı kısıldı + silüet dışı köprü atılır; "≈ yaklaşık" etiketi (fit.normalize_rows → source=yaklasik).

## 2026-12-06 Görünüm / 3B Uyum sekmeleri
Tamamlandı: iki sekmeli Kabin, Photo2D, Fit3D beden kabuğu (etkin pay + ısı skalası), "Giydirilmiş" 3B kipi bayrakla kapalı (`KABIN360_SILHOUETTE`). Açık: kol/uyluk/paça tablo verisi yok (kabuk yok), alt giyim bel bandı ısı haritasından farklı olabilir.

## 2026-12-06 (gece) fit_zones bağlantısı
3B Uyum + sağ panel + gardırop rozeti `vton.fit_zones.compute_fit_zones`'tan (`fit.zones_for`, `/api/products/<id>` → `zones`). Kabuk: yarıçap max(0,etkin_pay)/2π, renk renk_hex, halkalar arası yumuşak geçiş, kemer hizası bel halkası, etek/elbise A-kesim konisi (tablo "Önden uzunluk" + kalıp), kol boyu tablodan ("veri yok" yoksa), pantolonda tablo dışı bacak gri. Görünüm sekmesi 10 sn'de yeni sonuç yoklar. Not: eski `by_size` analizi yalnız "Neden bu beden?" metni için kalıyor.
