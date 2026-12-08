# CLAUDE.md — VTON 360° Beden, Kalıp ve Kumaş Duyarlı Sanal Giydirme Ekosistemi Rehberi

Bu belge, projeyi devralan yapay zeka asistanının (Claude) gereksiz dosya okumalarıyla token harcamasını önlemek, mimariyi tek seferde kavramasını sağlamak ve mevcut çalışan yapıyı bozmadan geliştirmeye devam etmesi için hazırlanmıştır.

---

## 1. Biz Ne Yapıyoruz? (Proje Özeti)

Standart sanal giydirme (Virtual Try-On / VTON) sistemleri kıyafeti kullanıcının beden ölçülerinden bağımsız olarak vücuda "tam oturacak şekilde" sündürür. **Bu projenin temel farkı; antropometrik ölçülere, seçilen bedene (XS–XXL), kıyafet kalıbına (Oversize, Regular, Slim Fit, Skinny/Bodycon) ve kumaş esnekliğine (%0 Dokuma – %10+ Likra) duyarlı, 360° (Ön, Arka, Yan) çalışan hibrit bir Sanal Kabin ve Biyomekanik Konfor/Isı Haritası sistemi olmasıdır.**

Sistem 6 ana katmandan oluşur:
1. **Otonom E-Ticaret Kazıma (`vton/scraper/`)**: Trendyol ürün linkinden ürün görsellerini (Ön, Arka, Yan, Düz Zemin/Flat-lay), açıklamadaki manken ölçülerini (Ground Truth) ve beden tablosunu çeker.
2. **Biyometrik Kamera Kalibrasyonu (`vton/calibration.py` & `vton/nodes/body_mesh.py`)**: MediaPipe Pose ve 3B Yaw/Pitch açı düzeltmeli kafatası biyometrisi (göz bebekleri arası mesafe IPD ve yüz boyu) ile fotoğraftaki `cm / piksel` ölçeğini çıkarır.
3. **ANSUR II 3B → 2B Antropometrik Dönüşüm (`vton/models/ansur.py`)**: Kullanıcının 3B çevre ölçülerini (Göğüs, Bel, Basen - cm) ABD Ordusu ANSUR II derinlik/genişlik elips oranları ve Ramanujan elips çevre formülüyle 2B ön genişlik ($W_{2D}$) ve yan derinliğe ($D_{2D}$) dönüştürür.
4. **Kategori Yönlendirici ve Anatomik TPS + Agnostik Maskeleme (`vton/category_router.py` & `vton/mask_generator.py`)**:
   - Üst giyim, alt giyim (pantolon/etek) ve tam boy (elbise) kategorilerini yönlendirir.
   - Thin-Plate Spline (TPS) ve silindirik derinlik gölgelendirmesiyle kıyafeti beden/kalıp ölçeğine uygun olarak vücuda giydirir (`build_diffusion_inputs`).
   - Saç, el, ön kol, yüz/boyun ve telefon gibi ön plan nesnelerini (Z-index occlusion) korur.
5. **Hibrit Render Motoru (`vton/engine.py` & `vton/inference_api.py`)**:
   - **Hızlı Yerel Mod**: Harici GPU gerektirmeden anatomik TPS, hayalet eski kıyafet temizleme (ghost inpainting) ve 3B gölgelendirme ile anında fotogerçekçi sonuç üretir.
   - **HD AI Difüzyon Modu**: Hugging Face (`yisol/IDM-VTON`) veya Google Colab T4/L4 GPU sunucusuna bağlanarak difüzyon tabanlı render alır. Difüzyonun bozduğu tişört baskılarını/yazılarını `restore_garment_print` ile 1:1 vektörel netlikte geri yükler ve yalnız maske bölgesini orijinal yüksek çözünürlüklü fotoğrafa harmanlar (`_composite_diffusion_into_original`).
6. **Biyomekanik Uyum & Isı Haritası (`vton/nodes/heatmap.py`)**: Giydirilmiş kıyafet silüeti ile kullanıcının gerçek anatomik vücut sınırları arasındaki mesafeyi ve çevre bolluk/darlık farkını ($\Delta W$ + kumaş esneklik toleransı) analiz eder. Dar bölgeleri Kırmızı, tam kalıp bölgeleri Sarı, dökümlü/oversize bölgeleri Yeşil olarak çizer; kullanıcının iç vücut hatlarını kesintisiz mavi anatomik eğrilerle gösterir.

---

## 2. Bu Zamana Kadar Neleri Başardık? (Tamamlanan & Doğrulananlar)

- **%100 Vektörel Görüntü İşleme**: `mask_generator.py`, `inference_api.py` ve `heatmap.py` içerisindeki yavaş Python `for y in range(h)` piksel döngüleri tamamen kaldırıldı; tüm işlemler NumPy/OpenCV matris operasyonlarıyla vektörel hale getirildi.
- **360° (Ön, Arka, Yan) Doğru Yön ve Maske Yönetimi**:
  - Arka duruşta ön yaka/göğüs oyuntularının sırtta delik açması sorunu giderildi (`orientation == "back"`).
  - Yan duruşta (`orientation == "side"`) silindirik perspektif daralması ve Z-ekseni derinlik ölçeklemesi oturtuldu.
- **Doğal Vücut Hatları ve Temiz Yan Profil Isı Haritası (`vton/nodes/heatmap.py`)**:
  - Mavi vücut sınırı çizgileri yapay kutu/poligon yerine SegFormer'dan çıkarılan gerçek anatomik sınırlarla (`real_body_full`, `isClosed=False` açık eğriler) boyun, omuz, kol, bel kavisini doğal takip edecek şekilde düzeltildi.
  - Yan profilde mankenin sırt/kol arkasında (sağ tarafta) oluşan gereksiz yeşil taşmalar temizlendi; bolluk analizi yalnızca ön Z-ekseni göğüs/karın döküm bölgesine odaklandı.
- **Beden (XS–XXL) ve Kalıp (Oversize → Skinny) Dinamik Ölçekleme**:
  - Kullanıcı arayüzden beden veya kalıp değiştirdiğinde, hem sıfırdan üretimde hem de HD Render üzerinde (`VTONEngine._retarget_hd_to_size`: SegFormer kıyafet maskesi + satır bazlı görünür genişlik oranı, baskıyı koruyan %60 çekirdek, pantolonda bacak başına ölçekleme, temiz plaka + renk eşlemeli dolgu) gerçek zamanlı genişlik/boy farkı uygulanıyor.
- **Fiziksel Beden Ölçekleme (doymayan)**: Görünen silüet = vücut × max(1, kıyafet_2B / vücut_2B) (`CategoryRouter.visible_width_ratio`, `extra_metrics['vis_ratio_*']`). Pantolonda uyluk/diz/paça çevreleri `lower_leg_metrics` ile hesaplanır. Eski `clip(...,0.22)` tavanları kaldırıldı.
- **Testler**: `pytest tests -q` (hızlı) ve `VTON_SLOW_TESTS=1 pytest tests -q` (gerçek modellerle entegrasyon).
- **Gradio Web Arayüzü (`app.py`)**:
  - Manken/Kullanıcı çekmecesi (User 1, User 2, Erkek Manken ve Yeni Profil Kaydetme), otomatik URL'den kategori/kalıp/esneklik tespiti, özel kıyafet yükleme desteği ve senkronize varsayılan sonuç galerisi çalışır durumda.

---

## 3. Neyi Hedefliyoruz & Neler İyileştirilebilir? (Geliştirme Alanları)

1. **Alt Giyim (Pantolon / Etek) ve Elbise Kategorilerinde Çok Açılı (Arka/Yan) İnce Ayar**:
   - Üst giyim (tişört vb.) Ön, Arka ve Yan açılarda çok yüksek kalitede çalışıyor.
   - Alt giyimde (`lower_body`) iki bacaklı (bipedal) TPS bükme mevcut ancak yan ve arka duruşlarda paça genişliği, ağ (crotch) hizalaması ve bel kemeri geçişleri farklı pantolon kalıplarında (Mom Jean, Wide Leg, Skinny) daha da kusursuzlaştırılabilir.
2. **Erkek Manken Görsel Setinin Tamamlanması**:
   - `app.py` içinde Erkek Manken profili tanımlı ancak `goruntu/` klasöründe `user_erkek_on.jpg`, `user_erkek_arka.jpg`, `user_erkek_yan.jpg` dosyaları henüz eklenmedi (kullanıcı arayüzden yükleyebiliyor, fakat varsayılan yüksek çözünürlüklü erkek stüdyo fotoğrafları eklenebilir).
3. **Kumaş Fizik Motoru (Drape & Kıvrım Sentezi)**:
   - Yerel TPS modunda (`use_ai_render=False`), bedene göre genişleyen kıyafette (ör. XL veya Oversize seçildiğinde) kumaşın kendi üzerine düşen dikey mikro-kıvrım gölgeleri (procedural fabric folds / normal map) geliştirilerek difüzyonsuz modun gerçekçiliği artırılabilir.
4. **Scraper Dayanıklılığı ve Çoklu Platform Desteği**:
   - Şu an Trendyol kazıyıcı (`vton/scraper/trendyol.py`) aktif. Zara, H&M, Mavi gibi diğer e-ticaret siteleri için esnek adaptörler veya beden tablosu parser'ları genişletilebilir.
5. **Birim Testleri ve Nicel Metrik Raporlayıcı (SSIM / FID / MAE)**:
   - **Var:** `evaluate_benchmark.py` + `vton/evaluation.py` (DeFacto ground truth'una karşı vücut ölçeği MAE/RMSE/±%5, kalıp bolluğu kalıntısı, ısı haritası öz-tutarlılığı). Eksik: görüntü kalitesi metrikleri (SSIM/FID).

---

## 3b. Güncel Durum ve Analiz Kaydı (son güncelleme: 2026-11-19)

> Projeyi baştan analiz ETMEYİN. Tam mühendislik analizi, üç ana şikayetin (beden farkı yok / ısı haritası yanlış / alt giyim bozuk) kök nedenleri, ölçülmüş sonuçlar, lisans uyarıları ve ticari yol haritası **[`docs/ANALIZ_VE_YOL_HARITASI.md`](docs/ANALIZ_VE_YOL_HARITASI.md)** içindedir. Önce onu okuyun.

- **Çözüldü (2026-11-19):** fiziksel doymayan beden ölçekleme (yerel + HD `_retarget_hd_to_size`), gerçek vücut tabanlı ısı haritası, alt giyim bacak metrikleri, "standart"→slim sınıflama hatası (`"dar kal"` kontrolü).
- **Çözüldü (2026-11-19, ikinci tur):** Manken Bedeni + Beden Farkı kıyafet ölçüsü (±%5 isabet %28,8 → %53,6; hedef %80, bkz. doküman §8.2), cepteki el deliği, bol bel/düşme görselleştirmesi, ısı haritası kesit paneli, ürüne özgü beden önerisi, scraper sonsuz kaydırma/atlama/`--all`, sade ölçü özeti arayüzü.
- **Açık işler (öncelik sırası):** (0) veri setini büyütüp `③ Modelleri Eğit` (hedef %80); (1) `inference_api.py` 768×1024 en-boy bozulması; (2) alt giyim/elbise için ticari lisanslı HD model (IDM-VTON CC BY-NC-SA + yalnız üst giyim); (3) `mask_generator.py` ~2112 sütun döngüsü + dosyayı bölme; (4) benchmark sonuçlarına göre `get_fit_ease_spec` bolluklarını ayarlama (`out/benchmark/fit_offset_suggestions.csv`).
- **Hızlı doğrulama:** `pytest tests -q` ve `python scripts/size_sweep.py --preset upper|lower --user u1|u2` (çıktı `out/size_sweep/`, git dışı).
- **HD görsel doğrulama (Kaggle açıkken):** `python scripts/kabin_test.py --server <gradio.live> <ürün_id ...>` — veri setindeki ürünü uygulamanın gerçek akışıyla (ön/arka/yan) giydirir; `out/kabin_test/<id>_u1_M.jpg` + ara dosyalar `<id>_u1_M_files/` (`*_cmask.png` CatVTON maskesi, `*_dclean.jpg` modele giden kişi görseli). Ürün başına ~9 dk.
- **Dikkat:** Kalıp metni kontrollerinde asla yalın `"dar"` aramayın ("stan**dar**t" eşleşir).
- **2026-12 eklemeleri:**
  - **Web uygulaması Kabin360 (`web/`):** FastAPI + React/three.js. Çalıştırma: `python -m web.server` → http://127.0.0.1:8000. Veri `out/web_data/` (git dışı). Ayrıntı, kararlar ve kalan işler için önce `web/PROGRESS.md`'yi, sonra `web/README.md`'yi okuyun. 3B manken için Blender 5.3 gerekir (`C:\Program Files\Blender Foundation\Blender 5.3\`); bulunamazsa Python yedek yolu çalışır.
  - **Paylaşılan klasör kilidi:** `goruntu/` aynı anda tek işe açıktır. `kabin_test.py` ve web deneme işi `out/goruntu.lock` alır (O_EXCL, 30 dk sonra bayat sayılır). `goruntu/`'ya yazan yeni betikler `goruntu_lock` kullanmalıdır.
  - **HD test takibi:** ürün ürün durum `out/kabin_test/RAPOR.md`'de, sunum seçkisi `scripts/build_sunum.py` → `out/sunum/`. CatVTON maskenin içindeki kişi görselini kullanır: düz dolgu kutuları kıyafet gibi çizilir (ten → kemer, gri → atlet). Bu yüzden üstte ten, altta ürün rengi dolgu kullanılır.
  - **Kaggle hata kodları:** trycloudflare 530 = oturum öldü. Yerel `getaddrinfo` hatası = kullanıcının interneti koptu (`with_net_retry`).
- Değişiklik öncesi dosya yedekleri: `out/backup_pre_2026-11-19/` (git dışı).

---

## 3c. Skill'ler ve Koruma Kancaları

| Durum | Skill |
| :--- | :--- |
| Beden/kalıp/maske/ısı haritası kodu değişti; görsel uyum şikayeti | `vton-beden-testi` (proje skill'i, `.claude/skills/`) |
| Hata, test kırılması, beklenmeyen görüntü | `systematic-debugging` |
| Yeni fizik/ölçekleme kuralı | `tdd` (önce `tests/test_fit_physics.py`'ye kırmızı test) |
| "Bitti/düzeldi" demeden, commit öncesi | `verification-before-completion` |
| `mask_generator.py` bölme, modül arayüzü | `codebase-design` |
| Model/lisans/makale araştırması | `research` / `anthropic-skills:deep-research` |
| TÜBİTAK/tez `.docx` | `anthropic-skills:docx` |

- **Git koruması** (`.claude/settings.json` → `.claude/hooks/block_dangerous_git.py`): force push, `reset --hard`, `clean -f`, `branch -D`, `checkout .`/`restore .`, geçmiş yeniden yazma engellenir. Normal `git push` serbest.
- **Pre-commit** (`.githooks/pre-commit`, `git config core.hooksPath .githooks` ile etkin; yeni klonda bu komutu tekrar çalıştırın): kişisel veri (`user2_*.png`, `.docx`, `.env`) commit'ini engeller, pyflakes gerçek hatalar, hızlı pytest (~45 sn).
- Depo **herkese açık**: kişisel fotoğraf/belge eklemeden önce kullanıcıya sorun.

---

## 4. Dosya Haritası: Hangi Dosyalar Sürekli İşlenmeli, Hangilerine Bir Kez Bakmak Yeterli?

> **ÖNEMLİ TOKEN KURALI**: Tüm projeyi her seferinde baştan sona okumayın. Aşağıdaki sınıflandırmaya göre yalnızca ilgili modülü okuyun.

### 🔥 A. Sürekli İşlenen / Aktif Geliştirme Dosyaları (Core Active Files)
Görüntü kalitesi, giydirme fiziği, maskeleme, ısı haritası veya arayüz değişikliklerinde **doğrudan bu dosyalar üzerinde çalışılır**:

| Dosya | Rolü ve Ne Zaman Düzenleneceği |
| :--- | :--- |
| [`vton/engine.py`](vton/engine.py) | **Ana Orkestratör (`VTONEngine`)**. Beden/kalıp/esneklik hesapları, `resize_garment_for_user`, HD render önbellek/bükme (`_apply_size_fit_warp_to_hd`) ve boru hattı akışı buradadır. |
| [`vton/mask_generator.py`](vton/mask_generator.py) | **TPS Bükme ve Anatomik Maske Motoru (`AnatomicalMaskGenerator`)**. En büyük dosyadır (~168 KB). Tamamını okumak yerine fonksiyon bazlı (`prewarp_garment_tps`, `generate_category_agnostic_mask`, `build_diffusion_inputs`, `extract_anatomical_z_masks`) arama yaparak okuyun. |
| [`vton/nodes/heatmap.py`](vton/nodes/heatmap.py) | **Node-03: Isı Haritası (`FitHeatmapNode`)**. Gerçek vücut silüeti (orijinal fotoğraf SegFormer + ANSUR kırpma, bedenden bağımsız), bölgesel bolluk profili (cm), sürekli kırmızı→sarı→yeşil skala, taralı hava boşluğu, Türkçe etiketler (PIL) ve beden önerisi (`CategoryRouter.recommend_size`). |
| [`vton/inference_api.py`](vton/inference_api.py) | **IDM-VTON İstemcisi ve Post-Processing**. Colab/HF API çağrısı (`render_with_idm_vton`), 768x1024 ön ölçekleme ve vektörel baskı/logo restorasyonu (`restore_garment_print`) buradadır. |
| [`vton/category_router.py`](vton/category_router.py) | **Kategori Yönlendirici ve Tekil Model Kayıt Defteri (`CategoryRouter`, `GlobalModelRegistry`)**. Üst/alt/elbise landmark hedefleri ve `AsymmetricScaleSpec` ölçek kuralları buradadır. |
| [`app.py`](app.py) | **Gradio Web Arayüzü**. Kullanıcı profilleri, URL'den otomatik kategori algılama, `islem_baslat` döngüsü ve galeriler buradadır. |

---

### 🔒 B. Kararlı Altyapı Dosyaları (Bir Kez Bakıp Geçilecek / Dokunulmayacak Dosyalar)
Bu dosyalar görevini eksiksiz yapmaktadır. **Özel bir hata veya yeni bir özellik doğrudan bu modülü ilgilendirmiyorsa bu dosyaları tekrar tekrar okumayın**:

| Dosya | Neden Tekrar Okunmasına Gerek Yok? |
| :--- | :--- |
| [`vton/__init__.py`](vton/__init__.py) | Yalnızca `lazy import` dışa aktarımlarını tutar. |
| [`vton/paths.py`](vton/paths.py) | `PROJECT_ROOT`, `GORUNTU_DIR` ve `goruntu("dosya.jpg")` yol çözücüsüdür. Tamamen sabittir. |
| [`vton/models/ansur.py`](vton/models/ansur.py) | `Ansur3DTo2DConverter`: Ramanujan elips formülüyle 3B çevreyi 2B genişlik/derinliğe çevirir (`circumference_to_width`, `circumference_to_depth`). Matematiksel olarak sabittir. |
| [`vton/nodes/body_mesh.py`](vton/nodes/body_mesh.py) | `BodyMeshNode`: MediaPipe Pose ile 3B vücut tensörü, duruş yönü (`Ön`, `Arka`, `Yan`) ve omuz/kalça piksel genişliğini çıkarır. Kararlıdır. |
| [`vton/nodes/segmentation.py`](vton/nodes/segmentation.py) | `SegFormerNode`: Kıyafet fotoğrafından hedef kategoriyi (üst/alt/elbise) ayıklar ve RGBA olarak kırpar. Kararlıdır. |
| [`vton/calibration.py`](vton/calibration.py) | Kafatası biyometrisi (IPD + yüz uzunluğu) ve RandomForest derinlik kalibrasyonu yardımcısıdır. Kararlıdır. |
| [`vton/extractor.py`](vton/extractor.py) & [`vton/renderer.py`](vton/renderer.py) | Hafif yardımcı sarmalayıcılardır (asıl iş `segmentation.py` ve `inference_api.py` içindedir). |
| [`vton/scraper/trendyol.py`](vton/scraper/trendyol.py), [`vton/scraper/pipeline.py`](vton/scraper/pipeline.py), [`vton/scraper/calibration.py`](vton/scraper/calibration.py) | Trendyol / Trendyol Milla kazıma hattı (DeFacto düzeni): önce düz HTTP + SEO ld+json (ad, görseller, Kalıp, Model Boyu/Bedeni, cinsiyet; ~0,3 sn), manken ölçüsü yoksa görünmez (headless) Chrome açıklamayı en fazla 10 sn bekler; görünür pencere açılmaz (`VTON_VISIBLE=1` ile açılır). Görseller CDN'den paralel iner. Trendyol beden tablosu çoğunlukla görseldir (`sizeChartUrl`). Yalnızca scraper ile ilgili bir talep olduğunda incelenmelidir. |
| [`vton/scraper/defacto.py`](vton/scraper/defacto.py), [`vton/scraper/view_classifier.py`](vton/scraper/view_classifier.py) | DeFacto kazıyıcı (`window.VIEWED_PRODUCT`: manken ölçüsü, beden başına düz ürün ölçüsü, kalıp, elastan) → `dataset/defacto/<id>/` (git dışı, kişisel veri). Akamai engellerse durur, aşmaya çalışmaz. Sanal Kabin'de `defacto_otonom_boru_hatti` (app `linkten_veri_cek` siteye göre yönlendirir). Görsel yön sınıflandırıcı: MediaPipe + kenar σ<15 flat-lay. |
| [`vton/scraper/koton.py`](vton/scraper/koton.py) | Koton kazıyıcı (2026-11-27'den beri tarayıcı kimliğimiz 403 — kimlik değiştirerek **aşılmaz**; panel `--limit 30 --wait-on-block`: 6–10 sn/sayfa, engelde 30 dk→4 sa bekleyip aynı kimlikle dener) (düz HTTP, tarayıcısız): `product-size-chart-info__table` beden başına düz ölçü + "Model Bilgileri" (~yarısında) + gerçek düz zemin ön/arka görseli → **aynı** veri setine `dataset/defacto/koton_<no>/`, ölçü adları DeFacto sözlüğüne çevrilir (Boy→Önden uzunluk); benchmark/eğitim ayrıca değişiklik istemez. `python -m vton.scraper.koton --all`. 403/429'da durur. |
| [`vton/evaluation.py`](vton/evaluation.py), [`evaluate_benchmark.py`](evaluate_benchmark.py) | Yalnız CPU benchmark: kör IPD kalibrasyonu → SegFormer silüet → ANSUR tersi vs manken ölçüsü; `compute_size_chart_comparison` vs ürün ölçü tablosu; `FitHeatmapNode._zones` öz-tutarlılık. Çıktı `out/benchmark/`. |
| [`vton/garment_dims.py`](vton/garment_dims.py) | **Kıyafet ölçü kaynağı** (`CategoryRouter.garment_dims_resolver`): ürün ölçü tablosu (DeFacto, seçilen bedenin gerçek düz ölçüsü ×2) → ML düzeltme → fizik. `engine.run(product_record=..., use_ml_correction=...)` her çalıştırmada kurar; `None` iken saf fizik (benchmark bu modda ölçer). Rapor satırı: *Kıyafet Ölçü Kaynağı*. |
| [`vton/anchor_grade.py`](vton/anchor_grade.py), [`vton/photo_measure.py`](vton/photo_measure.py), [`vton/photo_features.py`](vton/photo_features.py), [`vton/learning_pipeline.py`](vton/learning_pipeline.py) | **Manken Bedeni + Beden Farkı** (ana tahmin, `out/models/anchor_grade.joblib`), fotoğraftan kıyafet ölçümü + kalite puanı (yamuk/katlanmış → ölçü yok), ürün başına `photo_measure.json` önbelleği, tek çağrı eğitim `train_all` → `out/benchmark/methods.json`. Kaynak sırası (`garment_dims.py`): tablo → Manken Bedeni + Beden Farkı → ML → fizik. |
| [`vton/fit_effects.py`](vton/fit_effects.py), [`vton/ui_fit_summary.py`](vton/ui_fit_summary.py) | Bol bel efekti + düşer/kayar/kapanmaz kararı (motor `_apply_fit_effects`); Sanal Kabin ölçü özeti tablosu. |
| [`vton/fit_learning.py`](vton/fit_learning.py), [`vton/ui_benchmark.py`](vton/ui_benchmark.py) | ML düzeltme modeli (fizik tahmini + öğrenilmiş kalıntı; ürün bazlı GroupKFold CV) ve Gradio *Doğruluk & Öğrenme* sekmesi. Model: `out/models/garment_correction.joblib` (yoksa motor fiziğe düşer). |
| [`vton/hd_mask.py`](vton/hd_mask.py) | **CatVTON maskesi** (Kaggle URL'si varsa tek HD yolu, Hugging Face'e gidilmez). CatVTON maskenin içini tamamen doldurur → silüeti maske belirler. Üst giyim: kullanıcının eski kıyafeti + üst kol + vücuda yakın beden silüeti; elbise/etek: ürünün satır genişlik profili (A-kesim) vücuda taşınır (`transfer_silhouette`). Yüz yalnız boyun üstünde korunur (SegFormer gövde derisini de 11 etiketler). Pantolon/şort (iki bacak), tulum (üst + bacaklar). **Boy:** ürün tablosu "Önden uzunluk" (elbise yakadan, etek belden; pantolon/tulumda tutarsız → kullanılmaz) → mankenli ölçüm fotoğrafının kalça–diz oranı (`hem_y_from_anchors`, app `temp_garment_length_anchors.json`) → yerel tahmin; bilekte sınırlanır. **Kol:** tablo "Kol uzunluğu" ≥40 cm → mankenli fotoğraf (`segmentation.sleeve_class`) → ad (`resolve_sleeve`). Kişi görseli: eski kıyafet pikselleri temiz görüntüden, gerisi orijinal (`catvton_person`; tulumda bacaklar silinmez). Boy tablodan **kullanıcı boyuna oranla** (`HPS_TO_ANKLE`, fotoğrafın cm/px tahmini arkada yanlış). Geniş paça: ad anahtar kelimesi → `flare_legs` (iç kenar sabit). Uzun kolda silüet kol dışına taşmaz, küçük kol–gövde boşlukları oyulmaz. Ürün adlarında `tr_lower` ("İ"). Motor: `engine._catvton()`. Kaggle tüneli: gradio.live çökerse defterin son hücresi Cloudflare (`trycloudflare.com`, `--protocol http2`, `start_new_session`) açar. |
| [`colab/kaggle/`](colab/kaggle/), [`vton/mvvton_client.py`](vton/mvvton_client.py), [`scripts/compare_hd_models.py`](scripts/compare_hd_models.py) | **Ücretsiz HD sunucu (Kaggle T4)**: CatVTON (`/catvton_tryon`) + MV-VTON (`/mvvton_tryon`, yan/arka, ön+arka ürün fotoğrafı). MV-VTON eski bağımlılıklarla ayrı süreçte (`mvvton_worker.py`; PL/taming/clip taklit modül, yamalar `mvvton_setup.py`). Defter tek kaynaktan üretilir: `python colab/kaggle/build_notebook.py` → `colab/kaggle_vton_server.ipynb` (defteri elle düzenlemeyin). Askı fotoğrafında iskelet kıyafet şeklinden türetilir. Motor henüz MV-VTON'a yönlendirmez; önce karşılaştırma. |

---

### 📁 C. Veri, Doküman ve Görsel Klasörleri (Okunmaması Gerekenler)
- **`goruntu/`**: Yalnızca aktif manken fotoğraflarını (`user_{on,arka,yan}.jpg`, `user2_{on,arka,yan}.png`), kazınan ürün görsellerini (`on.jpg`, `arka.jpg`, `yan.jpg`, `olcu_ref.jpg`), ayıklanan kıyafet PNG'lerini ve Gradio varsayılan sonuçlarını (`temp_result_*`, `hf_master_u1_*`) barındırır.
- **`dataset/ansur/`**: Ham ANSUR II CSV veri setidir. Asla doğrudan okunmamalıdır.
- **`VTON_Chrome_Profil/`**: Selenium tarayıcı önbelleğidir. Asla taranmamalıdır.
- **`generate_tubitak_docx.py`, `*.docx`**: Akademik tez ve TÜBİTAK 2209-A başvuru belgeleridir. Kod geliştirmesiyle ilgisi yoktur.

---

## 5. Kritik Mühendislik Kuralları

1. **Modeller Tekil (Singleton) Yüklenmeli**: SegFormer ve MediaPipe modellerini asla fonksiyon içinde tekrar yüklemeyin; her zaman `from vton.category_router import get_global_models` üzerinden `get_global_models()` singleton yapısını kullanın.
2. **Piksel Döngüsü Yasak**: Görüntü işlemede Python `for` döngüsüyle piksel gezmeyin; `np.where`, `cv2.remap`, `cv2.distanceTransform`, `cv2.morphologyEx` ve yayınlama (broadcasting) kullanın.
3. **Gradio 6 tuzağı**: Ana `gr.Tabs` sekmesinin içine iç içe `gr.Tabs` veya veri yüklü `gr.Dataframe`/`gr.ScatterPlot` koymayın — sekme açılınca tarayıcı kilitleniyor (2026-11-19'da yeniden üretildi). Tablo için `gr.HTML`, grafik için `gr.Plot` (matplotlib), alt bölüm için `gr.Accordion` kullanın. Tema/CSS `demo.launch(theme=..., css=...)` ile verilir.
4. **Dosya Yolları**: Göreli `"goruntu/..."` yerine her zaman `from vton.paths import goruntu` fonksiyonunu kullanın. Dosya adlarında Türkçe karakter (`Ö`, `ş`, `ı` vb.) kullanmayın (Windows OpenCV `cv2.imread` uyumluluğu için yalnızca `on`, `arka`, `yan` anahtarlarını kullanın).
