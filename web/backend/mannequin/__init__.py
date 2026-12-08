"""3B manken: ön/arka/yan fotoğraf silüetlerinden ölçüye oturtulmuş gövde + projeksiyon dokuları.

segment.py       kişi maskesi + iskelet noktaları (projenin tekil SegFormer/MediaPipe modelleri)
registration.py  her görünüşü ortak santimetre çerçevesine taşıyan dönüşüm (boy, iskelet hizaları, yön)
geometry.py      satır başına kesit elipsleri → hacim → marching cubes → GLB (saf numpy/skimage/trimesh)
textures.py      görünüş fotoğraflarını (ve aynı kadrajdaki deneme sonuçlarını) ortografik dokuya çevirir
build.py         profil için gövde, deneme için giydirilmiş gövde üretimi; Blender varsa son işlem onda
"""
