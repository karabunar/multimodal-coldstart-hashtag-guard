# Guard katmanı: önceden yazılan protokolden sapmalar

Bu dosya, tasarımdan ve planlanan protokolden yapılan
her sapmayı kaydeder. Tek seferlik doğrulama (`scripts/confirm_guard.py`) bir kod hatası yüzünden yeniden ya da
`--resume` ile sürdürülerek çalıştırılırsa, nedeni de buraya yazılır.

## 1. drop_all_tags ve blocklist'te boş kalan başlık guard'ın fallback'ini alır

- **Tarih:** 2026-12-03.
- **Onay:** proje sahibi onayladı (seçenek B).
- **Zamanlama:** parametreler dondurulduktan sonra (`configs/guard_frozen.yaml`, commit `cc2b9bc`), herhangi bir
  doğrulama (split 1 ve 2) veya cold-test değerlendirmesinden önce. Karar yalnız split 0 cold-val tanılamasına dayanır.
- **Ne değişti:** `crossmodal_guard/variants.py`. drop_all_tags veya blocklist bir başlıktan geriye hiç metin
  bırakmadığında (gövde boş ve tüm etiketler silinmiş) öğe artık "metin yok" sayılmaz. Guard'ın boş başlık için
  uyguladığı fallback'i alır (4. adım; `Guard.fall_back`, dondurulmuş parametrelerle: `repair`, k = 10,
  yani görsel olarak en yakın 10 warm öğenin ortalama metni). Görseli olmayan öğe önceki gibi metinsiz kalır.
  Başka hiçbir varyant, parametre veya ızgara değişmedi. `guard_tags_only` tanımı gereği fallback'siz bir ablasyondur
  (yalnız 1-3. adımlar) ve olduğu gibi kaldı. drop_text koşulu da değişmedi (orada katman kapalıdır).
- **Neden:** split 0 cold-val'de R1 (kapılı füzyon) metni olmayan adayları aşırı öne çıkarıyor. drop_all_tags altında
  adayların %3.6'sı metinsiz kalıyor ve 3 eğitim seed'inde top-20 yerlerinin %23-32'sini alıyordu. Model eğitimde eksik
  metin görmedi. Metin kapı ağırlığı 0 olunca kalan yalnız-görsel embedding listelerin başına çıkıyor. Bu durum
  drop_all_tags'i, etiket seçimiyle ilgisi olmayan bir nedenle zayıflatıyordu. Guard'ın spam_rare'de drop_all_tags'e
  karşı doğrulama farkı (NDCG@20) mevcut kodla +0.0141 idi. Boş kalan başlıklar onarıldığında bu fark yaklaşık +0.0070
  oluyor. Yani farkın yaklaşık yarısı bu yapaylıktan geliyordu.
- **Etkisi:** rakipler güçlenir, yani sapma guard'ın aleyhinedir. Dondurulmuş guard, hard_repair (yeni ve eski ayar)
  ve ayar ızgaraları değişmedi. Guard boş başlıkta zaten bu fallback'i alıyordu. Etkilenen ölçütler: c3 (spam_rare'de
  drop_all_tags rakip) ve c7 (drop_all_tags rakip).
- **blocklist de etkilenir:** en popüler 50 warm etiketi silindiğinde metni kalmayan başlıklar da artık fallback alır
  (split 0 temiz cold-val'de, eğitim seed'i 0, adayların yaklaşık %0.10'u). blocklist c3'te yalnız raporlanır, hiçbir
  ölçütte rakip değildir.
