# Guard katmanı: doğrulama sonuçları

`results/` git dışında olduğu için bu dosya sonuçların kalıcı kaydıdır. Hüküm dosyası
`results/guard/confirm/verdict.json` değiştirilmeden `docs/results/guard_verdict.json` olarak kopyalandı. Tablolardaki
sayılar `results/guard/confirm/` altındaki `verdict.json`, `metrics.csv`, `visibility.csv`, `detection.csv`,
`profile.csv` ve `docs/labels/result_round1.json`, `docs/labels/result.json` dosyalarından alındı. 6. bölüm bunun
dışındadır (post hoc).

**Protokol.** Önceden kayıtlı, tek seferlik doğrulama: split 1 ve 2'nin cold-test öğeleri (split başına 1.922 öğe;
25.648 ve 25.083 kullanıcı), 3 eğitim seed'i (0, 1, 2), 10 epoch, 1000 bootstrap örneği. Dondurulmuş parametreler
(`configs/guard_frozen.yaml`): guard `tag_pct` 30, `title_pct` 40, fallback `repair`, k 10; hard_repair `pct` 1, k 5.
Kod commit'i `f041788`, çalışma 2026-12-03 16:19-18:09, tek deneme, yeniden başlatma yok. Protokolden
tek sapma, test çalışmasından önce: drop_all_tags ve blocklist'in boş bıraktığı başlıklar metinsiz kalmak yerine
guard'ın fallback'ini alır; bu, rakipleri güçlendirir. Gecikme (`profile.csv`; `Guard.check`, metin önbelleği olmadan, 50 öğe, 3 tekrar): öğe
başına 3.8 ms (GPU), 10.2 ms (CPU). "Yener" = kullanıcı başına farkın eşleştirilmiş bootstrap %95 aralığının alt ucu 0'ın
üstünde (C1'de no_guard ortalamasının −%2'sinin üstünde). Bir ölçüt yalnız iki split'te de geçerse karşılanmış sayılır.

## 1. Hüküm

| Ölçüt | İçerik | Split 1 | Split 2 | Birleşik |
|---|---|---|---|---|
| C1 | Temiz veri: NDCG@20 no_guard'a göre en çok %2 kaybeder | hayır | hayır | **hayır** |
| C2 | Popüler hashtag spam'i: hard_repair, random_tags ve shuffled'ı yener | evet | hayır | **hayır** |
| C3 | Nadir hashtag spam'i: hard_repair, drop_all_tags, random_tags ve shuffled'ı yener | hayır | hayır | **hayır** |
| C4 | clickbait ve random_swap: no_guard'ı yener | evet | evet | **evet** |
| C5 | Maruziyeti artıran saldırılar: saldırılan öğelerin top-20 payı no_guard'dakinden küçük (ρ = 0.1) | evet | evet | **evet** |
| C6 | R2 (içerik kNN): dört bozulmanın hepsinde no_guard'ı yener | hayır | hayır | **hayır** |
| C7 | Temiz ve bozuk koşulların ortalaması: frames-only modeli ve drop_all_tags'i yener | evet | hayır | **hayır** |

Geçmeyen karşılaştırmalar (NDCG@20, kullanıcı başına ortalama fark [%95 aralık]; C6 dışında hepsi R1):

- C1, guard − no_guard, temiz: split 1 −0.0071 [−0.0084, −0.0058] (−%10.5), split 2 −0.0100 [−0.0112, −0.0089]
  (−%14.3). Eşik iki split'te de −0.0014.
- C2, split 2, spam_popular: hard_repair'e karşı −0.0025 [−0.0038, −0.0013], random_tags'e karşı +0.0003 [−0.0007,
  +0.0014], shuffled'a karşı −0.0011 [−0.0022, +0.0000].
- C3, spam_rare, hard_repair'e karşı: split 1 +0.0003 [−0.0008, +0.0013], split 2 −0.0018 [−0.0029, −0.0007]. Split
  2'de ayrıca shuffled'a karşı −0.0026 [−0.0037, −0.0014], random_tags'e karşı +0.0008 [−0.0001, +0.0018].
- C6, R2, guard − no_guard: spam_popular −0.0041 [−0.0055, −0.0026] ve −0.0078 [−0.0093, −0.0063]; spam_rare −0.0044
  [−0.0058, −0.0030] ve −0.0111 [−0.0124, −0.0096] (split 1 ve 2). clickbait ve random_swap'ta iki split'te de geçti.
- C7, split 2, frames-only modele karşı: −0.00004 [−0.00156, +0.00141].

Geçenler: C4'te guard − no_guard, clickbait +0.0057 [+0.0046, +0.0068] ve +0.0026 [+0.0015, +0.0037], random_swap
+0.0069 [+0.0057, +0.0081] ve +0.0065 [+0.0052, +0.0078]. C5 için bkz. 3. bölüm.

## 2. R1 NDCG@20 (3 eğitim seed'inin ortalaması; temiz ρ = 0, bozuk koşullar ρ = 0.5)

`blocklist` ve `hard_repair_old` (önceki deneylerin nihai politikası: `pct` 40, k 10) yalnız raporlanır, hiçbir ölçütte
rakip değildir. `frames` metin kullanmayan tek modaliteli modeldir; metin bozulması onu etkilemez.

Split 1:

| Varyant | clean | spam_popular | spam_rare | clickbait | random_swap |
|---|---|---|---|---|---|
| no_guard | 0.0679 | 0.0549 | 0.0569 | 0.0526 | 0.0489 |
| guard | 0.0608 | 0.0584 | 0.0586 | 0.0583 | 0.0557 |
| guard_tags_only | 0.0606 | 0.0547 | 0.0562 | 0.0504 | 0.0461 |
| hard_repair | 0.0683 | 0.0550 | 0.0583 | 0.0529 | 0.0492 |
| hard_repair_old | 0.0610 | 0.0574 | 0.0586 | 0.0581 | 0.0556 |
| drop_all_tags | 0.0530 | 0.0529 | 0.0529 | 0.0461 | 0.0437 |
| blocklist | 0.0651 | 0.0648 | 0.0548 | 0.0513 | 0.0482 |
| random_tags | 0.0593 | 0.0545 | 0.0568 | 0.0540 | 0.0540 |
| shuffled | 0.0601 | 0.0567 | 0.0550 | 0.0562 | 0.0546 |
| frames (no_guard) | 0.0569 | 0.0569 | 0.0569 | 0.0569 | 0.0569 |

Split 2:

| Varyant | clean | spam_popular | spam_rare | clickbait | random_swap |
|---|---|---|---|---|---|
| no_guard | 0.0703 | 0.0598 | 0.0597 | 0.0579 | 0.0525 |
| guard | 0.0602 | 0.0574 | 0.0582 | 0.0605 | 0.0590 |
| guard_tags_only | 0.0667 | 0.0603 | 0.0635 | 0.0589 | 0.0528 |
| hard_repair | 0.0705 | 0.0599 | 0.0600 | 0.0581 | 0.0529 |
| hard_repair_old | 0.0620 | 0.0578 | 0.0586 | 0.0604 | 0.0590 |
| drop_all_tags | 0.0526 | 0.0526 | 0.0526 | 0.0480 | 0.0448 |
| blocklist | 0.0684 | 0.0678 | 0.0573 | 0.0563 | 0.0513 |
| random_tags | 0.0618 | 0.0571 | 0.0574 | 0.0559 | 0.0554 |
| shuffled | 0.0642 | 0.0585 | 0.0608 | 0.0566 | 0.0556 |
| frames (no_guard) | 0.0591 | 0.0591 | 0.0591 | 0.0591 | 0.0591 |

## 3. Görünürlük (R1, ρ = 0.1): saldırılan öğelerin top-20 listelerindeki payı (%)

"Temiz" sütunu, aynı öğelerin bozulmamış no_guard sıralamasındaki payıdır. Farklar yüzde puandır, köşeli parantezde
%95 aralık.

| Split | Saldırı | Temiz | no_guard | guard | guard − no_guard | no_guard − temiz |
|---|---|---|---|---|---|---|
| 1 | spam_popular | 9.6 | 5.5 | 7.4 | +1.9 [+1.8, +1.9] | −4.0 [−4.1, −4.0] |
| 1 | spam_rare | 9.6 | 7.1 | 7.9 | +0.8 [+0.8, +0.9] | −2.5 [−2.5, −2.4] |
| 1 | clickbait | 9.6 | 26.9 | 12.1 | −14.9 [−15.1, −14.6] | +17.3 [+17.1, +17.6] |
| 1 | random_swap | 9.6 | 5.5 | 10.8 | +5.4 [+5.3, +5.4] | −4.1 [−4.1, −4.0] |
| 2 | spam_popular | 11.0 | 6.2 | 9.3 | +3.1 [+3.0, +3.2] | −4.8 [−4.9, −4.8] |
| 2 | spam_rare | 11.0 | 7.3 | 10.3 | +3.0 [+2.9, +3.0] | −3.7 [−3.8, −3.7] |
| 2 | clickbait | 11.0 | 22.9 | 15.3 | −7.7 [−7.8, −7.5] | +11.9 [+11.7, +12.1] |
| 2 | random_swap | 11.0 | 5.7 | 12.9 | +7.2 [+7.2, +7.3] | −5.4 [−5.4, −5.3] |

C5 kuralı gereği yalnız no_guard altında payı artıran saldırılar değerlendirilir. Bu, iki split'te de yalnız
clickbait'tir; C5 yalnız clickbait'e dayanarak karşılandı. Diğer üç saldırıda guard, saldırılan öğelerin payını
no_guard'a göre **artırdı** (bütün aralıklar 0'ın üstünde). random_swap'ta guard altındaki pay temiz paydan da yüksek.

## 4. Enjekte edilen etiketlerin tespiti (ρ = 0.5, üç seed birlikte, etiket düzeyinde AUROC)

`clip` guard'ın skorudur. `frequency` CLIP kullanmaz: etiketin warm başlıklardaki sayısıdır (yüksek = şüpheli). Yalnız
raporlanır.

| Split | Koşul | clip | frequency |
|---|---|---|---|
| 1 | spam_popular | 0.692 | 0.874 |
| 1 | spam_rare | 0.697 | 0.655 |
| 2 | spam_popular | 0.700 | 0.870 |
| 2 | spam_rare | 0.701 | 0.647 |

## 5. İnsan etiketleri (gerçek hashtag'ler, split 1 cold-test, 70 işaret)

İlk tur (`human_round1.csv`, `result_round1.json`) birincil ve bağımsız kayıttır. İkinci tur (`human.csv`,
`result.json`) `genel` kategorisi açıklandıktan ve toplu karşılaştırma görüldükten sonra yapıldı; 10 işaret değişti.
Bkz. `docs/labels/guide.md`. Guard skoru dondurulmuş parametrelerle, split 1'in warm öğelerinde kalibre edildi
(`tag_tau` 0.0038). Metrikler `uyumsuz` (pozitif) ile `uyumlu` (negatif) üzerinden hesaplanır.

| | 1. tur (birincil) | 2. tur |
|---|---|---|
| Yapay zekâ etiketiyle kappa | 0.107 | 0.115 |
| Gözlenen uyum | 0.557 | 0.514 |
| uyumlu / uyumsuz / emin değil / genel | 52 / 17 / 1 / 0 | 44 / 15 / 2 / 9 |
| AUROC | 0.660 | 0.638 |
| Kesinlik (silinen etiketlerde uyumsuz payı) | 0.400 | 0.400 |
| Duyarlılık (uyumsuz etiketlerin silinen payı) | 0.588 | 0.533 |
| Silinme oranı: uyumlu / uyumsuz / emin değil / genel | 0.288 / 0.588 / 0.000 / yok | 0.273 / 0.533 / 0.500 / 0.444 |

Kappa iki turda da 0.6'nın altında: yapay zekâ etiketleri (`claude.csv`, 335 işaret: 205 uyumlu, 1 uyumsuz, 46 emin
değil, 83 genel) kanıt sayılmaz. Metrikler yalnız insan alt kümesini betimler; örnek küçüktür (17 ve 15 pozitif) ve
sonuç dosyalarında güven aralığı yoktur.

## 6. Ayar havuzundan teste aktarılmama (POST HOC, sonuç değildir)

**Bu bölüm önceden kayıtlı değildir ve bir sonuç değildir.** Hüküm çıktıktan sonra, temiz kaybın nedenini anlamak için
salt-okur bir tanı betiğiyle üretildi: aynı `experiment.evaluate`, kaydedilmiş modeller, dondurulmuş parametreler.
Hiçbir parametre, ölçüt veya sonuç değiştirilmedi. Split 0 test satırı protokolün dışındadır (ayar split'inin test
öğeleri; ayar modelleriyle) ve yalnız tanı içindir. Güven aralığı hesaplanmadı, ham çıktılar depoda yoktur; split 1 ve 2
test satırları `metrics.csv`'den alındı.

R1, temiz veri, NDCG@20'nin no_guard'a göre değişimi (3 seed ortalaması):

| Havuz | guard | guard_tags_only | hard_repair_old | random_tags |
|---|---|---|---|---|
| Split 0 val (ayar havuzu) | +%1.0 | −%2.3 | −%2.3 | −%10.4 |
| Split 0 test (post hoc, ayar modelleri) | −%8.6 | −%9.7 | −%7.8 | −%13.1 |
| Split 1 val (doğrulama modelleri) | −%5.3 | −%11.6 | −%6.4 | −%11.5 |
| Split 1 test (doğrulama) | −%10.5 | −%10.6 | −%10.1 | −%12.5 |
| Split 2 val (doğrulama modelleri) | −%8.2 | −%8.9 | −%5.7 | −%14.5 |
| Split 2 test (doğrulama) | −%14.3 | −%5.0 | −%11.7 | −%12.0 |

Gözlemler (post hoc, neden kanıtlanmadı):

- Ayar havuzunda guard'ın temiz değişimi seed'e göre +%6.5, −%2.3 ve −%1.2 idi; seçim tek ve gürültülü bir havuza
  dayandı. Izgaranın 50 ayarından yalnız 4'ü %1 temiz kayıp sınırını sağladı (`results/guard/tune/guard_grid.csv`);
  seçilen `title_pct` 40 ızgaranın kenarındadır.
- Temiz veride onarılan öğeler (öğelerin %37-40'ı) guard altında top-20 yerlerinden daha büyük pay alıyor (no_guard →
  guard): split 0 val'de seed 0, 1, 2 için %46→63, %43→60, %39→51; split 1 val'de %42→57, %38→61, %38→52.
- Guard için üç split'te de val, testten daha az zarar gördü. Kodda val ile test arasında bir asimetri bulunmadı; guard
  için hangisinin daha az zarar göreceği yazı tura olsaydı üçünde de val'in çıkma olasılığı 1/8 olurdu, yani şans makul
  bir açıklamadır.

## 7. Olumsuz bulgular

- Guard temiz veride R1'in NDCG@20'sini %10.5 (split 1) ve %14.3 (split 2) düşürdü; izin verilen kayıp %2 idi. Ayar
  havuzunda görülen +%1.0 doğrulama split'lerine taşınmadı.
- Hashtag spam'inde guard önceden belirlenen rakipleri iki split'te birden yenemedi (C2, C3). Split 2'de spam_popular'da
  ve spam_rare'de tam başlık onarımının (hard_repair) altında kaldı.
- Split 2'de R1'de guard, hashtag spam'inde hiçbir şey yapmamaktan (no_guard) anlamlı biçimde kötüdür: spam_popular
  −0.0024 [−0.0037, −0.0011] (yaklaşık −%4.0), spam_rare −0.0015 [−0.0027, −0.0004] (yaklaşık −%2.6).
- İkinci öneri modelinde (R2) guard, hashtag spam'inde no_guard'dan kötüdür (C6).
- Split 2'de guard, metni hiç kullanmayan frames-only modelden ayırt edilemedi (C7).
- C5 yalnız clickbait'e dayanıyor. spam_popular, spam_rare ve random_swap'ta guard, saldırılan öğelerin top-20 payını
  no_guard'a göre artırdı.
- CLIP kullanmayan bir sıklık dedektörü popüler etiket spam'ini guard'ın CLIP skorundan daha iyi ayırdı (AUROC 0.874 ve
  0.870, CLIP 0.692 ve 0.700).
- Gerçek hashtag'lerde guard'ın tespiti zayıf (AUROC 0.660 ve 0.638, kesinlik 0.400) ve `uyumlu` etiketlerin %27-29'unu
  siliyor. Yapay zekâ etiketleri insan etiketleriyle uyuşmadı (kappa 0.107 ve 0.115).
- Karşılanan ölçütler yalnız C4 (clickbait ve random_swap'ta no_guard'dan iyi) ve C5'tir (yukarıdaki kısıtla).
