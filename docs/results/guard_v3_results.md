# Guard v3: tek seferlik doğrulama (2026-12-10, split 9 ve 10 cold-test)

Ölçütler koşudan önce yazıldı. Ayar `configs/strict_guard_frozen.yaml`
(koşudan önce donduruldu). Ham sayılar: `guard_v3_confirm.csv`, `guard_v3_verdict.json`.

| Ölçüt | Split 9 | Split 10 | Birleşik |
|---|---|---|---|
| V1 R1 temiz kayıp ≤ %2 | evet | evet | evet |
| V2 R2 temiz kayıp ≤ %2 | evet | evet | evet |
| V3 R1 clickbait ve random_swap'ta no_guard'ı geçer | hayır | hayır | **hayır** |
| V4 R1 spam'de no_guard'dan kötü değil | evet | evet | evet |
| V5 saldırılan öğe payını azaltır | evet | evet | evet |

NDCG@20'nin no_guard'a göre değişimi, R1, ρ = 0.5 (%, split 9 / 10):

| Yöntem | clean | spam_popular | spam_rare | clickbait | random_swap |
|---|---|---|---|---|---|
| v3 | 0.0 / −0.3 | +4.9 / +3.5 | +0.5 / +1.1 | −0.1 / +0.1 | +0.6 / +1.1 |
| v2 | −8.2 / −2.9 | +0.5 / +5.2 | −4.7 / +1.7 | −2.0 / +4.4 | +3.2 / +8.0 |
| v1 | −15.8 / −7.3 | −6.1 / +4.3 | −6.6 / −0.1 | −2.3 / +10.4 | +0.2 / +12.3 |
| hard_repair | +0.1 / −0.6 | +0.6 / −1.3 | +0.3 / −0.3 | +0.2 / +0.6 | +3.1 / +4.5 |
| blocklist | −6.2 / −3.5 | +7.0 / +11.2 | −6.0 / −4.1 | −3.9 / −3.0 | −3.6 / −4.2 |

## Okurken
- v3 temiz veriyi korur çünkü neredeyse hiç müdahale etmez (`title_pct` 1, ızgaranın en muhafazakâr kenarı).
- V5 yalnız teknik olarak geçer: tek payı artıran saldırı clickbait'tir ve v3 payı yalnız 0.301 → 0.300 ve
  0.310 → 0.308 yapar (v1: 0.138 ve 0.153).
- spam_popular kazancı blocklist'in altındadır; blocklist temiz veride %3.5–6.2 kaybeder.
- Sonuç: bu guard ailesinde temiz veriyi korumak ile clickbait / yer değiştirmiş başlığa karşı koruma birlikte
  sağlanamadı.
