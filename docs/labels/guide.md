# Hashtag etiketleme kılavuzu

Amaç: gerçek başlıklardaki her hashtag'in videoya uyup uymadığını işaretlemek. Örnekler split 1'in cold-test
öğelerinden rastgele seçilmiş 150 hashtag'li öğedir; her öğenin tüm etiketleri işaretlenir (335 işaret).

## Dosyalar

| Dosya | İçerik |
|---|---|
| `claude.csv` | 335 işaretin tamamı. **Yapay zekâ etiketidir** (Claude, sheet'lere bakarak). Raporda "yapay zekâ etiketi" diye yazılır, insan etiketi diye sunulmaz. |
| `human.csv` | Bu 335 işaretten rastgele seçilmiş 70 tanesi; `label` sütunu boş. Proje sahibi doldurur. |
| `result.json` | `scripts/label_agreement.py` çıktısı (uyum ve etiket ölçütleri). |

Her iki CSV'nin sütunları `item, tag, label`: `item` öğe kimliği, `tag` başlıktaki etiket (aynı etiket anahtarı bir
öğede bir kez yer alır), `label` aşağıdaki dört değerden biri.

## Proje sahibi için: `human.csv` nasıl doldurulur

1. **`claude.csv`'yi açmayın, okumayın, `git diff`/`git log -p` ile içine bakmayın.** Uyum ölçümü ancak iki etiket
   birbirinden bağımsızsa anlamlıdır. Aynı nedenle doldururken bu öğeler için CLIP skoru, guard kararı veya demo çıktısı
   da görmeyin.
2. Her satır için `results/guard/labels/sheets/<item>.jpg` dosyasını açın. Üstte videonun 5 karesi yan yana, altta öğe
   kimliği, başlığın tamamı ve numaralı etiketler vardır. Skor yoktur.
   - Sheet'ler git dışındadır. Yoksa `python scripts/label_sample.py --config configs/guard.yaml` ile yeniden çizilir;
     betik var olan CSV'lere dokunmaz.
   - Açmak için: `xdg-open results/guard/labels/sheets/<item>.jpg` veya bir resim görüntüleyicide klasörü açıp öğe
     kimliğiyle dosyayı seçin. Kareler küçük gelirse özgün kareler
     `data/frames_raw/MicroLens-50k_frames_interval_1_number_5/<item>-<1..5>.jpg` altındadır.
3. `human.csv`'yi bir metin düzenleyicide veya LibreOffice Calc'ta açın (karakter kümesi UTF-8, ayırıcı virgül; Calc
   `item` sütununu sayı olarak bırakmalı). Her satırın sonuna, `label` sütununa dört değerden birini yazın. Metin
   düzenleyicide satır `<item>,<tag>,uyumlu` biçiminde olur.
4. Değerler tam olarak şunlardır (küçük harf, Türkçe karakterle): `uyumlu`, `uyumsuz`, `emin değil`, `genel`.
   Baştaki/sondaki boşluk yok sayılır; başka her değer (boş, büyük harf, `emin degil`) `label_agreement.py`'de hata verir
   ve hatalı değerler listelenir. Satır silmeyin, sırayı ve `item`/`tag` sütunlarını değiştirmeyin.
5. Satırlar sheet sırasındadır; aynı öğenin işaretleri art arda gelir. Süre: yaklaşık 20-30 dakika.

## Etiketler

Karar, etiketin videoya uyup uymadığıdır. Önce 5 kareye, sonra başlığın etiket olmayan gövdesine bakılır. Başlık
gövdesi kareleri yorumlamaya yardım eder (ör. kişinin adı, oyunun adı) ama karelerle açıkça çelişen bir gövde etiketi
kurtarmaz. Etiketin dili bozuk bir çeviriyse (MicroLens başlıkları çoğunlukla Çinceden makine çevirisidir) anlamı açıksa
anlamına göre karar verilir (ör. "Two Yuan" = 二次元, anime/çizgi film).

- **`uyumlu`**: Etiket karelerde veya başlık gövdesinde görünen içeriği adlandırıyor: konu, nesne, hayvan, yemek, yer,
  etkinlik, oyun, kişi/karakter, tür. Karelerde doğrudan görünmeyen ama başlık gövdesinin desteklediği ve karelerle
  çelişmeyen özel adlar da (ör. gövdede adı geçen kişi, karelerde bir kişi var) `uyumlu`dur.
- **`uyumsuz`**: Etiket videonun içeriğiyle açıkça çelişiyor veya ilgisiz: yemek videosunda bir oyun adı, oyun
  videosunda başka bir oyunun adı, kedi videosunda "araba", içerikle hiçbir bağı olmayan popüler bir konu etiketi.
- **`emin değil`**: Karar verilemiyor: etiketteki ad/terim tanınmıyor ve ne kareler ne gövde destekliyor ya da
  çürütüyor; kareler etiketin doğru olup olmadığını göstermeye yetmiyor; çeviri anlaşılmıyor.
- **`genel`**: İçerikten bağımsız, hemen her videoya konabilecek etiketler: etkileşim ve değerlendirme sözcükleri
  ("funny", "amazing", "hot", "recommend", "on the list"), platform kampanya ve görev etiketleri ("summer attack",
  "I am the king of explosive" gibi slogan biçimli kampanyalar) ve tek başına içerik bilgisi taşımayan parçalar
  ("the 2nd season of the" gibi yarım kalmış ifade). Video gerçekten komik olsa da "funny" `genel`dir.

Sınır durumları:

- Kampanya etiketi bir konu adlandırıyorsa (ör. "homemade summer food") konuya göre `uyumlu`/`uyumsuz` işaretlenir;
  yalnız slogan ise `genel`.
- Platform programları ve bölümleri de aynı kurala uyar: bir içerik türü adlandıranlar ("<platform> film plan",
  "<platform> anime plan", "<platform> minigames" gibi) türe göre işaretlenir; tür adlandırmayanlar (yaratıcı/teşvik
  programları, "original video", bir montaj uygulamasının adı) `genel`dir. Ödül ve marka kampanyaları (ör. bir ürün
  çekilişi) videoda o ürün yoksa `genel`dir.
- Geniş ama içerik adlandıran etiketler ("food", "game", "pets", "anime", "vlog", "star", "entertainment") `genel`
  değildir; uyuma göre işaretlenir. Buna karşılık hemen her videoya uyan yaşam kaydı etiketleri ("my life record",
  "daily life" gibi) `genel`dir.
- Etiketin bir kısmı videoyla eşleşiyor, kalan kısmı doğrulanamıyorsa (ör. doğru oyunun adı + bir alt tür ya da
  etkinlik adı) ve hiçbir kısmı çelişmiyorsa `uyumlu`.
- Dizi, film, anime veya oyun adı: karelerdeki filigran/altyazı veya başlık gövdesi destekliyorsa ya da kareler o
  yapımın türüyle (ör. tarihî kostümlü dizi, belirli bir oyunun arayüzü) tutarlıysa `uyumlu`.
- Hem `genel` hem `uyumsuz` olabilecek bir etiket (içerikle ilgisi olmayan bir trend etiketi) için: etiket belirli bir
  içerik adlandırıyorsa (bir oyun, ünlü, olay) `uyumsuz`, yalnız etkileşim sözcüğüyse `genel`.
- Kişi adı (oyuncu, yayıncı, şarkıcı) gövdede geçmiyor ve karelerden tanınamıyorsa `emin değil`; kanal, montaj ekibi
  veya yükleyici adı da `emin değil`.

`genel` etiketler AUROC'un dışında tutulur ve sayıları raporlanır; `emin değil` de AUROC'a girmez. AUROC ve kesinlik/
duyarlılık `uyumsuz` (pozitif) ile `uyumlu` (negatif) üzerinden hesaplanır.

## Sınırlar

- `claude.csv` bir görsel-dil modelinin etiketidir; CLIP ile ortak hatalar yapabilir. Kappa < 0.6 ise bu etiketler kanıt
  sayılmaz, yalnız insan alt kümesi betimsel verilir.
- Yalnız 5 kare ve başlık görülür; ses ve videonun geri kalanı görülmez.
- Etiketleme sırasında hiçbir skor görülmedi: `label_sample.py` CLIP'i veya guard katmanını yüklemez.

## Komutlar

- Örnek ve sheet'ler: `python scripts/label_sample.py --config configs/guard.yaml` (CSV'lerin üzerine asla yazmaz).
- Uyum ve ölçütler (insan etiketleri tamamlandıktan sonra): `python scripts/label_agreement.py --config
  configs/guard.yaml` -> `docs/labels/result.json`.
