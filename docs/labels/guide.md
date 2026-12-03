# Hashtag etiketleme kılavuzu

Amaç: gerçek başlıklardaki her hashtag'in videoya uyup uymadığını işaretlemek. Örnekler split 1'in cold-test
öğelerinden rastgele seçilmiş 150 hashtag'li öğedir; her öğenin tüm etiketleri işaretlenir (335 işaret).

## Dosyalar

| Dosya | İçerik |
|---|---|
| `claude.csv` | 335 işaretin tamamı. **Yapay zekâ etiketidir** (Claude, sheet'lere bakarak). Raporda "yapay zekâ etiketi" diye yazılır, insan etiketi diye sunulmaz. |
| `human_round1.csv` | Bu 335 işaretten rastgele seçilmiş 70 tanesi, proje sahibinin ilk turu. **Birincil, bağımsız kayıt** (aşağıya bakın). |
| `result_round1.json` | İlk turun `scripts/label_agreement.py` çıktısı (uyum ve etiket ölçütleri). |
| `human.csv` | Aynı 70 işaret, proje sahibinin ikinci turu (aşağıya bakın). |
| `result.json` | İkinci turun `scripts/label_agreement.py` çıktısı. |

Tüm CSV'lerin sütunları `item, tag, label`: `item` öğe kimliği, `tag` başlıktaki etiket (aynı etiket anahtarı bir
öğede bir kez yer alır), `label` aşağıdaki dört değerden biri.

## İki etiketleme turu

- **Birincil ve bağımsız kayıt:** `human_round1.csv` ve ondan hesaplanan `result_round1.json`. Bu, proje sahibinin
  ilk ve bağımsız turudur. Bu turda `genel` hiç kullanılmadı.
- **İkinci tur:** `human.csv` ve `result.json`. `genel` kategorisi açıklandıktan ve iki etiketin toplu karşılaştırması
  görüldükten sonra yapıldı; 70 işaretten 10'u değişti. Bağımsız değildir, yalnız ek bilgi olarak raporlanır.
- İki turda da kappa 0.6'nın altındadır; yapay zekâ etiketleri kanıt sayılmaz, ölçütler yalnız insan alt kümesi için
  betimseldir. Sayılar: `docs/results/guard_results.md`.

## Proje sahibi için: `human.csv` nasıl doldurulur

1. **`claude.csv`'yi açmayın, okumayın, `git diff`/`git show` ile içine bakmayın.** Uyum ölçümü ancak iki etiket
   birbirinden bağımsızsa anlamlıdır. Aynı nedenle `human.csv` bitene kadar:
   - yerel çalışma notlarını okumayın (yapay zekâ etiketleri hakkında bilgi içerirler);
   - bu klasörün (`docs/labels/`) git geçmişine bakmayın: `git log`, `git log -p`, `git show` yok; commit mesajları
     yapay zekâ etiketleri hakkında bilgi içerebilir, bu yüzden depo genelinde de `git log` okumayın;
   - bu öğeler için CLIP skoru, guard kararı veya demo çıktısı görmeyin.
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
  ("funny", "amazing", "hot", "recommend", "on the list"), **tüm platform kampanya, program ve bölüm etiketleri**
  ("summer attack", "I am the king of explosive" gibi; adı bir içerik türü çağrıştırsa bile, bkz. aşağıda) ve tek
  başına içerik bilgisi taşımayan parçalar ("the 2nd season of the" gibi yarım kalmış ifade). Video gerçekten komik
  olsa da "funny" `genel`dir.

Sınır durumları:

- Platform kampanyaları, programları ve bölümleri her zaman `genel`dir, adları bir içerik türü
  çağrıştırsa bile: "<platform> film plan", "... hot plan", "<platform> screening room", "<platform> small theater",
  "<platform> anime", "<platform> minigames", "homemade summer food" gibi kampanyalar, yaratıcı/teşvik programları,
  "original video", platform veya uygulama adları. Ödül ve marka kampanyaları (ör. bir ürün çekilişi) da `genel`dir.
  Bir oyunun kendi turnuvası, sürümü veya etkinliği platform kampanyası değildir; oyuna göre işaretlenir.
- Geniş ama içerik adlandıran etiketler ("travel", "game", "pets", "anime", "vlog", "star", "entertainment") `genel`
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
- Yukarıdaki "Sınır durumları" kurallarının bir kısmı, yapay zekâ etiketlemeyi yaptıktan sonra kendi kararlarına
  dayanarak eklendi veya netleştirildi (insan etiketi henüz yokken). Bu yüzden kappa kısmen insanın yapay zekânın yazdığı bir kılavuza ne kadar uyduğunu da ölçer.
- Bu kurallardan biri (içerik türü adlandıran platform programlarının türe göre işaretlenmesi) ilk tanımdan sapıyordu;
  bağımsız bir yapay zekâ denetiminden sonra spec'e uyacak biçimde değiştirildi ve etkilenen yapay zekâ işaretleri
  `genel` yapıldı.

## Komutlar

- Örnek ve sheet'ler: `python scripts/label_sample.py --config configs/guard.yaml` (CSV'lerin üzerine asla yazmaz).
- Uyum ve ölçütler (insan etiketleri tamamlandıktan sonra): `python scripts/label_agreement.py --config
  configs/guard.yaml` -> `docs/labels/result.json`. Betik her zaman `human.csv`'yi okur; ilk turun çıktısı
  `result_round1.json` adıyla ayrıca saklandı.
