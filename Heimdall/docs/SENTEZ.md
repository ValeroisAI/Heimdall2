# HEIMDALL veri sentezi

`Heimdall/` klasöründen çalıştırın. Örnek reçete, FineWeb-Edu, FineWeb-2 Türkçe ve FineMath-4+ için sürümü sabitlenmiş birer Parquet parçası seçer. Sırasıyla 400 bin, 400 bin ve 200 bin **HEIMDALL token'ı** tavanı uygular. İndirilen Parquet dosyalarının boyutu çıktı tavanından büyük olabilir. Parquet için `pyarrow`, Hub indirmeleri için `huggingface_hub` gerekir.

```sh
python -m heimdall.sentez examples/sentez_web.json --tokenizer ../04_TOKENIZERLAR/valerois_tokenizer_8k.json --out runs/sentez-web
```

Yerel JSONL veya Parquet için reçeteden `hf_repo` alanını çıkarıp `paths` alanına manifest dosyasına göre yolları girin. Her satır metin ve kararlı belge kimliği taşımalı. Web sayfalarında `id_field` için kanonik URL kullanın. Her kaynakta `origin`, `revision`, `license`, `lang` ve pozitif `max_tokens` gerekir. `text_field` varsayılanı `text`. Dosya lisansı alanı olan kaynaklarda `license_field` ve `allowed_licenses` ile kabul edilecek tekil lisans değerlerini tanımlayabilirsiniz. Kaynak sırası, kopyaların hangi kaynağa yazılacağını belirler.

## Üretilen veri

- `train.bin` ve `eval.bin` little-endian uint16 dizileridir. Her belge kendi EOS token'ıyla biter. Aynı kimlik her çalıştırmada aynı bölüme gider. Ayrım belge bazında olduğu için token oranı değişebilir.
- İlgili `*.meta.jsonl` satırı kaynak kimliğini, beyan edilen lisansı, normalleştirilmiş içerik özetini, başlangıç token konumunu ve uzunluğu taşır.
- `*.sft.jsonl` satırları `messages` ve kaynak belgeye referans içerir. Türkçe ve İngilizce için sayısal bilgi çekme ve metindeki sayılardan doğrulanabilir fark üretme uygulanır. Bu görevlerin çeşitliliği sınırlıdır. Doğal metin ayrı .bin dosyalarında korunur.
- `--teacher MODEL --teacher-limit 100` yerel LM Studio sunucusundan en fazla 100 kaynak temelli soru ister. İlk uygun belgeler kullanılır. Cevabın pasajda yalnızca bir kez ve birebir geçmesi gerekir. Bu denetim, sorunun cevabı gerçekten gerektirdiğini tek başına kanıtlamaz. Öğretmen modelinin kimliği ve reddedilen örnek sayısı kaydedilir.
- `manifest.json` kaynakları, tokenizer özetini, gerçek sayımları ve eleme nedenlerini içerir. SQLite dizini kopya taramasını disk üzerinde tutar. Çalışma tamamlandığında geçici klasör nihai ada taşınır. Hatalı çalışma inceleme için `.partial-*` klasöründe kalır.

Ön eğitim için `--data runs/sentez-web/train.bin --val-frac 0` verilebilir. Mevcut trainer bu ayarla otomatik doğrulama yapmaz. Harici `eval.bin` ayrılmış değerlendirme verisidir. SFT girişleri doğrudan `bench/sft_egit.py --train-data .../train.sft.jsonl --eval-data .../eval.sft.jsonl` ile kullanılabilir.

## Eleme ve değerlendirme

Motor kısa, sözcük çeşitliliği düşük, e-posta veya özel anahtar işareti içeren belgeleri eler. Bu basit kişisel veri kontrolünün kapsamı sınırlıdır. Kaynaklar arasında metin özetiyle birebir kopyaları, beş sözcüklük dizilerin örneklenmiş Jaccard benzerliğiyle de yakın kopyaları arar. Yakın kopya eşiği 0,85'tir. Çeviri, yeniden anlatım ve ortak paragraf içeren uzun belgeler bu denetimden geçebilir.

Kullanılacak benchmark sorularını yerel JSONL dosyalarında `{"text":"..."}` olarak hazırlayıp manifest köküne `"exclude_jsonl":["heldout.jsonl"]` ekleyin. Tarayıcı referanstan seçilmiş 13 sözcüklük ardışık parçaları kabul edilecek belgelerde arar. Kısa soruları ve anlamca eşdeğer anlatımları ayrıca kontrol edin. Kaynak hücreleri eksik veya kesilmiş veri önizlemelerini tam makale olarak içeri almayın.

## Kaynak seçimi

| Aile | Kullanım kararı ve gerekçesi |
| --- | --- |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | İngilizce açıklayıcı metin için eğitim puanıyla süzülen alt kümeyi pilotta kullanın. İkisini toplamak aynı sayfaları tekrar getirebilir. |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX), [mC4](https://huggingface.co/datasets/allenai/c4) | Türkçede başlangıç kaynağı FineWeb-2 tur_Latn eğitim ayrımı. Diğer iki aileyi yeni alan adı, sözcük çeşitliliği ve tekrar oranıyla karşılaştırın. |
| [Wikimedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Türkçe ve İngilizce ansiklopedik metin. Makale URL'sini, döküm sürümünü ve kartın belirttiği CC-BY-SA/GFDL koşullarını koruyun. |
| [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath), [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math) | Teknik anlatım ve matematik için ayrı kota. Denklem biçimini ve değerlendirme sorularıyla örtüşmeyi denetleyin. |
| [Dolma 3](https://huggingface.co/datasets/allenai/dolma3_mix-6T-1025-7B), [RedPajama V2](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2), [OpenWebText](https://skylion007.github.io/OpenWebTextCorpus/) | Web kaynağı ve filtreleme yöntemi karşılaştırması. Common Crawl ve yeniden yayımlanan sayfalar nedeniyle toplam bildirilen token sayıları benzersiz token miktarını vermez. OpenWebText açık bir yeniden oluşturma projesidir. |
| [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2) | Kod adaylarında dosya lisansı, kaynak depo ve opt-out kayıtları gerekir. Pilot bu kaynaktan kod içermez. |
| [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) | Sentetik ders anlatımı için karşılaştırma kümesi. Üretici üslubu ve web tohumları aynı örnekleri çoğaltabilir. |

Web koleksiyonlarında veritabanına verilen lisans ve tek tek sayfaların kullanım koşulları ayrı kaydedilmelidir. Tam metin veya türetilmiş SFT dağıtımında URL ve lisans envanterini koruyun. Büyük koşudan önce her dil ve kaynak için rastgele içerik denetimi, token başına karakter, yakın kopya örnekleri ve benchmark örtüşmesini ölçün. Aynı başlangıç, hesap bütçesi ve tutulmuş değerlendirme kümesiyle doğal veri ile doğal + sentetik veriyi karşılaştırarak karışıma karar verin.
