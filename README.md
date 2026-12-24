# gorsel-dogrulama-yas-tahmini
Görüntü İşleme, Yaş Tahmini ve Görsel Doğrulama Sistemi

## Yazılım Kalitesi ve Statik Kod Analizi (SonarQube Cloud)

Projenin kod kalitesi, bakım yapılabilirliği ve güvenlik taramaları **SonarQube Cloud** ile analiz edilmiştir.

- **Canlı SonarQube Cloud Raporu:** [https://sonarcloud.io/summary/overall?id=emirthtl_gorsel-dogrulama-yas-tahmini](https://sonarcloud.io/summary/overall?id=emirthtl_gorsel-dogrulama-yas-tahmini)

### Analiz Özeti

- **Taranan Kod Satırı:** Toplam **6.3k** satır kod analiz edilmiştir (`main` dalı, commit `29e2a630`).
- **Bakım Yapılabilirlik (Maintainability):** **A (0 açık sorun)** — temiz, katmanlı ve okunabilir kod yapısı doğrulanmıştır.
- **Kod Tekrarı (Duplications):** **%2.3** — düşük kod tekrarı oranı ile modüler mimari korunmuştur.
- **Güvenlik Sıcak Noktaları (Security Hotspots):** **0** — kritik inceleme gerektiren güvenlik sıcak noktası bulunmamaktadır.
- **Güvenlik (Security) ve Güvenilirlik (Reliability):** Security (**B — 5 sorun**) ve Reliability (**C — 6 sorun**) kategorilerindeki bulgular çalışma zamanını engelleyen kritik hatalar olmayıp, düşük/orta öncelikli iyileştirme önerilerinden oluşmaktadır.

### Analiz Ekran Görüntüleri

![SonarQube Analiz Özeti - Genel Metrikler](docs/sonarqube-summary-1.png)

![SonarQube Analiz Özeti - Kalite Kapısı ve Detaylar](docs/sonarqube-summary-2.png)

## Proje Yönetimi ve Görev Takibi (Trello TaskBoard)

Projenin geliştirme süreci, görev paylaşımı ve sprint ilerleyişi **Trello Kanban/Scrum panosu** üzerinden `Yapılacaklar`, `Yapılıyor` ve `Bitti` listeleri ile takip edilmiştir.

### Aşama 1 — Mimari, Veritabanı ve Arayüz Tasarımı
![Trello TaskBoard - Aşama 1](docs/trello-board-1.jpg)

### Aşama 2 — Görsel Yükleme, Metadata ve Sahtecilik Modülleri
![Trello TaskBoard - Aşama 2](docs/trello-board-2.jpg)

### Aşama 3 — Çekirdek Modüllerin Tamamlanması, Test ve Kalite Süreci
![Trello TaskBoard - Aşama 3](docs/trello-board-3.jpg)

## Yazılım Geliştirme Sözleşmesi ve Teknik Şartname

Projenin tarafları, kapsamı, kurulum/uyarlama koşulları, veri işleme esasları, teslimat paketi, güvenlik gereksinimleri ve teknik ekleri (`EK-A` – `EK-D`) sözleşme ve şartname dokümanında tanımlanmıştır.

- **Sözleşme ve Teknik Şartname (DOCX):** [VisionVerify_AI_Sozlesme_ve_Teknik_Sartname.docx](docs/VisionVerify_AI_Sozlesme_ve_Teknik_Sartname.docx)

## Yazılım Test Tanımlama Dokümanı (STD) ve White-Box Testler

Sistemin fonksiyonel, regresyon ve birim doğrulama süreçleri **Yazılım Test Tanımlama Dokümanı (STD — Sürüm 1.2)** ile belgelenmiştir.

- **STD Dokümanı (DOCX — Sürüm 1.2):** [VisionVerify_AI_STD.docx](docs/VisionVerify_AI_STD.docx)
- **White-Box Birim Testleri (`pytest`):** [tests/unit/test_visionverify_backend.py](tests/unit/test_visionverify_backend.py) (**16/16 geçti**)
- **Test Kapsamı:** Test planı, 7 fonksiyonel/regresyon test senaryosu (`TC-01` – `TC-07`: 5 doğrudan `PASS`, 2 regresyon `1. Koşum: FAIL -> 2. Koşum: PASS`), test kayıt formatı ve ek test senaryoları ile `US-1` – `US-6`, kimlik doğrulama, veritabanı geçmişi ve PDF/JSON rapor çıktıları doğrulanmıştır.



