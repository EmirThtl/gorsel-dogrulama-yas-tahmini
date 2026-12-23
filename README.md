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


