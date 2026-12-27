# Diyabet Hastalık İlerlemesi Tahmini

Makine Öğrenmesi Final Ödev - Türkiye Yapay Zeka Akademisi

## Amaç

Hastaların başlangıç ölçümlerinden bir yıl sonraki hastalık ilerleme skorunu tahmin eden uçtan uca bir **regresyon** projesi kurmak.

## Veri seti

scikit-learn içindeki `diabetes` veri seti: 442 hasta, 10 değişken (yaş, cinsiyet, vücut kitle indeksi, tansiyon ve 6 kan değeri). Hedef `ilerleme` 25 ile 346 arasında bir skordur; yüksek değer daha fazla ilerleme demektir. Veri kütüphaneyle birlikte geldiği için ayrıca dosya indirmek gerekmez.

## Çalıştırma

```bash
pip install -r requirements.txt
python diyabet_ilerleme_tahmini.py
```

Sonuçlar ekrana yazılır, grafikler `ciktilar/` klasörüne kaydedilir.

## Akış

1. Veri inceleme, eksik ve tekrarlı kayıt kontrolü
2. Öznitelik üretme: `ldl_hdl_orani`, `vki_tansiyon`, `vki_grubu`
3. %60 train, %20 validation, %20 test ayrımı
4. Aykırı değerleri IQR sınırlarına çekme (sınırlar train verisinden)
5. Korelasyon incelemesi ve Lasso ile öznitelik seçimi
6. Beş modelin validation ve 5 katlı çapraz doğrulama ile karşılaştırılması
7. Grid Search ile hiperparametre ayarlama
8. Test değerlendirmesi ve değişken önemi

## Sonuçlar

| Model | Validation RMSE | Validation R² | CV RMSE |
|---|---|---|---|
| **Lasso** | **51.0** | 0.525 | 56.1 |
| Ridge | 52.6 | 0.496 | 55.3 |
| Linear Regression | 53.1 | 0.486 | 55.4 |
| Random Forest | 54.1 | 0.466 | 62.4 |
| SVR | 55.4 | 0.439 | 60.1 |

Ayarlanmış Lasso (`alpha=0.01`) test sonucu: MAE 43.7, MSE 3040.9, RMSE 55.1, R² 0.43. Herkese ortalamayı tahmin eden basit yöntemin RMSE değeri 73.2.

![Gerçek ve tahmin](ciktilar/gercek_tahmin.png)

![Değişken önemi](ciktilar/degisken_onemi.png)

**Yorum:** Validation'da en iyi sonucu Lasso verdi, ancak doğrusal modeller arasındaki fark çapraz doğrulama sapmasından küçük; üstünlüğü kesin değil. Grid Search da belirgin bir kazanç sağlamadı: CV RMSE 56.1'den 55.4'e düştü, validation RMSE ise 51.0'dan 53.0'a çıktı. En önemli değişkenler `vki_tansiyon` ve `log_trigliserit`.

**Sınırlılıklar:** Veri küçük, değişkenler birbiriyle ilişkili ve model ilerlemedeki değişimin yalnızca %43 kadarını açıklıyor. Tıbbi karar için kullanılamaz.
