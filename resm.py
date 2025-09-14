import cv2  # OpenCV kütüphanesini projeye ekliyorum

# Görüntüyü yükle. 0 demek gri (black-white) olarak yükle demek
img = cv2.imread(r"C:\Users\user\Desktop\staj calismalari\step1\insan.jpg", 0)

# Görüntü yüklenebildiyse devam et, yüklenmediyse uyarı ver
if img is None:
    print("Görsel yüklenemedi! Dosya yolunu ve adini kontrol et.")
else:
    print("Görsel başariyla yüklendi")

    # Görüntünün matris değerlerini ekrana yazdırıyorum, kontrol amaçlı
    print(img)

    # Görüntüyü göstereceğim pencereyi açıyorum, boyutu değişebilir
    cv2.namedWindow("image", cv2.WINDOW_NORMAL)

    # Görüntüyü ekranda gösteriyorum
    cv2.imshow("image", img)

    # Görüntüyü farklı bir isimle kaydediyorum
    cv2.imwrite(r"C:\Users\user\Desktop\staj calismalari\step1\insan1.jpg", img)

    # Herhangi bir tuşa basana kadar pencere açık kalsın
    cv2.waitKey(0)

    # Açılan tüm pencereleri kapatıyorum
    cv2.destroyAllWindows()



