from imutils import paths
import cv2

# Laplace varyansı ile bulanıklık ölçümü yapan fonksiyon
def variance_of_laplacian(image):
    return cv2.Laplacian(image, cv2.CV_64F).var()  # Laplace uygulanır ve varyans döndürülür

# Dosya yolu ve resim ismi
image_path = r"C:\Users\user\Desktop\staj calismalari\step1\frame_028134.jpg"

# Görüntüyü oku
image = cv2.imread(image_path)
if image is None:
    print("Görsel yüklenemedi! Dosya yolunu ve adını kontrol et.")
    exit()

# Görüntüyü griye çevir
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Focus measure (bulanıklık değeri)
fm = variance_of_laplacian(gray)

# Threshold ile bulanık mı değil mi kontrolü
threshold = 100.0
text = "Not Blurry"
if fm < threshold:
    text = "Blurry"

# Sonucu görselleştir
cv2.putText(image, "{}: {:.2f}".format(text, fm), (10, 30),	
    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

cv2.imshow("Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()