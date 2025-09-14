import cv2
from imutils import paths

# Laplace varyansı ile bulanıklık ölçümü yapan fonksiyon bu olacak
def variance_of_laplacian(image):
    return cv2.Laplacian(image, cv2.CV_64F).var()


image_path = r"C:\Users\user\Desktop\staj calismalari\step1\blurlu foto.jpg"

# Görüntüyü okunur
image = cv2.imread(image_path)
if image is None:
    print("Görsel yüklenemedi! Dosya yolunu ve adını kontrol et.")
    exit()

# Görüntüyü griye çevirir
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Focus measure (bulanıklık değeri )
fm = variance_of_laplacian(gray)

# Threshold ile bulanık mı değil mi kontrolü yaptim
threshold = 100.0
text = "Not Blurry"
if fm < threshold:
    text = "Blurry"

# Sonucu görselleştir
cv2.putText(image, "{}: {:.2f}".format(text, fm), (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

# Görüntüyü küçük boyuta ölçeklendir (örneğin 640x480)
small_image = cv2.resize(image, (440, 280), interpolation=cv2.INTER_AREA)

cv2.imshow("Image", small_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

