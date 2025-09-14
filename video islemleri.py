import cv2  # OpenCV kütüphanesini ekledim, kamerayı ve görüntüleri işlemek için

# Bilgisayara bağlı kamerayı açıyoruz (0 = varsayılan webcam)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()  # Kameradan tek bir kare alıyorum
    frame = cv2.flip(frame, 1)  # Kareyi aynadaki gibi yatay çeviriyorum
    cv2.imshow("Webcam", frame)  # Kareyi ekranda gösteriyorum

    # ESC tuşuna basarsam döngüyü kırıp işlemi durduruyorum
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Kamera kaynağını serbest bırakıyorum, artık kamera açık değil
cap.release()

# Açılan tüm pencereleri kapatıyorum
cv2.destroyAllWindows()
