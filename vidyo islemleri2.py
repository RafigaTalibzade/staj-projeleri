import cv2  # OpenCV kütüphanesini ekledim, videoları ve görüntüleri işlemek için

# "cicek.mp4" isimli video dosyasını açıyorum
cap = cv2.VideoCapture("cicek.mp4")

while True:
    ret, frame = cap.read()  # Videodan tek bir kare alıyorum
    if ret ==0:
        break
    frame = cv2.flip(frame, 1)  # Görüntüyü aynadaki gibi yatay çeviriyorum

    cv2.imshow("Cicek", frame)  # Kareyi ekranda gösteriyorum

    # 2 saniye bekle, sonra eğer 'q' tuşuna basılırsa döngüyü kır ve çık
    if cv2.waitKey(2000) & 0xFF == ord("q"):
        break

# Videoyu kapatıyorum, artık video açık değil
cap.release()

# Açılan tüm pencereleri kapatıyorum
cv2.destroyAllWindows()
