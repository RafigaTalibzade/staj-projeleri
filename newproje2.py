import cv2
import numpy as np
import os

# Burada dosya yollarını belirledim
folder_path = r"C:\Users\user\Desktop\staj calismalari\proje"
image_file = os.path.join(folder_path, "frame_014001.jpg") #gercek veri setinden ornek fotoya uyguladim 
cascade_file = os.path.join(folder_path, "haarcascade_frontalcatface.xml")

# Resmi siyah-beyaz olarak okusun
image = cv2.imread(image_file, 0)


# Canny ile kenar tespiti - önce tüm detayları aldım
edges = cv2.Canny(image, threshold1=0, threshold2=255)  # 0-255 threshold ile tüm kenarlar
cv2.imshow("Edges 0-255", edges)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Median değeri ile otomatik threshold uyguladık
median_value = np.median(image)  # resmin median değeri bu olacak 
print("Median Value:", median_value)
low = int(max(0, (1-0.33)*median_value))   # alt sınır
high = int(min(255, (1+0.33)*median_value)) # üst sınır
edges = cv2.Canny(image, threshold1=low, threshold2=high)
cv2.imshow("Edges Median Threshold", edges)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Blur uygulayıp tekrar Canny yaptım, daha temiz kenarlar için yaptim bu islemi 
blurred = cv2.blur(image, (5,5))
edges = cv2.Canny(blurred, threshold1=low, threshold2=high)
cv2.imshow("Edges Blur + Median Threshold", edges)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Yüz tespiti
face_cascade = cv2.CascadeClassifier(cascade_file)
def detect_face(img):
    face_img = img.copy()  # resmin kopyasını aldım ki orijinal değişmesin
    faces = face_cascade.detectMultiScale(face_img)  # cascade ile yüzleri tespit ettim
    for (x, y, w, h) in faces:  
        cv2.rectangle(face_img, (x, y), (x+w, y+h), (255, 255, 0), 7)  # tespit edilen yüzlerin üzerine sarı dikdörtgen çizdim
    return face_img

image_face = cv2.imread(image_file, 0)
image_face = detect_face(image_face)
cv2.imshow("Detected Faces", image_face)
cv2.waitKey(0)
cv2.destroyAllWindows()


# HOG ile yaya tespiti
files = os.listdir(folder_path)
img_path_list = [os.path.join(folder_path, f) for f in files if f.endswith(".jpg")]
print("Resim Listesi:", img_path_list)

hog = cv2.HOGDescriptor()  # HOG objesi oluşturdum
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())  # insanları tespit eden SVM detector ayarlandı

for img_path in img_path_list:
    print("İşleniyor:", img_path)
    img = cv2.imread(img_path)
    rects, weights = hog.detectMultiScale(img, padding=(8,8), scale=1.05)  # HOG ile insanları tespit ettim
    for (x, y, w, h) in rects:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 255), 2)  # bulunan insanları sarı dikdörtgenle çizdim
    cv2.imshow("Detected People", img)    
    if cv2.waitKey(0) & 0xFF == ord("q"):
        continue

cv2.destroyAllWindows()


