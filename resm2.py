import cv2
import numpy as np

# Görselin yolunu verdim, gri olarak açılıyor
img = cv2.imread(r"C:\Users\user\Desktop\staj calismalari\step1\ornek foto.jpg", 0)
if img is None:
    print("Görsel yüklenemedi, dosya yolunu kontrol et!")
    exit()

# Görselleri oluşturuyorum
blur_img = cv2.GaussianBlur(img, (15, 15), 0)
edges = cv2.Canny(blur_img, 50, 150)
equalized_img = cv2.equalizeHist(img)

# Tüm görselleri aynı boyuta küçültüyorum
height, width = 200, 200
img_small = cv2.resize(img, (width, height))
blur_small = cv2.resize(blur_img, (width, height))
edges_small = cv2.resize(edges, (width, height))
equalized_small = cv2.resize(equalized_img, (width, height))

# Görselleri yan yana birleştiriyorum
top_row = np.hstack((img_small, blur_small))
bottom_row = np.hstack((edges_small, equalized_small))
combined = np.vstack((top_row, bottom_row))

# Tek pencerede gösteriyorum
cv2.imshow("Tum Goruntuler", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()


