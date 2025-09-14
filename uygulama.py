import cv2
import numpy as np

# 10x10 boyutunda siyah bir matris oluşturdum
img=np.zeros((10,10), np.uint8)

# Matriste bazı noktaların değerlerini değiştirdim
img[0,0]=255
img[0,1]=200
img[0,2]=100
img[0,3]=15

# Eğer renkli denemek istersek once  renkli denedim
# img[0,0]=(255,255,255)
# img[0,1]=(255,255,200)
# img[0,2]=(255,255,150)
# img[0,3]=(255,255,15)

# Matrisi büyüterek ekranda daha rahat görebileceğim hale getirdim
img= cv2.resize(img,(1000,1000), interpolation=cv2.INTER_AREA)

# Görüntüyü ekranda gösteriyorum
cv2.imshow("goruntu penceresi", img)

# Herhangi bir tuşa basana kadar pencere açık kalsın
cv2.waitKey(0)

# Açılan tüm pencereleri kapattım
cv2.destroyAllWindows()
