import cv2
import numpy as np

# resmi oku
img_path = r"YOLO/pretrained/img/frame_014001.jpg"
img = cv2.imread(img_path)  # renkli olarak okuyoruz
if img is None:
    raise Exception("resim bulunamadı! dosya yolunu kontrol et")

img_height, img_width = img.shape[:2]  # resmin boyutlarını alıyoruz

# yolo için blob oluştur
blob = cv2.dnn.blobFromImage(img, 1/255, (416,416), swapRB=True, crop=False)  # blob, modelin anlayacağı format

# coco veri seti etiketleri
labels = ["person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat","traffic light",
          "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
          "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
          "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
          "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
          "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
          "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote","keyboard",
          "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
          "teddy bear","hair drier","toothbrush"]

# her etikete rastgele renk belirle
colors = np.random.randint(0, 255, size=(len(labels), 3), dtype=int)

# yolo modelini yükle
cfg_path = r"C:\Users\user\Desktop\staj calismalari\YOLO\pretrained_model\yolov3.cfg"
weights_path = r"C:\Users\user\Desktop\staj calismalari\YOLO\pretrained_model\yolov3.weights"
net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)  # önceden eğitilmiş model

# modelin çıkış katmanlarını al
layer_names = net.getLayerNames()
output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers().flatten()]

net.setInput(blob)
detections = net.forward(output_layers)  # tespitleri alıyorum

# nesne topla
for output in detections:
    for detection in output:
        scores = detection[5:]  # sınıf skorları
        class_id = np.argmax(scores)  # en yüksek skorlu sınıf
        confidence = scores[class_id]  # o sınıfın güven skoru
        if confidence > 0.5:  # güven eşiğini geçiyorsa
            center_x = int(detection[0] * img_width)
            center_y = int(detection[1] * img_height)
            w = int(detection[2] * img_width)
            h = int(detection[3] * img_height)
            x = int(center_x - w/2)
            y = int(center_y - h/2)

            color = [int(c) for c in colors[class_id % len(colors)]]  # renk seç
            cv2.rectangle(img, (x,y), (x+w, y+h), color, 2)  # dikdörtgen çiz
            cv2.putText(img, f"{labels[class_id]} {confidence:.2f}", 
                        (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)  # etiket yaz

# tespit edilen nesneleri göster
cv2.imshow("YOLO Object Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()



