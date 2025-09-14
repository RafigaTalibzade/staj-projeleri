import cv2
import numpy as np

# Resmi oku
img_path = r"YOLO/pretrained/img/frame_014001.jpg"
img = cv2.imread(img_path)
if img is None:
    raise Exception("Resim bulunamadı! Dosya yolunu kontrol et.")
img_height, img_width = img.shape[:2]

# YOLO blob oluştur
blob = cv2.dnn.blobFromImage(img, 1/255, (416,416), swapRB=True, crop=False)

# COCO etiketleri
labels = ["person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat","traffic light",
          "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
          "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
          "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
          "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
          "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
          "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote","keyboard",
          "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
          "teddy bear","hair drier","toothbrush"]

# Rastgele renkler
colors = np.random.randint(0, 255, size=(len(labels), 3), dtype=int)

# Model yükle
cfg_path = r"C:\Users\user\Desktop\staj calismalari\YOLO\pretrained_model\yolov3.cfg"
weights_path = r"C:\Users\user\Desktop\staj calismalari\YOLO\pretrained_model\yolov3.weights"
net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)

# Çıkış katmanlarını al
layer_names = net.getLayerNames()
output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers().flatten()]

# İleri besleme
net.setInput(blob)
detections = net.forward(output_layers)

boxes = []
confidences = []
class_ids = []

# Tespitleri topla
for output in detections:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        if confidence > 0.5:
            center_x = int(detection[0] * img_width)
            center_y = int(detection[1] * img_height)
            w = int(detection[2] * img_width)
            h = int(detection[3] * img_height)
            x = int(center_x - w/2)
            y = int(center_y - h/2)
            boxes.append([x, y, w, h])
            confidences.append(float(confidence))
            class_ids.append(class_id)

# Non-Maximum Suppression uyguladim
indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)  

# Kutuları çiz
for i in indices.flatten():
    x, y, w, h = boxes[i]
    color = [int(c) for c in colors[class_ids[i] % len(colors)]]
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
    cv2.putText(img, f"{labels[class_ids[i]]} {confidences[i]:.2f}", 
                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

# Görüntüyü göster
cv2.imshow("YOLO Object Detection with NMS", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
