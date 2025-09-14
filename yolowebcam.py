import cv2
import numpy as np

# Model dosyalarının yolları
cfg_path = r"C:\Users\user\Desktop\staj calismalari\YOLO\pretrained_model\yolov3.cfg"
weights_path = r"C:\Users\user\Desktop\staj calismalari\YOLO\pretrained_model\yolov3.weights"

# COCO etiketleri 80 tane
labels = ["person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat","traffic light",
          "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
          "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
          "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
          "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
          "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
          "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote","keyboard",
          "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
          "teddy bear","hair drier","toothbrush"]

# Rastgele renkler olacak sekilde
colors = np.random.randint(0, 255, size=(len(labels), 3), dtype=int)

# YOLO modelini yükledim 
net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
layer_names = net.getLayerNames()
output_layers = [layer_names[i-1] for i in net.getUnconnectedOutLayers().flatten()]

# Webcam baslayan kisim
cap = cv2.VideoCapture(0)  #bilgisayar kamerasi

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width = frame.shape[:2]

    # YOLO blob oluştur
    blob = cv2.dnn.blobFromImage(frame, 1/255, (416,416), swapRB=True, crop=False)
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
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w/2)
                y = int(center_y - h/2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # NMS uygula
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    # Kutuları çiz
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            color = [int(c) for c in colors[class_ids[i] % len(colors)]]
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{labels[class_ids[i]]} {confidences[i]:.2f}",
                        (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Görüntüyü göster
    cv2.imshow("YOLO Real-Time Detection", frame)

    # ESC ile çıkış
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
