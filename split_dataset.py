import os
import random

# Veri setinin yolu
dataset_path = r"C:\Users\user\Desktop\staj calismalari\YOLO\yolomodel\veri_paketi_3__son\veri_paketi_3_son"   #veri seti yolu
images = [f for f in os.listdir(dataset_path) if f.endswith(".jpg")]

random.shuffle(images)  # karıştır

split_ratio = 0.8
train_count = int(len(images) * split_ratio)

train_images = images[:train_count]
test_images = images[train_count:]

# train.txt 
with open(os.path.join(dataset_path, "train.txt"), "w") as f:
    for img in train_images:
        f.write(os.path.join(dataset_path, img) + "\n")

# test.txt 
with open(os.path.join(dataset_path, "test.txt"), "w") as f:
    for img in test_images:
        f.write(os.path.join(dataset_path, img) + "\n")

print(f"Toplam resim: {len(images)}")
print(f"Train: {len(train_images)}, Test: {len(test_images)}")
print("train.txt ve test.txt dosyaları oluşturuldu.")
