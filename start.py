import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, layers, models
import cv2 as cv 



(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
train_images, test_images = train_images / 255, test_images / 255


class_names = ['Plane', 'Car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i][0]])

plt.show()

train_images = train_images[:20000]
train_labels = train_labels[:20000]
test_images = test_images[:4000]
test_labels = test_labels[:4000]

model = models.load_model('image_classification.keras')

img = cv.imread('horse.jpg')


img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

print("before resize:", img.shape)

img = cv.resize(img, (32, 32))
print("after resize:", img.shape)



plt.imshow(img , cmap=plt.cm.binary)
plt.axis("off")


prediction = model.predict(np.array([img]) / 255.0)
index = np.argmax(prediction)
print(f"Prediction: {class_names[index]}")
plt.show()


#cd %USERPROFILE%\Desktop\PROJ-PY
#.\.venv\Scripts\python.exe start.py
