import tensorflow as tf
import matplotlib.pyplot as plt
(x_train,y_train),(x_test, y_test)=tf.keras.datasets.mnist.load_data()
x_train=x_train/255.0
x_test=x_test/255.0
# Build a model (like the brain of a robot)

model = tf.keras.models.Sequential([

tf.keras.layers.Flatten(input_shape=(28, 28)), # Turn 28x28 picture into a line of numbers

tf.keras.layers.Dense(128, activation='relu'), # Think with 128 brain cells

tf.keras.layers.Dense(10, activation='softmax') # Choose a number from 0 to 9

])

# Tell the model how to learn

model.compile(

optimizer='adam',

loss='sparse_categorical_crossentropy',

metrics=['accuracy']

)

model.fit(x_train,y_train,epochs=5)
test_loss, test_acc=model.evaluate(x_test,y_test)
print("test accuracy: ", test_acc)
predictions=model.predict(x_test)
print("I think this is a : ", predictions[0].argmax())
plt.imshow(x_test[0],cmap='gray')
plt.axis('off')
plt.show()