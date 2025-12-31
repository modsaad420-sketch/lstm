import numpy as np
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, SpatialDropout1D
from tensorflow.keras.utils import to_categorical

# --- 1. Load and Prepare the Data ---

# Load the dataset.

# MyDrive Mount
# from google.colab import drive
# drive.mount('/content/drive')
# data = pd.read_csv('/content/drive/MyDrive/SALSTM/input/Sentiment.csv')

try:
    data = pd.read_csv('intpu/Sentiment.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'Sentiment.csv' not found. Please ensure the file is in the correct directory.")
    print("Using a small dummy dataset for demonstration purposes.")
    data = pd.DataFrame({
        'text': ['I love this product, it is amazing', 'This is the worst service ever',
                 'great job!', 'I am not happy with the result',
                 'what a wonderful day', 'this is terrible', 'absolutely awful experience'],
        'sentiment': ['Positive', 'Negative', 'Positive', 'Negative', 'Positive', 'Negative', 'Negative']
    })

# Keep only the necessary columns
data = data[['text', 'sentiment']]

# --- 2. Data Cleaning and Preprocessing ---

# Remove neutral sentiments, as we are focusing on a binary (Positive/Negative) classification.
# Using .copy() is good practice to avoid pandas' SettingWithCopyWarning.
data = data[data.sentiment != "Neutral"].copy()

# Apply text cleaning functions
# Convert text to lowercase
data['text'] = data['text'].apply(lambda x: x.lower())
# Remove special characters, keeping only letters, numbers, and spaces
data['text'] = data['text'].apply(lambda x: re.sub(r'[^a-zA-z0-9\s]', '', x))
# Remove the 'rt' (retweet) prefix, common in Twitter data
data['text'] = data['text'].apply(lambda x: x.replace('rt', '', 1)) # Replace only the first instance

print(f"\nData shape after cleaning and removing Neutral values: {data.shape}")
print("Class distribution:")
print(data['sentiment'].value_counts())


# --- 3. Tokenization and Padding ---

# The vocabulary will be limited to the top 2000 most frequent words.
max_features = 2000
tokenizer = Tokenizer(num_words=max_features, split=' ')

# Create the vocabulary index based on word frequency from the training data.
tokenizer.fit_on_texts(data['text'].values)

# Transform each text into a sequence of integers.
X = tokenizer.texts_to_sequences(data['text'].values)

# Pad all sequences to be the same length. Shorter sequences are padded with 0s.
X = pad_sequences(X)
print(f"\nShape of padded sequences (X): {X.shape}")


# --- 4. Build the LSTM Model ---

# Define hyperparameters
embed_dim = 128
lstm_out = 196

model = Sequential()
# Embedding Layer: Turns word indexes into dense vectors of fixed size.
model.add(Embedding(max_features, embed_dim))
# SpatialDropout1D: A form of dropout that helps prevent overfitting by dropping entire feature maps.
model.add(SpatialDropout1D(0.4))
# LSTM Layer: The core of the model for processing sequential data like text.
model.add(LSTM(lstm_out, dropout=0.2, recurrent_dropout=0.2))
# Dense Layer: The final output layer with a softmax activation for multi-class classification.
model.add(Dense(2, activation='softmax'))

# Compile the model, defining the loss function, optimizer, and metrics to track.
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print("\n--- Model Summary ---")
print(model.summary())

# --- 5. Prepare Data for Training ---

# Convert sentiment labels ('Positive', 'Negative') into a one-hot encoded format.
# e.g., Positive -> [0, 1], Negative -> [1, 0] (the order depends on get_dummies)
Y = pd.get_dummies(data['sentiment']).values

# Split the data into training and testing sets (80% train, 20% test).
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=42)

print(f"\nTrain data shape: {X_train.shape}, Train labels shape: {Y_train.shape}")
print(f"Test data shape: {X_test.shape}, Test labels shape: {Y_test.shape}")


# --- 6. Train the Model ---

batch_size = 128
epochs = 7

print("\n--- Starting Model Training ---")
# Fit the model on the training data.
model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size, verbose=1)


# --- 7. Evaluate the Model ---

# Make predictions on the test data.
Y_pred_probs = model.predict(X_test, batch_size=batch_size)
# Convert prediction probabilities to the final predicted class (0 or 1).
Y_pred = np.argmax(Y_pred_probs, axis=1)

# Prepare the true labels for comparison by finding the index of the '1' in the one-hot encoding.
Y_true = np.argmax(Y_test, axis=1)

# Get the class labels from the dummy columns to ensure correct report labeling.
class_labels = pd.get_dummies(data['sentiment']).columns.tolist()

print("\n--- Model Evaluation ---")
print("Confusion Matrix:")
print(confusion_matrix(Y_true, Y_pred))

print("\nClassification Report:")
print("NOTE: The 'UndefinedMetricWarning' is expected here on the imbalanced dataset.")
print("It means the model failed to predict one of the classes (likely 'Positive') even once.")
print("This highlights the problem of class imbalance, which is solved by techniques like upsampling.")

print(classification_report(Y_true, Y_pred, target_names=class_labels))