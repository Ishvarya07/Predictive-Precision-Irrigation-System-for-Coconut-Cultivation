# // CODE 4: CNN-BiLSTM HYBRID ARCHITECTURE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional, Conv1D, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

print("🚀 Compiling Advanced CNN-BiLSTM Hybrid Network...")

model = Sequential()
model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))

# --- ALGORITHM 1: CNN (Feature Extraction) ---
# The CNN scans the 14-day window to filter out weather noise
model.add(Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'))
model.add(MaxPooling1D(pool_size=2))

# --- ALGORITHM 2: Bidirectional LSTM (Sequence Memory) ---
# The BiLSTM learns the time-based evaporation trends from the CNN's filtered data
model.add(Bidirectional(LSTM(units=128, activation='relu', return_sequences=True)))
model.add(Dropout(0.2))
model.add(Bidirectional(LSTM(units=64, activation='relu')))
model.add(Dropout(0.2))

# Fully Connected Dense Layers
model.add(Dense(units=32, activation='relu'))
model.add(Dense(units=1))

# We add a Learning Rate Reducer to fine-tune the accuracy dynamically
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mean_squared_error')

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)

# Train the Hybrid Model
history = model.fit(
    X_train, y_train,
    epochs=150,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Visualize the Learning Curve
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Error (Loss)', color='blue')
plt.plot(history.history['val_loss'], label='Validation Error', color='orange')
plt.title('CNN-BiLSTM Hybrid Learning Curve', fontweight='bold')
plt.xlabel('Epochs')
plt.ylabel('Error Margin')
plt.legend()
plt.grid(True, linestyle='--')
plt.show()
