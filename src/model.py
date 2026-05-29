import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Carrega as imagens
machados = np.load('src/data_npy/axe.npy')[:100]
avioes = np.load('src/data_npy/airplane.npy')[:100]
macas = np.load('src/data_npy/apple.npy')[:100]

# Transforma arrays das imagens em matrizes 28x28

machados = machados.reshape(-1, 28, 28, 1)
avioes = avioes.reshape(-1, 28, 28, 1)
macas = macas.reshape(-1, 28, 28, 1)

# Cria vetores das labels

labels_machados = np.zeros(len(machados)) # Preenche com 0
labels_avioes = np.ones(len(avioes))      # Preenche com 1
labels_macas = np.full(len(macas), 2)     # Preenche com 2

# Junta os dados
X = np.concatenate([machados, avioes, macas])
y = np.concatenate([labels_machados, labels_avioes, labels_macas])

# Separa em treino e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, random_state=42)

# Normaliza as imagens
X_treino = X_treino / 255.0
X_teste = X_teste / 255.0

# One-hot encode
y_treino = to_categorical(y_treino, num_classes=3)
y_teste = to_categorical(y_teste, num_classes=3)

print(X_treino[0])