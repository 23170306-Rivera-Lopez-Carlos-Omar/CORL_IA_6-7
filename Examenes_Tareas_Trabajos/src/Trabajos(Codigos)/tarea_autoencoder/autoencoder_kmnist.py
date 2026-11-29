"""Autoencoder Convolucional con KMNIST (caracteres Hiragana escritos a mano)."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# 1. Configuración del dispositivo y hiperparámetros
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 10  # KMNIST es más complejo, conviene entrenar un poco más
learning_rate = 1e-3


# 2. Carga y preprocesamiento de datos (KMNIST)
transform = transforms.Compose([
    transforms.ToTensor()  # Convierte las imágenes a rango [0, 1]
])

train_dataset = datasets.KMNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

print(f"Imágenes de entrenamiento: {len(train_dataset)}")


# 3. Definición de la Arquitectura del Autoencoder Convolucional
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # --- ENCODER ---
        # Entrada: [B, 1, 28, 28]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # [B, 16, 14, 14]
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # [B, 32, 7, 7]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=7)                      # [B, 64, 1, 1] (Espacio Latente)
        )

        # --- DECODER ---
        # Entrada: [B, 64, 1, 1]
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=7),             # [B, 32, 7, 7]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1), # [B, 16, 14, 14]
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 1, 28, 28]
            nn.Sigmoid()  # Asegura que los valores de salida estén entre 0 y 1
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# Instanciar modelo, función de pérdida y optimizador
model = ConvAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)


# 4. Bucle de Entrenamiento
print("Iniciando entrenamiento del Autoencoder Convolucional con KMNIST...")
historial_perdida = []

for epoch in range(epochs):
    running_loss = 0.0
    for img, _ in train_loader:  # No necesitamos las etiquetas (aprendizaje no supervisado)
        img = img.to(device)

        # Forward pass
        output = model(img)
        loss = criterion(output, img)

        # Backward pass y optimización
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * img.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    historial_perdida.append(epoch_loss)
    print(f"Época [{epoch+1}/{epochs}], Pérdida (MSE): {epoch_loss:.4f}")

print("¡Entrenamiento finalizado con éxito!")

# Gráfica de la pérdida por época
plt.figure(figsize=(6, 4))
plt.plot(range(1, epochs + 1), historial_perdida, marker='o')
plt.xlabel('Época')
plt.ylabel('Pérdida (MSE)')
plt.title('Curva de entrenamiento - KMNIST')
plt.grid(True)
plt.show()


# 5. Visualización: Original | Espacio Latente | Reconstruida
test_dataset = datasets.KMNIST(
    root='./data', train=False, download=True, transform=transforms.ToTensor()
)
test_loader = DataLoader(dataset=test_dataset, batch_size=5, shuffle=True)

model.eval()
with torch.no_grad():
    images, labels = next(iter(test_loader))
    images = images.to(device)

    latent_space = model.encoder(images)                          # [Batch, 64, 1, 1]
    latent_vector = latent_space.view(latent_space.size(0), -1)   # [Batch, 64]
    reconstructed = model(images)

images = images.cpu().numpy()
latent_vector = latent_vector.cpu().numpy()
reconstructed = reconstructed.cpu().numpy()

# Nombres de las clases de KMNIST (sílabas Hiragana en romaji)
class_names = ['o', 'ki', 'su', 'tsu', 'na', 'ha', 'ma', 'ya', 're', 'wo']

fig, axes = plt.subplots(3, 5, figsize=(15, 8))

for i in range(5):
    # Fila 1: Imagen Original
    axes[0, i].imshow(images[i, 0], cmap='gray')
    axes[0, i].axis('off')
    axes[0, i].set_title(f'Original:\nHiragana "{class_names[labels[i]]}"', fontsize=10, fontweight='bold')

    # Fila 2: Espacio Latente (vector de 64 características)
    axes[1, i].bar(range(64), latent_vector[i], color='crimson', alpha=0.8)
    axes[1, i].set_xlim(0, 64)
    axes[1, i].set_title('Vector Latente (64D)', fontsize=10)
    axes[1, i].tick_params(axis='both', which='both', bottom=False, top=False, labelbottom=False)

    # Fila 3: Imagen Reconstruida
    axes[2, i].imshow(reconstructed[i, 0], cmap='gray')
    axes[2, i].axis('off')
    axes[2, i].set_title('Reconstruida', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.show()

