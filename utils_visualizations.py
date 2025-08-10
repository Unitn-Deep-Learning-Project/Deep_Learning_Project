import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
import csv
import pickle

def show_examples(dataloader, num_examples=10, title="Example Images"):
    # Salva le classi uniche che abbiamo già trovato
    unique_classes = set()
    images_to_show = []
    labels_to_show = []

    # Itera sui batch finché non troviamo almeno num_examples classi diverse
    for images, labels in dataloader:
        # Aggiungi solo immagini di classi che non abbiamo già mostrato
        for i in range(len(images)):
            label = labels[i].item()
            if label not in unique_classes:
                unique_classes.add(label)
                images_to_show.append(images[i])
                labels_to_show.append(label)

            # Fermati se hai trovato il numero di esempi richiesti
            if len(unique_classes) >= num_examples:
                break
        if len(unique_classes) >= num_examples:
            break

    # Imposta il numero di colonne per visualizzare le immagini in una griglia
    num_columns = 5
    num_rows = 2  # visto che vogliamo 10 immagini

    # Imposta la dimensione del grafico
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(15, 6))

    # Appiattisci l'array di assi per un facile accesso
    axes = axes.ravel()

    # Mostra il titolo generale della figura
    fig.suptitle(title, fontsize=16)

    # Mostra le immagini e le etichette
    for i in range(num_examples):
        image = images_to_show[i].cpu().numpy().transpose((1, 2, 0))  # Converte da (C, H, W) a (H, W, C)
        image = np.clip(image, 0, 1)  # Assicurati che l'immagine sia nel range [0, 1]
        axes[i].imshow(image)
        axes[i].set_title(f'Class: {labels_to_show[i]}')  # Mostra la classe dell'immagine
        axes[i].axis('off')  # Disabilita gli assi

    plt.tight_layout()
    plt.subplots_adjust(top=0.85)  # Regola per evitare sovrapposizioni con il titolo
    plt.show()
    
    
def plot_confusion_matrix(all_labels, all_preds, class_names, title):
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calcola la confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Visualizza la confusion matrix con seaborn
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix: ' + title)
    plt.show()
    
def log_losses_acc(iter, loss, acc, filename='loss_log.csv'):
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([iter, loss, acc])