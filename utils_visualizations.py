import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
import torch
import csv
from utils_load_data import CLASS_NAMES

def show_examples(isTrainSet, dataloader, num_examples=10, title="Example Images"):
    # Salva le classi uniche che abbiamo già trovato
    unique_classes = set()
    images_to_show = []
    labels_to_show = []

    # Itera sui batch finché non troviamo almeno num_examples classi diverse
    for images, labels in dataloader:
        # Aggiungi solo immagini di classi che non abbiamo già mostrato
        for i in range(len(images)):
            label = None
            if isTrainSet == True:
                label = torch.argmax(labels[i]).item()
            else:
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

def show_example(dataset, first_class_name, second_class_name):
    # La lista dei nomi delle classi è in dataset.classes
    class_names = CLASS_NAMES

    try:
        first_class_idx = class_names.index(first_class_name)
        second_class_idx = class_names.index(second_class_name)
    except ValueError:
        print("Errore: nome classe non trovato in class_names.")
        return

    first_img = None
    second_img = None

    for img, label in dataset:
        # label in OxfordFlowers102 parte da 0, mentre in alcuni casi parte da 1, controlla
        # Qui assumiamo label parte da 0
        if label == first_class_idx and first_img is None:
            first_img = img
        if label == second_class_idx and second_img is None:
            second_img = img
        if first_img is not None and second_img is not None:
            break

    if first_img is None or second_img is None:
        print("Errore: non sono state trovate immagini per una o entrambe le classi.")
        return

    # Se è un tensore, convertilo a numpy per matplotlib, e gestisci i canali
    if torch.is_tensor(first_img):
        first_img = first_img.permute(1, 2, 0).numpy()
    if torch.is_tensor(second_img):
        second_img = second_img.permute(1, 2, 0).numpy()

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(first_img)
    plt.title(first_class_name)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(second_img)
    plt.title(second_class_name)
    plt.axis('off')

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

def log_losses_acc_training(iter, loss_cls_val, loss_div_val, loss, acc, filename='loss_log.csv'):
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([iter, loss_cls_val, loss_div_val, loss, acc])

def log_losses_acc_testing(iter, loss, acc, filename='loss_log.csv'):
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([iter, loss, acc])