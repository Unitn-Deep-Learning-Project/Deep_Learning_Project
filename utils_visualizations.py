import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
import torch
from sklearn.manifold import TSNE
import seaborn as sns
import pandas as pd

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

def compute_bias_stats_per_class_scalar(file_path):
    # Carica i dati
    data = torch.load(file_path)
    bias_all = data["bias"]      # shape: [N, ctx_dim]
    target_all = data["target"]  # shape: [N]

    stats = {}

    # Cicla sulle classi presenti nei dati
    for cls in torch.unique(target_all):
        mask = (target_all == cls)
        bias_cls = bias_all[mask]  # [num_samples_cls, ctx_dim]

        # Calcola media e varianza come scalari
        mean_scalar = bias_cls.mean(dim=0).mean().item()
        var_scalar = bias_cls.var(dim=0).mean().item()

        stats[int(cls.item())] = {
            "mean": mean_scalar,
            "var": var_scalar
        }

    return stats

def plot_stats_seaborn(stats, metric="mean"):
    # Trasforma il dict in DataFrame
    df = pd.DataFrame([
        {"class": cls, metric: vals[metric]}
        for cls, vals in stats.items()
    ])

    plt.figure(figsize=(15, 6))
    sns.barplot(x="class", y=metric, data=df, palette="viridis")
    plt.xlabel("Classe")
    plt.ylabel(metric.capitalize())
    plt.title(f"{metric.capitalize()} per Classe")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()


def plot_tsne_tokens_per_class(file_path, perplexity=30, random_state=42):
    import torch
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    import numpy as np

    data = torch.load(file_path)
    bias_all = data["bias"]
    target_all = data["target"]

    if hasattr(bias_all, 'cpu'):
        bias_all = bias_all.cpu().numpy()
    if hasattr(target_all, 'cpu'):
        target_all = target_all.cpu().numpy()

    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
    tokens_2d = tsne.fit_transform(bias_all)

    num_classes = len(np.unique(target_all))
    cmap = plt.get_cmap('hsv', num_classes)

    plt.figure(figsize=(8,6))
    scatter = plt.scatter(tokens_2d[:,0], tokens_2d[:,1], c=target_all, cmap=cmap, alpha=0.7)
    plt.colorbar(scatter, label='Classe')
    plt.title('t-SNE: mappa dei token prodotti dalla meta-network')
    plt.xlabel('Dimensione 1')
    plt.ylabel('Dimensione 2')
    plt.show()
