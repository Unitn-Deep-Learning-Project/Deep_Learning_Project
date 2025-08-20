# You have to write all the other required functions (taken from the notebook and/or written on your own) needed to complete the exercise.
import copy
import csv
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import torchvision
from PIL import Image
from skimage import io
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import pickle
from utils_load_data import *
from model import *
from utils_visualizations import *

def get_optimizer(model, lr, wd, momentum):
    optimizer = torch.optim.AdamW([
        {"params": model.parameters()}
    ], lr=lr, weight_decay=wd)
    return optimizer

def get_cost_function():
    cost_function = torch.nn.CrossEntropyLoss()
    return cost_function

def soft_cross_entropy(pred, soft_targets):
    log_probs = F.log_softmax(pred, dim=1)
    loss = -(soft_targets * log_probs).sum(dim=1).mean()
    return loss

def dissimilar_prompt_loss(ctx):
    prompt_embeddings = ctx.mean(dim=1)
    normed = F.normalize(prompt_embeddings, dim=1)
    sim_prompt = torch.matmul(normed, normed.T)

    # Rimuovo la diagonale
    num_prompt = sim_prompt.size(0)
    mask = ~torch.eye(num_prompt, dtype=torch.bool, device=ctx.device) # Restituisce una matrice booleana con un 0 sulla diagonale e 1 in tutti gli altri punti
    sim_values = sim_prompt[mask] # Restituisce gli elementi che non stanno sulla diagonale

    loss = ((sim_values) ** 2).mean()
    return loss
    
def training_step(e, net, data_loader, optimizer, class_index, device="cuda", lambda_diss=1.25):
    samples = 0.0
    cumulative_loss = 0.0
    cumulative_accuracy = 0.0

    # Set the network to training mode
    net.train()

    filename = 'training_loss_acc_log_' + str(e) + '.csv'
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['iteration', 'loss_cls', 'loss_div', 'loss', 'acc'])

    # Iterate over the training set
    pbar = tqdm(data_loader, desc="Training", position=0, leave=True, total=len(data_loader))
    for batch_idx, (inputs, targets) in enumerate(data_loader):
        # Load data into GPU
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward pass
        outputs = net(inputs)
        selected_outputs = outputs[:, class_index]

        # print("entropy loss: ", soft_cross_entropy(selected_outputs, targets))
        # print("dissm prompt loss: ", dissimilar_prompt_loss(net.prompt_learner.ctx))

        loss_soft_cross_entropy = soft_cross_entropy(selected_outputs, targets)
        loss_diss_prompt = dissimilar_prompt_loss(net.prompt_learner.ctx)

        # Loss computation
        loss = loss_soft_cross_entropy + lambda_diss * loss_diss_prompt

        # Backward pass
        loss.backward()

        # Parameters update
        optimizer.step()

        # Gradients reset
        optimizer.zero_grad()

        # Fetch prediction and loss value
        samples += inputs.shape[0]
        cumulative_loss += loss.item()
        _, predicted = selected_outputs.max(dim=1) # max() returns (maximum_value, index_of_maximum_value)

        # Compute training accuracy
        cumulative_accuracy += predicted.eq(targets.argmax(dim=1)).sum().item()
        acc = cumulative_accuracy / samples * 100

        log_losses_acc_training(batch_idx, loss_soft_cross_entropy.item(), loss_diss_prompt.item(), loss.item(), acc, filename)
        
        pbar.set_postfix(train_loss=loss.item(), train_acc=acc)
        pbar.update(1)

    return cumulative_loss / samples, cumulative_accuracy / samples * 100

def test_step(testing_name, net, data_loader, cost_function, class_index, device="cuda"):
    samples = 0.0
    cumulative_loss = 0.0
    cumulative_accuracy = 0.0

    all_preds = []  # Lista per raccogliere le previsioni
    all_labels = []  # Lista per raccogliere le etichette reali

    filename = 'testing_' + testing_name + '_loss_acc_log_.csv'
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['iteration', 'loss', 'acc'])

    # Set the network to evaluation mode
    net.eval()

    contig_cat2idx = {cat: idx for idx, cat in enumerate(class_index)}

    # Disable gradient computation (we are only testing, we do not want our model to be modified in this step!)
    pbar = tqdm(data_loader, desc="Testing", position=0, leave=True, total=len(data_loader))
    with torch.no_grad():
        # Iterate over the test set
        for batch_idx, (inputs, targets) in enumerate(data_loader):
            # Load data into GPU
            inputs = inputs.to(device)
            targets = torch.tensor([contig_cat2idx[t.item()] for t in targets], dtype=torch.long).to(device)

            # Forward pass
            outputs = net(inputs)
            selected_outputs = outputs[:, class_index]

            # Loss computation
            loss = cost_function(outputs, targets)

            # Fetch prediction and loss value
            samples += inputs.shape[0]
            cumulative_loss += loss.item() # Note: the .item() is needed to extract scalars from tensors
            _, predicted = selected_outputs.max(1)

            # Compute accuracy
            cumulative_accuracy += predicted.eq(targets).sum().item()
            acc = cumulative_accuracy / samples * 100

            log_losses_acc_testing(batch_idx, loss.item(), acc, filename)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())

            pbar.set_postfix(test_acc=acc)
            pbar.update(1)

    return cumulative_loss / samples, cumulative_accuracy / samples * 100, (all_preds, all_labels)

def main_cocoop(
    eval_interval=5,
    test_batch_size=100,
    train_batch_size=32,
    learning_rate=0.002,
    weight_decay=0.0005,
    momentum=0.9,
    epochs=200,
    patience=3,
    run_name="exp1",
    n_prm=4,
    n_ctx=16,
    ctx_init="",
    train_model=True
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Instantiate the network and move it to the chosen device (GPU)
    net = CoCoOpClip(classnames=CLASS_NAMES, n_prm=n_prm, n_ctx=n_ctx, ctx_init=ctx_init).to(device)

    # Create a logger for the experiment
    writer = SummaryWriter(log_dir=f"runs/{run_name}")

    # get the three datasets
    train_set, val_set, test_set = get_data(transform=net.preprocess)

    # split classes into base and novel
    base_classes, novel_classes = base_novel_categories(train_set)
    visualize_base_and_novel_classes()

    # split the three datasets
    train_base, _ = split_data(train_set, base_classes) # Dal training set ottengo tutti i dati che contengono base class
    val_base, val_novel = split_data(val_set, base_classes) # Dal validation set ottengo tutti i dati che contengono base class
    test_base, test_novel = split_data(test_set, base_classes) # Dal test set ottengo divise tutti i dati che riguardano le base e le novel class

    base_class_train_loader = torch.utils.data.DataLoader(train_base, batch_size=train_batch_size, shuffle=True, num_workers=6, collate_fn=mixup_collate)
    base_class_val_loader = torch.utils.data.DataLoader(val_base, batch_size=test_batch_size, shuffle=False, num_workers=6)
    base_class_test_loader = torch.utils.data.DataLoader(test_base, batch_size=test_batch_size, shuffle=False, num_workers=6)
    novel_class_test_loader = torch.utils.data.DataLoader(test_novel, batch_size=test_batch_size, shuffle=False, num_workers=6)

    #show_examples(False, base_class_val_loader, 10, "Pre-augmented images")
    #show_examples(True, base_class_train_loader, 10, "Post-augmente images")

    # Congeliamo tutte le parti della rete che non riguardano il PromptLearner
    print("Turning off gradients in both the image and the text encoder")
    for name, param in net.named_parameters():
        if "prompt_learner" not in name:
            param.requires_grad_(False)

    print(f"Total parameters: {sum(p.numel() for p in net.parameters()):,}")
    print(f"Total trainable parameters: {sum(p.numel() for p in net.parameters() if p.requires_grad):,}")

    # Define the cost function
    cost_function = get_cost_function()

    if train_model == True:
        # Instantiate the optimizer
        warmup_lr = 1e-5
        optimizer = get_optimizer(net, warmup_lr, weight_decay, momentum)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs-1)
        warmup_epochs = 1
        tmp_patience = patience
        
        # Computes evaluation results before training
        # print("Before training, we evaluate the model on training, validation and test set for the base classes:")

        # base_train_loss, base_train_accuracy, _ = test_step(net, base_class_train_loader, cost_function, base_classes, device)
        # base_val_loss, base_val_accuracy, _ = test_step(net, base_class_val_loader, cost_function, base_classes, device)
        # base_test_loss, base_test_accuracy, _ = test_step(net, base_class_test_loader, cost_function, base_classes, device)

        # Log to TensorBoard
        # log_values(writer, -1, base_train_loss, base_train_accuracy, "train_base")
        # log_values(writer, -1, base_val_loss, base_val_accuracy, "validation_base")
        # log_values(writer, -1, base_test_loss, base_test_accuracy, "test_base")
        #
        # print(f"\tBase: training loss {base_train_loss:.5f}, Training accuracy {base_train_accuracy:.2f}")
        # print(f"\tBase: validation loss {base_val_loss:.5f}, Validation accuracy {base_val_accuracy:.2f}")
        # print(f"\tBase: test loss {base_test_loss:.5f}, Test accuracy {base_test_accuracy:.2f}")

        best_base_val = 0.00

        # For each epoch, train the network and then compute evaluation results
        for e in range(epochs): # 0...199
            print("Epoch: ", e)
            if e == warmup_epochs: # All'epoca 1 (sarebbe la seconda) re-imposto il learning rate al vero learning rate
                for param_group in optimizer.param_groups:
                    param_group["lr"] = learning_rate

            base_train_loss, base_train_accuracy = training_step(e, net, base_class_train_loader, optimizer, base_classes, device)
            log_values(writer, e, base_train_loss, base_train_accuracy, "train_base")

            if e % eval_interval == 0:
                base_val_loss, base_val_accuracy, _ = test_step('baseVal' + str(e), net, base_class_val_loader, cost_function, base_classes, device)
                log_values(writer, e, base_val_loss, base_val_accuracy, "validation_base")

                if base_val_accuracy > best_base_val:
                    best_base_val = base_val_accuracy
                    torch.save(net.prompt_learner.state_dict(), 'prompt_learner_best_' + run_name + '.pth')
                    tmp_patience = patience
                else:
                    tmp_patience = tmp_patience - 1

                if tmp_patience <= 0:
                    print("EARLY STOPPING")
                    break

            if e >= warmup_epochs: # Uso lo scheduler solo dopo la prima epoca
                scheduler.step()

    # Carica il migliore modello
    net.prompt_learner.load_state_dict(torch.load('prompt_learner_best_' + run_name + '.pth', map_location=torch.device(device)))

    # Compute final evaluation results
    # print("After training, we evaluate the best model on training, validation and test set for the base classes:")
    #
    # # base_train_loss, base_train_accuracy, _ = test_step(net, base_class_train_loader, cost_function, base_classes, device)
    # base_val_loss, base_val_accuracy, _ = test_step('baseVal', net, base_class_val_loader, cost_function, base_classes, device)
    # base_test_loss, base_test_accuracy, (base_preds, base_labels) = test_step('baseTest', net, base_class_test_loader, cost_function, base_classes, device)
    #
    # # log_values(writer, epochs, base_train_loss, base_train_accuracy, "train_base")
    # # log_values(writer, epochs, base_val_loss, base_val_accuracy, "validation_base")
    # # log_values(writer, epochs, base_test_loss, base_test_accuracy, "test_base")
    # # print(f"\tBase: training loss {base_train_loss:.5f}, Training accuracy {base_train_accuracy:.2f}")
    # print(f"\tBase: validation loss {base_val_loss:.5f}, Validation accuracy {base_val_accuracy:.2f}")
    # print(f"\tBase: test loss {base_test_loss:.5f}, Test accuracy {base_test_accuracy:.2f}")
    #
    #
    # print("Then we test on the novel classes:")
    #
    # novel_test_loss, novel_test_accuracy, (novel_preds, novel_labels) = test_step('novelTest', net, novel_class_test_loader, cost_function, novel_classes, device)
    # print(f"\tNovel: test loss {novel_test_loss:.5f}, Test accuracy {novel_test_accuracy:.2f}")
    #
    # print(f"Base classes accuracy: {base_test_accuracy:.2f}%")
    # print(f"Novel classes accuracy: {novel_test_accuracy:.2f}%")
    # print(f"Harmonic Mean: {harmonic_mean(base_test_accuracy, novel_test_accuracy):.2f}%")

    plot_loss("./log/train_loss_epoch.csv", "./log/validation_loss_epoch.csv")
    plot_accuracy("./log/train_loss_epoch.csv", "./log/validation_loss_epoch.csv")

    with open('inference_cache.pkl', 'rb') as f:
        data = pickle.load(f)

    base_labels = data['base_labels']
    novel_labels = data['novel_labels']
    base_preds = data['base_preds']
    novel_preds = data['novel_preds']

    spider_plot(CLASS_NAMES[:51], base_labels, base_preds, "Performance Base Classes")
    spider_plot(CLASS_NAMES[51:], novel_labels, novel_preds, "Performance Novel Classes")

    plot_confusion_matrix(base_labels, base_preds, CLASS_NAMES[:51], "Base classes")
    plot_confusion_matrix(novel_labels, novel_preds, CLASS_NAMES[51:], "Novel classes")

    # show_example(train_set, "mallow", "tree mallow")
    # show_example(train_set, "watercress", "canna lily")
    # show_example(train_set, "desert-rose", "bougainvillea")
    # show_example(train_set, "cyclamen", "anthurium")
    # show_example(train_set, "pelargonium", "geranium")
    # show_example(train_set, "watercress", "geranium")
    # show_example(train_set, "hibiscus", "watercress")
    # show_example(train_set, "thorn apple", "morning glory")

    # data = {
    #     'base_labels': base_labels,
    #     'novel_labels': novel_labels,
    #     'base_preds': base_preds,
    #     'novel_preds': novel_preds
    # }
    #
    # with open('inference_cache.pkl', 'wb') as f:
    #     pickle.dump(data, f)


    writer.close() # Closes the logger

def harmonic_mean(base_accuracy, novel_accuracy):
    if base_accuracy + novel_accuracy == 0:
        return 0
    numerator = 2
    denominator = 1 / base_accuracy + 1 / novel_accuracy
    hm = numerator / denominator
    return hm

