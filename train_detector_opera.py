import glob
import argparse
import os
import json
import pandas as pd
import numpy as np
import pickle
import inspect
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from peft import LoraConfig, PeftModel, LoraModel, LoraConfig, get_peft_model, TaskType

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModel, AutoFeatureExtractor
from pretrain_models.opera_models import Cola

import utils
import commons
import models
from cough_datasets import SERDatasets, SERDatasetsCollate

from transformers import get_linear_schedule_with_warmup

import warnings
warnings.simplefilter("ignore", UserWarning)
import subprocess, signal, sys, atexit

def print_trainable_parameters(model):
    trainable = 0
    total = 0
    for _, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"Trainable params: {trainable} | Total params: {total} | Trainable%: {100 * trainable / total:.2f}")


# =============================================================
# SECTION: Intialize Data
# =============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--init", action="store_true", default=True)
parser.add_argument("--model_name", type=str, default="wavlm_featureencoder")
parser.add_argument("--config_path", type=str, default="configs/emo_ssl.json")

args = parser.parse_args()

INIT = args.init
MODEL_NAME = args.model_name
CONFIG_PATH = args.config_path

model_dir = os.path.join("./logs", MODEL_NAME)
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

config_save_path = os.path.join(model_dir, "config.json")
if INIT:
    with open(CONFIG_PATH, "r") as f:
        data = f.read()
    with open(config_save_path, "w") as f:
        f.write(data)
else:
    with open(config_save_path, "r") as f:
        data = f.read()

config = json.loads(data)

hps = utils.HParams(**config)
hps.model_dir = model_dir

BATCH_SIZE = hps.train.batch_size
ACCUMULATION_STEP = hps.train.accumulation_steps
assert (ACCUMULATION_STEP > 0) and (BATCH_SIZE % ACCUMULATION_STEP == 0)
cur_bs = BATCH_SIZE // ACCUMULATION_STEP

tb = subprocess.Popen(
    ["/run/media/viblab/Markov2/Pras/Thesis2/.env/bin/tensorboard", "--logdir", model_dir, "--port", "6006", "--host", "0.0.0.0"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    preexec_fn=None if sys.platform == "win32" else lambda: signal.signal(signal.SIGINT, signal.SIG_IGN)
)
# =============================================================
# SECTION: Loading Data
# =============================================================
# emotions = ["Angry", "Sad", "Happy", "Surprise", "Fear", "Disgust", "Contempt", "Neutral"]
# emotion_codes = ["A", "S", "H", "U", "F", "D", "C", "N"]

df_train = pd.read_csv("data/metadata.csv.train")
df_test = pd.read_csv("data/metadata.csv.val")

filepath_col = "path_file"
cols = [filepath_col, hps.data.target_column] + [c for c in df_train.columns
                                                 if c not in [filepath_col, hps.data.target_column]]
df_train = df_train[cols]
df_test = df_test[cols]

emotion_codes_num = df_train[hps.data.target_column].unique()
print(emotion_codes_num)
class_frequencies = df_train[hps.data.target_column].value_counts().to_dict()
total_samples = len(df_train)
class_weights = {cls: total_samples / (len(emotion_codes_num) * freq) if freq !=
                 0 else 0 for cls, freq in class_frequencies.items()}
weights_list = [class_weights[cls] for cls in emotion_codes_num]
class_weights_tensor = torch.tensor(weights_list, device='cuda', dtype=torch.float)
print(class_weights_tensor)

# # =============================================================
# # SECTION: Setup Logger, Dataloader
# # =============================================================
logger = utils.get_logger(hps.model_dir)
logger.info(hps)

writer = SummaryWriter(log_dir=hps.model_dir)
writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

collate_fn = SERDatasetsCollate(hps.data.emotion_class)
train_dataset = SERDatasets(df_train.values, hps.data, train=True)
val_dataset = SERDatasets(df_test.values, hps.data, train=False)

# train_sampler = DistributedBucketSampler(train_dataset, cur_bs, [32,300,400,500,600,700,800,900,1000], num_replicas=1, rank=0, shuffle=True)
# train_loader = DataLoader(train_dataset, num_workers=28, shuffle=False, pin_memory=True, collate_fn=collate_fn, batch_sampler=train_sampler)
train_loader = DataLoader(
    train_dataset, num_workers=8, shuffle=True, batch_size=cur_bs, pin_memory=False, drop_last=True,
    collate_fn=collate_fn, persistent_workers=True, prefetch_factor=2)
val_loader = DataLoader(val_dataset, num_workers=8, shuffle=False, batch_size=hps.train.batch_size,
                        pin_memory=False, drop_last=True, collate_fn=collate_fn, persistent_workers=True, prefetch_factor=2)

# # # =============================================================
# # # SECTION: Setup Logger, Dataloader
# # # =============================================================
logger.info(f"======================================")
logger.info(f"✨ Loss: {hps.train.loss_function}")
logger.info(f"✨ Use Between Class Training: {hps.data.mix_audio}")
logger.info(f"✨ Use Mean STD Norm: {hps.data.mean_std_norm}")
logger.info(f"✨ Use Augment: {hps.data.augment_data}")
logger.info(f"✨ Use Rawboost Augment: {hps.data.augment_rawboost}")
logger.info(f"✨ Padding Type: {hps.data.pad_types}")
logger.info(f"✨ Using Pooling Model: {hps.model.pooling_model}")
logger.info(f"======================================")

epoch_str = 1
global_step = 0
num_training_steps = len(train_loader) * 20
num_warmup_steps = int(0.01 * num_training_steps)  # 5% warmup
print(num_warmup_steps)

pool_net = getattr(models, hps.model.pooling_model)
pool_model = pool_net(hps.model.feature_dim, **hps.model).cuda()
for param in pool_model.opera_model.parameters():
    param.requires_grad = False

optimizer_p = torch.optim.AdamW(pool_model.parameters(), hps.train.learning_rate,
                                betas=hps.train.betas, eps=hps.train.eps)
scheduler_p = get_linear_schedule_with_warmup(
    optimizer_p, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

class_code_pool_net = inspect.getsource(pool_net)
with open(f'{hps.model_dir}/model_net.py.bak', 'w') as f:
    f.write("import torch\nimport torch.nn as nn\n\n")
    f.write(class_code_pool_net)

# =============================================================
# SECTION: Setup Logger, Dataloader
# =============================================================
best_lost = np.inf
patience_val = []

try:
    _, _, _, _, epoch_str = utils.load_checkpoint(
        utils.latest_checkpoint_path(hps.model_dir, "pool_*.pth"),
        pool_model,
        optimizer_p,
        scheduler_p,
    )

    epoch_str += 1
    global_step = (epoch_str - 1) * len(train_loader)
    with open(os.path.join(hps.model_dir, "traindata.pickle"), 'rb') as handle:
        traindata = pickle.load(handle)
        best_lost = traindata['best_lost']
        patience_val = traindata['patience_val']
except Exception as e:
    print(e)

optimizer_p.zero_grad(set_to_none=True)
# =============================================================
# SECTION: Train Epoch
# =============================================================
for epoch in range(epoch_str, hps.train.epochs + 1):
    pool_model.train()
    batch_cnt = 0

    for batch_idx, (audio, attention_masks, emo_id) in enumerate(tqdm(train_loader)):
        audio = audio.cuda(non_blocking=True).float().squeeze(1)
        attention_masks = attention_masks.cuda(non_blocking=True).float()
        emo_id = emo_id.cuda(non_blocking=True).float()

        out_model = pool_model(audio)
        loss = utils.many_loss_category(out_model, emo_id, loss_type=hps.train.loss_function,
                                        weights=class_weights_tensor, model=pool_model)
        loss_gs = loss
        loss_g = sum(loss_gs) / ACCUMULATION_STEP
        loss_g.backward()

        grad_norm1 = commons.clip_grad_value_(pool_model.parameters(), None)
        if (batch_cnt + 1) % ACCUMULATION_STEP == 0 or (batch_cnt + 1) == len(train_loader):
            optimizer_p.step()
            scheduler_p.step()
            optimizer_p.zero_grad(set_to_none=True)

        batch_cnt = batch_cnt + 1
        if batch_idx % hps.train.log_interval == 0:
            scalar_dict = {
                "loss/g/total": loss_g,
                "learning_rate/2": scheduler_p.get_last_lr()[0],
                "grad_norm/1": grad_norm1,
            }

            scalar_dict.update(
                {"loss/g/{}".format(i): v for i, v in enumerate(loss_gs)}
            )

            utils.summarize(
                writer=writer,
                global_step=global_step,
                scalars=scalar_dict,
            )

        global_step += 1

    pool_model.eval()
    losses_tot = []
    with torch.no_grad():
        for batch_idx, (audio, attention_masks, emo_id) in enumerate(tqdm(val_loader)):
            audio = audio.cuda(non_blocking=True).float().squeeze(1)
            attention_masks = attention_masks.cuda(non_blocking=True).float()
            emo_id = emo_id.cuda(non_blocking=True).float()

            out_model = pool_model(audio)
            loss = utils.many_loss_category(out_model, emo_id, loss_type=hps.train.loss_function,
                                            weights=class_weights_tensor, model=pool_model)
            loss_gs = loss
            loss_g = sum(loss_gs)
            if batch_idx == 0:
                losses_tot = loss_gs
            else:
                losses_tot = [x + y for (x, y) in zip(losses_tot, loss_gs)]

    losses_tot = [x / len(val_loader) for x in losses_tot]
    loss_tot = sum(losses_tot)  # torch.mean(torch.tensor(losses_tot)) #sum(losses_tot)
    scalar_dict = {"loss/g/total": loss_tot}
    scalar_dict.update({"loss/g/{}".format(i): v for i, v in enumerate(losses_tot)})
    utils.summarize(
        writer=writer_eval, global_step=global_step, scalars=scalar_dict
    )

    pool_model.train()
    # scheduler_p.step()
    if loss_tot < best_lost and loss_tot > 0:
        logger.info(f"Get Best New Validation!!!!")
        best_lost = loss_tot
        patience_val = []

        utils.save_checkpoint(
            pool_model, optimizer_p, scheduler_p,
            hps.train.learning_rate, epoch,
            os.path.join(hps.model_dir, "best_pool.pth"))
    else:
        patience_val.append(1)
        logger.info(f"Patience: {len(patience_val)}")
        if epoch > 3 and len(patience_val) >= 2:
            new_lr = hps.train.learning_rate * (0.9 ** ((epoch - 3) // 1))
            for param_group in optimizer_p.param_groups:
                param_group['lr'] = new_lr
        if len(patience_val) > 3:
            break

    logger.info("====> Epoch: {}".format(epoch))
    if epoch % 1 == 0:
        utils.save_checkpoint(
            pool_model, optimizer_p, scheduler_p,
            hps.train.learning_rate, epoch,
            os.path.join(hps.model_dir, "pool_{}.pth".format(epoch)))
        with open(os.path.join(hps.model_dir, "traindata.pickle"), 'wb') as handle:
            pickle.dump({
                "best_lost": best_lost,
                "patience_val": patience_val
            }, handle, protocol=pickle.HIGHEST_PROTOCOL)


# ######################################################################
# #
# # Metric Best Model
# #
# ######################################################################
_, _, _, _, epoch_str = utils.load_checkpoint(
    os.path.join(hps.model_dir, "best_pool.pth"),
    pool_model,
    optimizer_p,
    scheduler_p,
)

pool_model.eval()
y_cat = []
pred_cat = []
ccc_totloss = []
with torch.no_grad():
    for batch_idx, (audio, attention_masks, emo_id) in enumerate(tqdm(val_loader)):
        audio = audio.cuda(non_blocking=True).float().squeeze(1)
        attention_masks = attention_masks.cuda(non_blocking=True).float()
        emo_id = emo_id.cuda(non_blocking=True).float()

        out_model = pool_model(audio)
        emo_id = np.argmax(emo_id.cpu().detach().numpy(), axis=-1)
        y_cat.append(emo_id)
        pred_cat.append(np.argmax(out_model.cpu().detach().numpy(), axis=-1))

y_cat = torch.from_numpy(np.hstack(y_cat).reshape(-1)).cpu().numpy()
pred_cat = torch.from_numpy(np.hstack(pred_cat).reshape(-1)).cpu().numpy()

f1_micro = f1_score(y_cat, pred_cat, average='micro')
f1_macro = f1_score(y_cat, pred_cat, average='macro')
accuracy = accuracy_score(y_cat, pred_cat)

cm = confusion_matrix(y_cat, pred_cat)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")  # , xticklabels=emotions, yticklabels=emotions)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig(f"{model_dir}/result_cm.png")

with open(f"{model_dir}/result_summary.txt", "w") as file:
    file.write(f"Leaderboard \n")
    file.write(f"Now -> {f1_micro:.2f}; {f1_macro:.2f} | {accuracy:.2f}")

utils.plot_loss_from_tensorboard(
    best_lost,
    train_log_dir=hps.model_dir,
    val_log_dir=os.path.join(hps.model_dir, "eval"), save_path=f"{model_dir}/result_loss.png"
)

# Cleanup
patterns = ['pool_*.pth', 'reg_*.pth', 'ssl_*.pth']
for pattern in patterns:
    search_pattern = os.path.join(model_dir, pattern)
    files = glob.glob(search_pattern)

    for file_path in files:
        try:
            os.remove(file_path)
        except Exception as e:
            print(f"Error deleting {file_path}: {e}")

print(f"Saved In: {model_dir}")
def cleanup():
    if tb.poll() is None:
        tb.terminate()
        try:
            tb.wait(timeout=3)
        except subprocess.TimeoutExpired:
            tb.kill()

atexit.register(cleanup)
cleanup()