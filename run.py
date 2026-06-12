import random
import sys
import argparse
import os

import pandas as pd
import numpy as np
from classifier import classifier_vitb
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import models as models
from editing.refinevit import RefineViT
from editing.utils import AverageMeter, CompleteLogger

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class ProjectionLinear(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(dim))

    def forward(self, x):
        return self.linear(x)


class BaseTrainer:
    def __init__(
        self,
        editing_index,
        edited_model,
        editing_repre,
        editing_ablated_repre,
        editing_label_correct,
        eidting_label_wrong,
        sensitive_repre,
        sensitive_labels,
        logger,
    ):
        super().__init__()
        self.editing_index = editing_index
        self.edited_model = edited_model
        self.editing_repre = editing_repre
        self.editing_ablated_repre = editing_ablated_repre
        self.editing_label_correct = editing_label_correct
        self.eidting_label_wrong = eidting_label_wrong
        self.sensitive_repre = sensitive_repre
        self.sensitive_labels = torch.from_numpy(sensitive_labels)
        self.logger = logger

    def run(self, online=False):
        sr = AverageMeter("sr", ":3.5f")
        gr = AverageMeter("gr", ":3.5f")
        lr = AverageMeter("lr", ":3.5f")

        for index in self.editing_index:
            sr_i, gr_i, lr_i = self.edit_step_val(index)
            sr.update(sr_i, 1)
            lr.update(lr_i, 1)
            gr.update(gr_i, 1)
        print(
            "* sr {sr.avg:.3f} gr {gr.avg:.5f} lr {lr.avg:.5f}  ".format(
                sr=sr, gr=gr, lr=lr
            )
        )
        return sr, gr, lr

    def edit_step_val(self, index):
        original_repre = self.editing_repre[index]
        ablated_repre = self.editing_ablated_repre[index]
        target = torch.tensor([self.editing_label_correct], dtype=torch.long).to(device)

        edited_model = self.edited_model.edit(original_repre, ablated_repre, target)
        with torch.no_grad():
            output = edited_model(original_repre)
            edited_preds = output.data.max(0)[1]
            sr = edited_preds.eq(target.data).sum().item() * 100

            output_editing = edited_model(self.editing_repre).detach().cpu()
            pred_editing = output_editing.topk(1, 1, True, True)[1].t()
            gr = (pred_editing == self.editing_label_correct).sum().item() / pred_editing.size()[1] * 100

            output_sensitive = edited_model(self.sensitive_repre).detach().cpu()
            pred_sensitive = output_sensitive.topk(1, 1, True, True)[1].t()
            lr = (pred_sensitive == self.sensitive_labels).sum().item() / pred_sensitive.size()[1] * 100

        return sr, gr, lr


def select_data(classifier, representation, label):
    output = classifier(representation).detach().cpu()
    pred = output.topk(1, 1, True, True)[1].t()[0]
    index = torch.nonzero(pred != label, as_tuple=True)[0].numpy()
    return index


def generate_teacher(file_path, attns, mlps, index):
    df = pd.read_csv(file_path)
    n = len(attns)
    hidden_dim = attns.shape[-1]
    teacher = []
    for i in range(n):
        if i in index:
            df_tmp = df.sort_values(by=f"diff_{i+1}", ascending=False).head(15)
            df_tmp = df_tmp[df_tmp[f"diff_{i+1}"] > 0.001]
            df_dict = [(row[0], row[1]) for row in df_tmp.itertuples(index=False)]
            attn_tmp = np.expand_dims(attns[i], axis=0)
            mlp_tmp = np.expand_dims(mlps[i], axis=0)
            for position in df_dict:
                layer, head = position
                attn_tmp[:, layer, head, :] = 0
            repre_tmp = attn_tmp.sum(axis=(1, 2)) + mlp_tmp.sum(axis=1)
        else:
            repre_tmp = [[0] * hidden_dim]
        teacher.append(repre_tmp)
    return torch.from_numpy(np.concatenate(teacher, axis=0)).to(torch.float).to(device)


def main(args: argparse.Namespace):
    ranges = [args.cloc]
    edit_lrs = args.lr
    max_edit_steps = args.steps
    name = f"REFINE_KL_cloc_{str(ranges[0])}_lr_{str(edit_lrs)}_steps_{str(max_edit_steps)}"
    logger = CompleteLogger(args.log, args.phase, name=name)

    print(args)
    if args.seed is not None:
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        cudnn.deterministic = True
    cudnn.benchmark = True

    classifier = classifier_vitb()
    classifier.load_from(args.model_weights)
    classifier = classifier.to(device)

    input_dir = "./data_checkpoint"
    dataset = "natural_images"
    model = "vit_b_16_224_1k"

    with open(os.path.join(input_dir, f"sensitive_images_mlp_{model}.npy"), "rb") as f:
        mlps_sensitive = np.load(f)
    with open(os.path.join(input_dir, f"sensitive_images_attn_{model}.npy"), "rb") as f:
        attns_sensitive = np.load(f)
    with open(os.path.join(input_dir, f"sensitive_images_labels.npy"), "rb") as f:
        labels_senstive = np.load(f)

    hidden_dim = attns_sensitive.shape[-1]
    sensitive_repre = torch.from_numpy(attns_sensitive.sum(axis=(1, 2)) + mlps_sensitive.sum(axis=1)).to(device)

    sub_classes = os.listdir(args.root)
    sr = AverageMeter("sr", ":3.5f")
    gr = AverageMeter("gr", ":3.5f")
    lr = AverageMeter("lr", ":3.5f")

    for sub_class in sub_classes:
        print("class: " + sub_class)
        label = sub_class.split("_")[0]
        label_true = int(sub_class.split("_")[0])
        label_wrong = int(sub_class.split("_")[1])

        with open(os.path.join(input_dir, f"{dataset}_{label}_attn_{model}.npy"), "rb") as f:
            attns = np.load(f)
        with open(os.path.join(input_dir, f"{dataset}_{label}_mlp_{model}.npy"), "rb") as f:
            mlps = np.load(f)
        editing_repre = torch.from_numpy(attns.sum(axis=(1, 2)) + mlps.sum(axis=1)).to(device)

        editing_index = select_data(classifier=classifier, representation=editing_repre, label=label_true)

        editing_ablated_repre = generate_teacher(
            file_path=f"./result/natural_images/correct_label_{label}_NEW.csv",
            attns=attns,
            mlps=mlps,
            index=editing_index,
        )

        for clo in ranges:
            print(f"clo: {clo}")
            projection = ProjectionLinear(dim=hidden_dim).to(device)
            edited_model = RefineViT(
                projection=projection,
                classifier=classifier,
                cloc=clo,
                edit_lrs=edit_lrs,
                max_edit_steps=max_edit_steps,
            )
            trainer = BaseTrainer(
                editing_index=editing_index,
                edited_model=edited_model,
                editing_repre=editing_repre,
                editing_ablated_repre=editing_ablated_repre,
                editing_label_correct=label_true,
                eidting_label_wrong=label_wrong,
                sensitive_repre=sensitive_repre,
                sensitive_labels=labels_senstive,
                logger=logger,
            )
            sr_tmp, gr_tmp, lr_tmp = trainer.run()
            sr.combine(sr_tmp)
            gr.combine(gr_tmp)
            lr.combine(lr_tmp)

    print(
        "* sr {sr.avg:.3f} gr {gr.avg:.5f} lr {lr.avg:.5f}  ".format(
            sr=sr, gr=gr, lr=lr
        )
    )
    logger.close()


if __name__ == "__main__":
    architecture_names = sorted(
        name
        for name in models.__dict__
        if name.islower() and not name.startswith("__") and callable(models.__dict__[name])
    )

    parser = argparse.ArgumentParser(description="RefineViT editing on natural images")
    parser.add_argument("--root", metavar="DIR", default="./data/Natural_Image_Subset",
                        help="root directory of the natural image subset dataset")
    parser.add_argument(
        "--model-weights",
        default="./pretrained/ViT_B_16_224.npz",
        help="path to ViT-B/16 .npz weights (download from google-research/vision_transformer)",
    )
    parser.add_argument(
        "-a", "--arch", metavar="ARCH", default="vit_b_16_224_1k",
        choices=architecture_names,
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--log", type=str, default="./log/natural")
    parser.add_argument(
        "--phase", type=str, default="test", choices=["train", "test"]
    )
    parser.add_argument("--cloc", default=1e2, type=int)
    parser.add_argument("--lr", default=2e-5, type=float)
    parser.add_argument("--steps", default=50, type=int)

    args = parser.parse_args()
    main(args)
