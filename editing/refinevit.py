import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class KLLoss(nn.Module):
    def __init__(self, temperature=1):
        super().__init__()
        self.temperature = temperature

    def forward(self, student_logits, teacher_logits):
        student_probs = torch.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_probs = torch.softmax(teacher_logits / self.temperature, dim=-1)
        kl_div = (self.temperature ** 2) * (
            torch.sum(
                teacher_probs * (torch.log(teacher_probs) - student_probs),
                dim=-1,
            )
        ).mean()
        return kl_div


class RefineViT(nn.Module):
    def __init__(
        self,
        projection,
        classifier,
        cloc,
        checkpoints="",
        edit_lrs=5e-4,
        max_edit_steps=100,
    ):
        super().__init__()
        self.grad_clip = 10.0
        self.max_edit_steps = max_edit_steps
        self.edit_lrs = edit_lrs
        self.cloc = cloc
        self.projection = projection
        self.classifier = classifier

        self.kl_loss = KLLoss()
        for n, p in self.classifier.named_parameters():
            p.requires_grad = False

    def forward(self, pred):
        pred_projection = self.projection(pred)
        pred_final = self.classifier(pred_projection)
        return pred_final

    def edit(self, original_representation, ablated_representation, target):
        edit_projection = copy.deepcopy(self.projection)
        opt_params = [
            {"params": p, "lr": self.edit_lrs}
            for (n, p) in edit_projection.named_parameters()
        ]
        opt_1st = torch.optim.SGD(opt_params, lr=self.edit_lrs)
        opt = torch.optim.RMSprop(opt_params, lr=self.edit_lrs)

        for edit_step in range(self.max_edit_steps):
            output_projection = edit_projection(original_representation).unsqueeze(0)
            output_final = self.classifier(output_projection)
            ablated_final = self.classifier(ablated_representation)
            cls_loss = F.cross_entropy(output_final, target)
            acc = output_final.data.max(1)[1].eq(target.data).sum().item() / target.size(0)

            kl_loss = self.kl_loss(output_final, ablated_final)
            loss = cls_loss + self.cloc * kl_loss
            if acc == 1.0 and cls_loss <= 0.01:
                break
            loss.backward()

            if edit_step == 0:
                opt_1st.step()
                opt_1st.zero_grad()
            else:
                opt.step()
                opt.zero_grad()

        return RefineViT(projection=edit_projection, classifier=self.classifier, cloc=self.cloc)
