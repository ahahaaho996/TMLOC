import torch
import torch.nn as nn
import torch.nn.functional as F


# loss function
def KL(alpha, c):
    beta = torch.ones((1, c)).cuda()
    S_alpha = torch.sum(alpha, dim=1, keepdim=True)
    S_beta = torch.sum(beta, dim=1, keepdim=True)
    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
    return kl


def one_hot_encoding(y, n_class):
    encoded = []
    for label in y:
        vec = [0] * n_class
        if label != -100:
            vec[label] = 1
        encoded.append(vec)
    return torch.Tensor(encoded).to(y.device)


def ce_loss(p, alpha, c, global_step, annealing_step):
    S = torch.sum(alpha, dim=1, keepdim=True)
    E = alpha - 1
    # label = F.one_hot(p, num_classes=c)
    label = one_hot_encoding(p.long(), c)
    A = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)

    annealing_coef = min(1, global_step / annealing_step)

    alp = E * (1 - label) + 1
    B = annealing_coef * KL(alp, c)

    return (A + B)


def prototypical_contrastive_loss(features, labels, temp=0.1, eps=1e-8):
    """
    Prototypical Supervised Contrastive Loss with predefined class prototypes

    :param features: Feature tensor [batch_size, num_classes]
        (evidence values for each class)
    :param labels: Ground truth labels [batch_size]
        (class indices 0 to num_classes-1, or -100 for unknown classes)
    :param temp: Temperature parameter
    :param eps: Small epsilon for numerical stability
    :param beta: Weighting factor for uncertainty term
    :return: Contrastive loss
    """
    batch_size, num_classes = features.size()
    device = features.device

    # Filter out samples with label -100
    valid_mask = (labels != -100)
    valid_indices = torch.where(valid_mask)[0]

    # Return zero loss if no valid samples
    if len(valid_indices) == 0:
        return torch.tensor(0.0, device=device)

    # Extract valid features and labels
    valid_features = features[valid_indices]
    valid_labels = labels[valid_indices]
    valid_batch_size = valid_features.size(0)

    # Create prototype vectors
    prototypes = torch.eye(num_classes, device=device) * 100.0

    # Normalize features and prototypes
    norm_features = F.normalize(valid_features, p=2, dim=1)
    norm_prototypes = F.normalize(prototypes, p=2, dim=1)

    # Calculate similarity matrix
    similarity_matrix = torch.mm(norm_features, norm_prototypes.t()) / temp

    # Create positive sample mask
    pos_mask = torch.zeros_like(similarity_matrix)
    pos_mask[torch.arange(valid_batch_size), valid_labels] = 1.0

    # Calculate positive sample similarity
    positives = similarity_matrix * pos_mask
    numerator = positives.sum(dim=1)

    # Calculate denominator
    exp_sim = torch.exp(similarity_matrix)
    denominator = exp_sim.sum(dim=1)

    # Calculate uncertainty factor (using valid samples only)
    u = num_classes / (torch.sum(valid_features, dim=1) + num_classes)

    # Calculate loss terms
    loss_terms = - u * torch.log(numerator / (denominator + eps) + eps)
    loss = loss_terms.mean()

    return loss


def mixup_data(x, y, alpha=1.0, use_cuda=True):

    '''Compute the mixup data. Return mixed inputs, pairs of targets, and lambda'''
    if alpha > 0.:
        # lam = np.random.beta(alpha, alpha)
        beta_dist = torch.distributions.Beta(alpha, alpha)
        lam = beta_dist.sample()
    else:
        lam = 1.
    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam, index


class TMLOC(nn.Module):

    def __init__(self, classes, views, classifier_dims, lambda_epochs=1, contrastive_weight=1.0, temp=0.1):
        """
        :param classes: Number of classification categories
        :param views: Number of views
        :param classifier_dims: Dimension of the classifier
        :param annealing_epoch: KL divergence annealing epoch during training
        """
        super(TMLOC, self).__init__()
        self.views = views + 1
        self.classes = classes
        self.lambda_epochs = lambda_epochs
        classifier_dims_sum = sum(dim[0] for dim in classifier_dims)
        classifier_dims.append([classifier_dims_sum])
        self.Classifiers = nn.ModuleList([Classifier(classifier_dims[i], self.classes) for i in range(self.views)])
        self.contrastive_weight = contrastive_weight
        self.temp = temp

    def DS_Combin(self, alpha):
        """
        :param alpha: All Dirichlet distribution parameters.
        :return: Combined Dirichlet distribution parameters.
        """
        def DS_Combin_two(alpha1, alpha2):
            """
            :param alpha1: Dirichlet distribution parameters of view 1
            :param alpha2: Dirichlet distribution parameters of view 2
            :return: Combined Dirichlet distribution parameters
            """
            alpha = dict()
            alpha[0], alpha[1] = alpha1, alpha2
            b, S, E, u = dict(), dict(), dict(), dict()
            for v in range(2):
                S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
                E[v] = alpha[v]-1
                b[v] = E[v]/(S[v].expand(E[v].shape))
                u[v] = self.classes/S[v]

            # b^0 @ b^(0+1)
            bb = torch.bmm(b[0].view(-1, self.classes, 1), b[1].view(-1, 1, self.classes))
            # b^0 * u^1
            uv1_expand = u[1].expand(b[0].shape)
            bu = torch.mul(b[0], uv1_expand)
            # b^1 * u^0
            uv_expand = u[0].expand(b[0].shape)
            ub = torch.mul(b[1], uv_expand)
            # calculate C
            bb_sum = torch.sum(bb, dim=(1, 2), out=None)
            bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
            C = bb_sum - bb_diag

            # calculate b^a
            b_a = (torch.mul(b[0], b[1]) + bu + ub)/((1-C).view(-1, 1).expand(b[0].shape))
            # calculate u^a
            u_a = torch.mul(u[0], u[1])/((1-C).view(-1, 1).expand(u[0].shape))

            # calculate new S
            S_a = self.classes / u_a
            # calculate new e_k
            e_a = torch.mul(b_a, S_a.expand(b_a.shape))
            alpha_a = e_a + 1
            return alpha_a

        for v in range(len(alpha)-1):
            if v == 0:
                alpha_a = DS_Combin_two(alpha[0], alpha[1])
            else:
                alpha_a = DS_Combin_two(alpha_a, alpha[v+1])
        return alpha_a

    def forward(self, X, y, global_step):
        # Pseudo view constructing
        all_view_tensors = list(X.values())
        new_view = torch.cat(all_view_tensors, dim=1)
        X[self.views - 1] = new_view
        evidence = self.infer(X)
        loss = 0
        alpha = dict()
        for v_num in range(len(X)):
            alpha[v_num] = evidence[v_num] + 1
            loss += ce_loss(y, alpha[v_num], self.classes, global_step, self.lambda_epochs)
        alpha_a = self.DS_Combin(alpha)
        evidence_a = alpha_a - 1
        loss += ce_loss(y, alpha_a, self.classes, global_step, self.lambda_epochs)
        loss = torch.mean(loss)

        # Pseudo-unknown samples
        m = 1
        pseudo_data = dict()
        batch_size = y.size(0)

        for v_num in range(len(X)):
            for mixup_time in range(m):
                sampling_prob = 1 / (2 ** (mixup_time + 1))
                sample_size = max(1, int(batch_size * sampling_prob))
                indices = torch.randperm(batch_size)[:sample_size]

                if mixup_time == 0:
                    temp, _, _, _, _ = mixup_data(X[v_num], y, 100)
                    pseudo_data[v_num] = temp
                else:
                    temp, _, _, _, _ = mixup_data(temp, y, 100)
                    pseudo_data[v_num] = torch.cat([pseudo_data[v_num], temp[indices]], dim=0)

        # pseudo-unknown evidences
        evidence_pseudo = self.infer(pseudo_data)
        alpha_pseudo = dict()
        for v_num in range(len(X)):
            alpha_pseudo[v_num] = evidence_pseudo[v_num] + 1
        alpha_pseudo_a = self.DS_Combin(alpha_pseudo)

        S_pseudo = torch.sum(alpha_pseudo_a, dim=1, keepdim=True)
        loss_open = torch.sum(torch.digamma(S_pseudo) - torch.digamma(alpha_pseudo_a), dim=1,
                              keepdim=True).mean()

        annealing_coef = min(1, global_step / self.lambda_epochs)
        loss = loss + annealing_coef * loss_open

        # contrastive loss
        loss_contrastive = prototypical_contrastive_loss(evidence_a, y, temp=self.temp)
        loss = loss + self.contrastive_weight * loss_contrastive
        return evidence, evidence_a, loss

    def infer(self, input):
        """
        :param input: Multi-view data
        :return: evidence of every view
        """
        evidence = dict()
        for v_num in range(self.views):
            evidence[v_num] = self.Classifiers[v_num](input[v_num])
        return evidence


class Classifier(nn.Module):
    def __init__(self, classifier_dims, classes):
        super(Classifier, self).__init__()
        self.num_layers = len(classifier_dims)
        self.fc = nn.ModuleList()
        for i in range(self.num_layers-1):
            self.fc.append(nn.Linear(classifier_dims[i], classifier_dims[i+1]))
        self.fc.append(nn.Linear(classifier_dims[self.num_layers-1], classes))
        self.fc.append(nn.Softplus())

    def forward(self, x):
        h = self.fc[0](x)
        for i in range(1, len(self.fc)):
            h = self.fc[i](h)
        return h
