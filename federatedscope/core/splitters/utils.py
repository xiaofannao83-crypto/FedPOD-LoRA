import numpy as np


def _split_according_to_prior(label, client_num, prior):
    assert client_num == len(prior)
    classes = len(np.unique(label))
    assert classes == len(np.unique(np.concatenate(prior, 0)))

    # counting
    frequency = np.zeros(shape=(client_num, classes))
    for idx, client_prior in enumerate(prior):
        for each in client_prior:
            frequency[idx][each] += 1
    sum_frequency = np.sum(frequency, axis=0)

    idx_slice = [[] for _ in range(client_num)]
    for k in range(classes):
        idx_k = np.where(label == k)[0]
        np.random.shuffle(idx_k)
        nums_k = np.ceil(frequency[:, k] / sum_frequency[k] *
                         len(idx_k)).astype(int)
        while len(idx_k) < np.sum(nums_k):
            random_client = np.random.choice(range(client_num))
            if nums_k[random_client] > 0:
                nums_k[random_client] -= 1
        assert len(idx_k) == np.sum(nums_k)
        idx_slice = [
            idx_j + idx.tolist() for idx_j, idx in zip(
                idx_slice, np.split(idx_k,
                                    np.cumsum(nums_k)[:-1]))
        ]

    for i in range(len(idx_slice)):
        np.random.shuffle(idx_slice[i])
    return idx_slice


def _rebalance_label_distribution(idx_slice, label, rebalance_ratio=0.5):
    """Rebalance label distribution across clients after Dirichlet split.

    For each label class, transfer excess samples from over-represented
    clients to under-represented clients, controlled by rebalance_ratio.

    Args:
        idx_slice: List of sample index lists, one per client.
        label: np.array of labels for all samples.
        rebalance_ratio: float in [0, 1]. 0 = no rebalancing (keep Dirichlet
            skew), 1 = fully balanced (each client gets 1/N of each label).
    """
    if rebalance_ratio <= 0.0:
        return idx_slice

    client_num = len(idx_slice)
    classes = np.unique(label)
    total_num = sum(len(x) for x in idx_slice)
    if client_num == 0 or total_num == 0:
        return idx_slice

    for k in classes:
        # Get global indices of samples with label k
        all_idx_k = set(np.where(label == k)[0].tolist())

        # Current count of label k per client
        client_counts = []
        client_indices_k = []  # local indices within each client's list
        for c in range(client_num):
            indices_k = [i for i, idx in enumerate(idx_slice[c])
                         if idx in all_idx_k]
            client_indices_k.append(indices_k)
            client_counts.append(len(indices_k))

        total_k = sum(client_counts)
        target_per_client = total_k / client_num

        # Calculate transfer amounts
        # For each client, compute how many samples to donate/receive
        for c in range(client_num):
            excess = client_counts[c] - target_per_client
            if excess > 0:
                # Transfer rebalance_ratio of the excess
                transfer_num = int(round(excess * rebalance_ratio))
                if transfer_num <= 0:
                    continue

                # Find receivers (clients with deficit of label k)
                receivers = [r for r in range(client_num)
                             if client_counts[r] < target_per_client]
                if not receivers:
                    break

                # Distribute transfer_num among receivers proportionally
                deficits = [max(0, target_per_client - client_counts[r])
                            for r in receivers]
                total_deficit = sum(deficits)
                if total_deficit <= 0:
                    break

                # Pick samples to transfer (random selection from this label)
                transfer_local_indices = np.random.choice(
                    client_indices_k[c],
                    size=min(transfer_num, len(client_indices_k[c])),
                    replace=False
                )
                transfer_local_indices = sorted(transfer_local_indices,
                                                reverse=True)
                transfer_global_indices = [idx_slice[c][i]
                                          for i in transfer_local_indices]

                # Remove from donor
                for i in transfer_local_indices:
                    idx_slice[c].pop(i)
                client_counts[c] -= len(transfer_global_indices)

                # Distribute to receivers proportionally by deficit
                remaining = len(transfer_global_indices)
                for ri, r in enumerate(receivers):
                    if remaining <= 0:
                        break
                    if ri == len(receivers) - 1:
                        share = remaining
                    else:
                        share = min(remaining,
                                    int(round(deficits[ri] / total_deficit
                                              * len(transfer_global_indices))))
                    if share <= 0:
                        continue
                    idx_slice[r].extend(transfer_global_indices[:share])
                    transfer_global_indices = transfer_global_indices[share:]
                    client_counts[r] += share
                    remaining -= share

    for i in range(len(idx_slice)):
        np.random.shuffle(idx_slice[i])
    return idx_slice


def _rebalance_client_sizes(idx_slice):
    """Rebalance sample counts across clients with a light-touch transfer.

    The Dirichlet split keeps label skew, but the final client sizes can still
    differ a lot. This post-processing step moves a small number of samples
    from clients with excess samples to clients with a deficit, so the total
    number of samples per client stays closer to uniform.
    """
    client_num = len(idx_slice)
    total_num = sum(len(x) for x in idx_slice)
    if client_num == 0 or total_num == 0:
        return idx_slice

    target_sizes = [total_num // client_num] * client_num
    for i in range(total_num % client_num):
        target_sizes[i] += 1

    cur_sizes = [len(x) for x in idx_slice]
    donors = [i for i in range(client_num) if cur_sizes[i] > target_sizes[i]]
    receivers = [i for i in range(client_num) if cur_sizes[i] < target_sizes[i]]

    while donors and receivers:
        donor = max(donors, key=lambda i: cur_sizes[i] - target_sizes[i])
        receiver = max(receivers, key=lambda i: target_sizes[i] - cur_sizes[i])

        donate_num = min(cur_sizes[donor] - target_sizes[donor],
                         target_sizes[receiver] - cur_sizes[receiver])
        if donate_num <= 0:
            break

        transfer_indices = np.random.choice(len(idx_slice[donor]),
                                            size=donate_num,
                                            replace=False)
        transfer_indices = sorted(transfer_indices, reverse=True)
        transferred = [idx_slice[donor][i] for i in transfer_indices]
        for i in transfer_indices:
            idx_slice[donor].pop(i)
        idx_slice[receiver].extend(transferred)

        cur_sizes[donor] -= donate_num
        cur_sizes[receiver] += donate_num

        donors = [i for i in range(client_num) if cur_sizes[i] > target_sizes[i]]
        receivers = [i for i in range(client_num) if cur_sizes[i] < target_sizes[i]]

    for i in range(len(idx_slice)):
        np.random.shuffle(idx_slice[i])
    return idx_slice


import logging as _logging
_logger = _logging.getLogger(__name__)


def dirichlet_distribution_noniid_slice(label,
                                        client_num,
                                        alpha,
                                        min_size=1,
                                        prior=None,
                                        rebalance_ratio=0.0):
    r"""Get sample index list for each client from the Dirichlet distribution.
    https://github.com/FedML-AI/FedML/blob/master/fedml_core/non_iid
    partition/noniid_partition.py

    Arguments:
        label (np.array): Label list to be split.
        client_num (int): Split label into client_num parts.
        alpha (float): alpha of LDA.
        min_size (int): min number of sample in each client
    Returns:
        idx_slice (List): List of splited label index slice.
    """
    if len(label.shape) != 1:
        raise ValueError('Only support single-label tasks!')

    if prior is not None:
        return _split_according_to_prior(label, client_num, prior)

    num = len(label)
    classes = len(np.unique(label))
    assert num > client_num * min_size, f'The number of sample should be ' \
                                        f'greater than' \
                                        f' {client_num * min_size}.'
    size = 0
    while size < min_size:
        idx_slice = [[] for _ in range(client_num)]
        for k in range(classes):
            # for label k
            idx_k = np.where(label == k)[0]
            np.random.shuffle(idx_k)
            prop = np.random.dirichlet(np.repeat(alpha, client_num))
            # prop = np.array([
            #    p * (len(idx_j) < num / client_num)
            #    for p, idx_j in zip(prop, idx_slice)
            # ])
            # prop = prop / sum(prop)
            prop = (np.cumsum(prop) * len(idx_k)).astype(int)[:-1]
            idx_slice = [
                idx_j + idx.tolist()
                for idx_j, idx in zip(idx_slice, np.split(idx_k, prop))
            ]
            size = min([len(idx_j) for idx_j in idx_slice])

    idx_slice = _rebalance_client_sizes(idx_slice)
    idx_slice = _rebalance_label_distribution(idx_slice, label,
                                              rebalance_ratio)

    # Log label distribution per client for verification
    classes = np.unique(label)
    for c in range(client_num):
        counts = {int(k): int(sum(1 for idx in idx_slice[c] if label[idx] == k))
                  for k in classes}
        _logger.info(f'[Dirichlet split] Client {c}: {len(idx_slice[c])} samples, '
                     f'label distribution: {counts}')
    if rebalance_ratio > 0:
        _logger.info(f'[Dirichlet split] Rebalance applied with ratio={rebalance_ratio}')

    return idx_slice
