import torch

def mask_tokens(input_ids, vocab_size, mask_token_id = 103, mlm_prob = 0.30):

    device = input_ids.device
    labels = input_ids.clone()

    # choosing tokens to mask (bernoulli token)
    prob = torch.full(labels.shape, mlm_prob, device = device)
    masked = torch.bernoulli(prob).bool()

    # not masking special tokens
    special = (input_ids == 0) | (input_ids == 101) | (input_ids == 102)
    masked = masked & (~special)

    # labels only compute loss on masked tokens
    labels [~masked] = -100

    masked_input_ids = input_ids.clone()


    # 80% masked
    r = torch.rand(labels.shape, device = device)
    mask80 = masked & (r < 0.8)
    masked_input_ids[mask80] = mask_token_id

    # 10% random token
    mask10 = masked & (r >= 0.8) & (r < 0.9)
    random_tokens = torch.randint(0, vocab_size, labels.shape, device = device)
    masked_input_ids[mask10] = random_tokens[mask10]

    # 10% keep original

    return masked_input_ids, labels


