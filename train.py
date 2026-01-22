import torch
from model import ModernBert
from masking import mask_tokens

def main():
    vocab_size = 30522
    hidden_size = 384
    num_layers = 8
    num_heads = 6
    batch_size = 4
    seq_len = 32
    steps = 500
    lr = 1e-4

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ModernBert(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr = lr)

    model.train()

    toy_data = torch.randint(0, vocab_size, (5000, seq_len)).to(device)

    for step in range(steps):
        # dummy data
        # input_ids = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)
        idx = torch.randint(0, toy_data.size(0), (batch_size, ), device = device)
        input_ids = toy_data[idx]

        masked_ids, labels = mask_tokens(input_ids, vocab_size = vocab_size)

        loss = model(masked_ids, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(f"step {step} | loss {loss.item():.4f}")

    print("Training Done!")


if __name__ == "__main__":
    main()