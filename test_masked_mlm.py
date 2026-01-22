import torch
from embeddings import TokenEmbedding
from attention import MultiHeadSelfAttention
from ffn import GeGLU
from model import ModernBert
from masking import mask_tokens

def main():
    vocab_size = 30522
    model = ModernBert(
        vocab_size=30522,
        hidden_size=384,
        num_layers=8,
        num_heads=6
    )

    input_ids = torch.randint(0, vocab_size, (2,8))
    masked_ids, labels = mask_tokens(input_ids, vocab_size = vocab_size)

    loss = model(masked_ids, labels)
    loss.backward()

    print("Loss:", loss.item())


    # x = torch.randint(0, vocab_size, (2,8))
    # mx, labels = mask_tokens(x, vocab_size = vocab_size)

    # print("input:\n", x)
    # print("masked:\n", mx)
    # print("labels:\n", labels)
    # model = ModernBert(
    #     vocab_size=30522,
    #     hidden_size=384,
    #     num_layers=8,
    #     num_heads=6
    # )

    # input_ids = torch.randint(0, 30522, (2,5))
    # labels = input_ids.clone()
    # labels [labels % 2 == 0] = -100

    # loss = model(input_ids, labels)
    # loss.backward()

    # print("Loss:", loss.item())
    
if __name__ == "__main__":
    main()