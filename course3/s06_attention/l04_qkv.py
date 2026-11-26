import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed


def make_qkv_layers(C, head_size):
    query = nn.Linear(C, head_size, bias=False)
    key = nn.Linear(C, head_size, bias=False)
    value = nn.Linear(C, head_size, bias=False)
    return query, key, value


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    B, T, C, head_size = 4, 8, 32, 16
    x = torch.randn(B, T, C)
    query, key, value = make_qkv_layers(C, head_size)
    q = query(x)
    k = key(x)
    v = value(x)

    print(f"x shape: {tuple(x.shape)}")
    print(f"query weight shape: {tuple(query.weight.shape)}")
    print(f"key weight shape: {tuple(key.weight.shape)}")
    print(f"value weight shape: {tuple(value.weight.shape)}")
    print(f"q shape: {tuple(q.shape)}")
    print(f"k shape: {tuple(k.shape)}")
    print(f"v shape: {tuple(v.shape)}")
    query_key_equal = torch.equal(query.weight, key.weight)
    query_value_equal = torch.equal(query.weight, value.weight)
    key_value_equal = torch.equal(key.weight, value.weight)
    print(f"query and key weights equal: {query_key_equal}")
    print(f"query and value weights equal: {query_value_equal}")
    print(f"key and value weights equal: {key_value_equal}")
    print(f"q equals k for the same x: {torch.equal(q, k)}")


if __name__ == "__main__":
    main()
