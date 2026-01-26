import torch
import sys
import os

# Ensure we can import from the repo root
sys.path.append(os.getcwd())

from HYPIR.utils.common import make_tiled_fn

def test_tiled_fn():
    print("Testing make_tiled_fn...")
    # Create a 1x1x16x16 tensor with values 0..255
    H, W = 16, 16
    x = torch.arange(H*W, dtype=torch.float32).reshape(1, 1, H, W)

    # Define a function that doubles the input
    def process(t):
        return t * 2

    # Run with sequential processing (batch_size=1)
    print("Running sequential processing...")
    tiled_process_seq = make_tiled_fn(
        process,
        size=4,
        stride=4,
        scale_type="up",
        scale=1,
        progress=False,
        desc="Sequential Test",
        tile_batch_size=1
    )
    out_seq = tiled_process_seq(x)
    expected = x * 2

    if torch.allclose(out_seq, expected):
        print("Sequential processing passed.")
    else:
        print("Sequential processing FAILED.")
        return

    # Run with batched processing (batch_size=4)
    print("Running batched processing (bs=4)...")
    tiled_process_batched = make_tiled_fn(
        process,
        size=4,
        stride=4,
        scale_type="up",
        scale=1,
        progress=False,
        desc="Batched Test",
        tile_batch_size=4
    )
    out_batched = tiled_process_batched(x)

    if torch.allclose(out_batched, expected):
        print("Batched processing passed.")
    else:
        print("Batched processing FAILED.")
        print("Max diff:", (out_batched - expected).abs().max())

    # Test with batch > 1 input
    print("Running multi-image batch test...")
    x2 = torch.cat([x, x], dim=0) # 2 images
    out_batched_2 = tiled_process_batched(x2)
    expected_2 = torch.cat([expected, expected], dim=0)

    if torch.allclose(out_batched_2, expected_2):
        print("Multi-image batched processing passed.")
    else:
        print("Multi-image batched processing FAILED.")
        print("Shape out:", out_batched_2.shape)
        print("Shape expected:", expected_2.shape)


if __name__ == "__main__":
    test_tiled_fn()
