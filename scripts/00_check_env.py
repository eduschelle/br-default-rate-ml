"""
STEP 1 checkpoint — verify PyTorch sees the GPU, and learn the core objects.

Run:  python scripts/00_check_env.py

This is also a tiny PyTorch primer. Three ideas you must internalize:

  * TENSOR  — an n-dimensional array (like numpy) that ALSO remembers how it
              was computed, so gradients can flow back through it.
  * DEVICE  — tensors live either on the CPU or the GPU ("cuda"). Math only
              happens between tensors on the SAME device. Moving data to the
              GPU has a cost, so we move once and compute a lot.
  * AUTOGRAD— if a tensor has requires_grad=True, PyTorch records every op into
              a graph; calling .backward() walks that graph and fills each
              tensor's .grad with d(output)/d(tensor). That is the whole engine
              behind training — no manual calculus.
"""

import torch


def main() -> None:
    print(f"torch version      : {torch.__version__}")
    print(f"CUDA available     : {torch.cuda.is_available()}")
    print(f"CUDA (build) version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU                : {torch.cuda.get_device_name(0)}")
        cap = torch.cuda.get_device_capability(0)
        print(f"Compute capability : sm_{cap[0]}{cap[1]}  (Blackwell RTX 50xx = sm_120)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device       : {device}")

    # --- Autograd in 6 lines: fit y = 2x by gradient descent on one weight ---
    # We *know* the answer is w=2; watch autograd discover it.
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    y = 2.0 * x                                   # the truth we want to learn
    w = torch.tensor([0.0], device=device, requires_grad=True)  # start wrong

    for step in range(50):
        pred = w * x                              # forward pass (graph recorded)
        loss = ((pred - y) ** 2).mean()           # mean squared error
        loss.backward()                           # autograd fills w.grad
        with torch.no_grad():                     # don't record the update itself
            w -= 0.1 * w.grad                     # gradient-descent step
            w.grad.zero_()                        # grads accumulate; reset them

    print(f"learned w          : {w.item():.4f}  (target 2.0)")
    print("If that printed ~2.0 on the right device, your stack works. [OK]")


if __name__ == "__main__":
    main()
