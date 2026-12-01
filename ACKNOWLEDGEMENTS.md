# Acknowledgements

## Original algorithm and reference implementation

This project is a CPU/GPU reproduction of **e-means**, developed at Meta FAIR
and integrated into FAISS.

Reference source location used for the port:

```text
faiss/contrib/e_means
```

Upstream project:

- <https://github.com/facebookresearch/faiss/tree/main/contrib/e_means>
- <https://arxiv.org/abs/2611.09501>

Paper authors:

- Swann Bessa
- Pierre-Emmanuel Mazaré
- Gergely Szilvasy
- Hugo Touvron
- David Picard
- Matthijs Douze
- Hervé Jégou

The reference Python implementation and this repository are distributed under
the MIT License. This repository preserves a semantic port of the algorithm;
its license does not remove the upstream attribution notices.

## Open-source dependencies

- FAISS and e-means: Meta FAIR
- Rust and Cargo: the Rust Project Developers
- Rayon: Rayon contributors
- PyO3 and rust-numpy: PyO3 contributors
- PyTorch: The PyTorch Foundation and contributors
- CUDA / CuBLAS: NVIDIA

## Citation

```bibtex
@misc{bessa2026emeans,
  title  = {{e-means}: outperforming {k-means} (in one-tenth the epochs)},
  author = {Bessa, Swann and Mazar{\'e}, Pierre-Emmanuel and Szilvasy, Gergely and
            Touvron, Hugo and Picard, David and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  year   = {2026},
  note   = {Preprint},
  url    = {https://arxiv.org/abs/2611.09501}
}
```
