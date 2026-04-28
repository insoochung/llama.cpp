#!/usr/bin/env python3
# Offline converter: Q4_K -> Q4_K_LUT (bit-planar sibling type).
#
# Copies a GGUF file byte-for-byte except that every Q4_K tensor is rewritten
# as a Q4_K_LUT tensor. The repacking reshapes the 128-byte nibble-packed qs
# field into 4 × 32-byte bit-planes (LSB-first: plane 0 = bit 0 of each q).
# Block size is unchanged (144 B). d, dmin, scales[12] are copied verbatim.
# Idempotent, single-pass, lossless — dequantized weights are bit-identical.

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / "gguf-py").exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf
from gguf.constants import GGMLQuantizationType

logger = logging.getLogger("gguf-q4k-to-q4k-lut")


# block_q4_K / block_q4_K_LUT layout (144 B):
#   offset 0..1   : ggml_half d
#   offset 2..3   : ggml_half dmin
#   offset 4..15  : uint8_t scales[12]
#   offset 16..143: uint8_t qs[128]  (Q4_K)   OR   uint8_t qs_planes[128]  (Q4_K_LUT)
#
# Native Q4_K qs layout (from dequantize_row_q4_K):
#   for k in [0,4):     // 4 super-pairs, each 64 weights
#       weight[64k + l]      = qs[32k + l] & 0xF         for l in [0,32)   # lower nibble
#       weight[64k + 32 + l] = qs[32k + l] >> 4          for l in [0,32)   # upper nibble
#
# Q4_K_LUT qs_planes layout (bit-planar, LSB-first):
#   plane p in [0,4), byte b in [0,32):
#     bit j of qs_planes[p*32 + b] = bit p of q[b*8 + j]        for j in [0,8)
Q4K_BLOCK_BYTES = 144


def _convert_q4k_to_lut(src_bytes: np.ndarray) -> np.ndarray:
    """Repack a packed Q4_K byte buffer into Q4_K_LUT bit-planar bytes.

    Args:
        src_bytes: uint8 array with final dim a multiple of 144.

    Returns:
        uint8 array with the same shape and dtype (block size is unchanged).
    """
    assert src_bytes.dtype == np.uint8, f"expected uint8 tensor, got {src_bytes.dtype}"
    assert src_bytes.shape[-1] % Q4K_BLOCK_BYTES == 0, (
        f"row byte count {src_bytes.shape[-1]} is not a multiple of Q4_K block size {Q4K_BLOCK_BYTES}"
    )

    row_shape = src_bytes.shape[:-1]
    n_blocks_per_row = src_bytes.shape[-1] // Q4K_BLOCK_BYTES
    flat = src_bytes.reshape(-1, Q4K_BLOCK_BYTES)
    n_blocks = flat.shape[0]

    header = flat[:, :16]            # d + dmin + scales — verbatim
    qs = flat[:, 16:].reshape(n_blocks, 4, 32)  # (nb, k-pair, byte)

    # Unpack to per-weight q values, shape (nb, 256).
    lo = (qs & 0x0F).astype(np.uint8)            # (nb, 4, 32)
    hi = ((qs >> 4) & 0x0F).astype(np.uint8)     # (nb, 4, 32)
    q = np.concatenate([lo, hi], axis=2)          # (nb, 4, 64)  (first 32 = lo, next 32 = hi)
    q = q.reshape(n_blocks, 256)                  # (nb, 256)

    # Bit-plane packing: plane p byte b = bits of q[b*8 .. b*8+7]'s p-th bit.
    # np.packbits with bitorder='little' writes bit 0 of element k into bit k of the output byte.
    planes = np.empty((n_blocks, 4, 32), dtype=np.uint8)
    for p in range(4):
        bit = ((q >> p) & np.uint8(1)).reshape(n_blocks, 32, 8)  # (nb, byte=32, j=8)
        planes[:, p, :] = np.packbits(bit, axis=-1, bitorder="little").squeeze(-1)

    out = np.empty_like(flat)
    out[:, :16] = header
    out[:, 16:] = planes.reshape(n_blocks, 128)
    return out.reshape(*row_shape, n_blocks_per_row * Q4K_BLOCK_BYTES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Q4_K tensors in a GGUF file to Q4_K_LUT (bit-planar sibling type).",
    )
    parser.add_argument("input", type=Path, help="Source GGUF file")
    parser.add_argument("output", type=Path, help="Destination GGUF file")
    parser.add_argument(
        "--tensors", type=str, default=None,
        help="Comma-separated list of tensor-name substrings to convert. Default = all eligible.",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args(None if len(sys.argv) > 2 else ["--help"])

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    filter_substrings = (
        [s.strip() for s in args.tensors.split(",") if s.strip()] if args.tensors else None
    )

    logger.info(f"Loading: {args.input}")
    reader = gguf.GGUFReader(args.input, "r")

    arch = None
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    if arch_field is not None:
        arch = arch_field.contents()

    writer = gguf.GGUFWriter(
        args.output,
        arch=arch or "unknown",
        endianess=reader.endianess,
    )

    # Copy metadata verbatim (except ARCHITECTURE, which GGUFWriter writes itself).
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    # For quantized tensors the reader stores data as uint8 with numpy-order byte-shape.
    # For F32/F16 tensors data is in the native dtype with numpy-order element-shape.
    # In both cases data.shape + data.dtype is exactly what add_tensor_info expects.
    converted: list[tuple[str, np.ndarray, GGMLQuantizationType]] = []
    convert_count = 0
    passthrough_count = 0
    for tensor in reader.tensors:
        should_convert = (
            tensor.tensor_type == GGMLQuantizationType.Q4_K
            and (filter_substrings is None or any(sub in tensor.name for sub in filter_substrings))
        )

        if should_convert:
            out_data = _convert_q4k_to_lut(tensor.data)
            out_type = GGMLQuantizationType.Q4_K_LUT
            logger.debug(f"convert  {tensor.name} : Q4_K -> Q4_K_LUT, {tensor.n_bytes} B")
            convert_count += 1
        else:
            out_data = tensor.data
            out_type = tensor.tensor_type
            logger.debug(f"passthru {tensor.name} : {tensor.tensor_type.name}, {tensor.n_bytes} B")
            passthrough_count += 1

        converted.append((tensor.name, out_data, out_type))

    for name, data, out_type in converted:
        writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, raw_dtype=out_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    total = sum(d.nbytes for _, d, _ in converted)
    bar = tqdm(desc="Writing", total=total, unit="byte", unit_scale=True)
    for _, data, _ in converted:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        bar.update(data.nbytes)
    bar.close()
    writer.close()

    logger.info(f"Done: converted {convert_count} tensor(s), passed through {passthrough_count} tensor(s).")


if __name__ == "__main__":
    main()
