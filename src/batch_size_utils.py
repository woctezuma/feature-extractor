import logging

import torch

DEFAULT_CPU_BATCH_SIZE = 64
MAX_BATCH_SIZE = 1024
SAFETY_FRACTION = 0.8


def auto_batch_size(
    model: torch.nn.Module,
    device: torch.device,
    input_shape: tuple[int, ...] = (3, 224, 224),
    safety_fraction: float = SAFETY_FRACTION,
    max_batch_size: int = MAX_BATCH_SIZE,
) -> int:
    """Pick the largest batch size fitting in device memory, based on a probe forward pass."""
    if device.type != "cuda":
        logging.info(
            f"Automatic batch size is only tuned for CUDA devices; falling back to {DEFAULT_CPU_BATCH_SIZE} on {device}."
        )
        return DEFAULT_CPU_BATCH_SIZE

    dummy = torch.zeros(1, *input_shape, device=device)
    try:
        torch.cuda.reset_peak_memory_stats(device)
        memory_before = torch.cuda.memory_allocated(device)
        with torch.no_grad():
            model(dummy)
        peak_memory = torch.cuda.max_memory_allocated(device)
        per_sample_bytes = peak_memory - memory_before
    except RuntimeError as e:
        logging.warning(f"Batch size probe failed ({e}); falling back to a batch size of 1.")
        return 1
    finally:
        del dummy

    if per_sample_bytes <= 0:
        logging.warning("Could not measure per-sample memory; falling back to a batch size of 1.")
        return 1

    total_memory = torch.cuda.get_device_properties(device).total_memory
    available_memory = total_memory - torch.cuda.memory_allocated(device)
    batch_size = int(available_memory * safety_fraction / per_sample_bytes)
    batch_size = max(1, min(batch_size, max_batch_size))
    logging.info(
        f"Automatic batch size: {batch_size} "
        f"(per-sample memory: {per_sample_bytes / 2**20:.1f} MiB, "
        f"available memory: {available_memory / 2**30:.1f} GiB)."
    )
    return batch_size


def resolve_batch_size(
    batch_size: int | str,
    model: torch.nn.Module,
    device: torch.device,
    input_shape: tuple[int, ...] = (3, 224, 224),
) -> int:
    """Resolve a batch size argument: an integer passes through, 'auto' is tuned on the device."""
    if isinstance(batch_size, int):
        return batch_size
    if batch_size != "auto":
        raise ValueError(f"Invalid batch size: {batch_size!r}. Expected a positive integer or 'auto'.")
    return auto_batch_size(model, device, input_shape)
