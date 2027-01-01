"""Fast MAGI-2 for one NVIDIA GPU: fused INT4/INT8 kernels and a loader that copies expert weights ahead of time.

Use loader.Session where the backend expects a WeightSession:

    from .hmai.loader import Session, plan
    session = Session()                                   # keep one per model loader output
    swap = plan(tokens, device, session)                  # automatic limits, or plan(..., ram_gib=, vram_gib=)
    backend.sampler.sample(..., swap, session=session)    # the experts stay in RAM for the next run
    session.release()                                     # give the RAM back
"""
