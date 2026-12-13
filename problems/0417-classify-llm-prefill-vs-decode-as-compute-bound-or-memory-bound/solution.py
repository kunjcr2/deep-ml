def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """
    d = {
        'ridge_point': 0.0, 
        'prefill': 
        {
            'total_flops': 0, 
            'memory_bytes': 0, 
            'arithmetic_intensity': 0.0, 
            'bottleneck': '', 
            'achieved_flops': 0.0,
            'utilization_percent': 0.0
        }, 
        'decode': 
        {
            'total_flops': 0, 
            'memory_bytes': 0, 
            'arithmetic_intensity': 0.0, 
            'bottleneck': '', 
            'achieved_flops': 0.0,
            'utilization_percent': 0.0
        }
    }

    rp = peak_flops / peak_bandwidth
    d["ridge_point"] = rp

    prefill_tf = 2*num_params*sequence_length
    d["prefill"]["total_flops"] = prefill_tf

    prefill_mb = bytes_per_param*num_params
    d["prefill"]["memory_bytes"] = prefill_mb

    prefill_ai = d["prefill"]["total_flops"] / d["prefill"]["memory_bytes"]
    d["prefill"]["arithmetic_intensity"] = prefill_ai

    prefill_b = "compute-bound" if prefill_ai>=rp else "memory-bound"
    d["prefill"]["bottleneck"] = prefill_b

    prefill_af = prefill_ai*peak_bandwidth
    d["prefill"]["achieved_flops"] = min(peak_flops, prefill_af)

    prefill_up = (prefill_ai/rp)*100
    d["prefill"]["utilization_percent"] = min(100., prefill_up)

    decode_tf = 2*num_params*batch_size
    d["decode"]["total_flops"] = decode_tf

    decode_mb = bytes_per_param*num_params
    d["decode"]["memory_bytes"] = decode_mb

    decode_ai = d["decode"]["total_flops"] / d["decode"]["memory_bytes"]
    d["decode"]["arithmetic_intensity"] = decode_ai

    decode_b = "compute-bound" if decode_ai>=rp else "memory-bound"
    d["decode"]["bottleneck"] = decode_b

    decode_af = decode_ai*peak_bandwidth
    d["decode"]["achieved_flops"] = min(peak_flops, decode_af) # We cant calulate 300 TBPS and have it when hardware itself is 100 TBPS.

    # this could create utilization ABOVE 100%
    decode_up = (decode_ai/rp)*100
    d["decode"]["utilization_percent"] = min(100., decode_up)

    return d

