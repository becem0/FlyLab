"""
scripts/export_esp32_brain.py -- Shrink the 138,639-neuron Drosophila connectome
into a compact, quantized sub-connectome that fits inside an ESP32-S3.

What it does:
  1. Loads the full connectome (data/derived/neurons.npz, edges.npz, meta.json).
  2. Selects a functional sensorimotor + reward sub-network:
       - Left/Right visual_projection inputs
       - Central hub interneurons bridging inputs to outputs
       - Left/Right descending neuron (DN) steering outputs
       - Top dopamine neurons for RL reward modulation
  3. Prunes weak synapses and re-indexes remaining neurons to 0 .. N-1.
  4. Quantizes CSR indices (uint16_t) and weights (int8_t + float scale).
  5. Exports:
       - esp32/fly_brain_esp32.npz   (for Python verification)
       - esp32/fly_brain_data.h      (C/C++ header for ESP32-S3 Flash)
       - esp32/fly_brain_lif.h       (C API for LIF brain stepper)
       - esp32/fly_brain_lif.c       (C99 LIF stepper ported from brain.py)
  6. Runs a quick stimulation test to verify Left/Right visual input -> DN output.
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data", "derived")
OUT_DIR = os.path.join(ROOT, "esp32")

# Target ESP32-S3 budget
N_VIS_PER_SIDE = 250    # 250 left + 250 right visual_projection inputs
N_DN_PER_SIDE  = 200    # 200 left + 200 right descending outputs
N_CENTRAL_HUB  = 900    # 900 strongest central interneurons
N_DOPAMINE     = 150    # 150 dopamine reward neurons
MIN_ABS_WEIGHT = 2.0    # Drop weak synapses with |weight| < MIN_ABS_WEIGHT


def build_subconnectome():
    print("[1/5] Loading full connectome from data/derived/...")
    with open(os.path.join(DATA_DIR, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    neurons = np.load(os.path.join(DATA_DIR, "neurons.npz"), allow_pickle=False)
    edges = np.load(os.path.join(DATA_DIR, "edges.npz"), allow_pickle=False)

    n_total = int(neurons["root_id"].shape[0])
    reg = neurons["region"]
    nt = neurons["nt"]
    side = neurons["side"]
    indptr = edges["indptr"]
    indices = edges["indices"]
    weight = edges["weight"]

    reg_idx = {name: i for i, name in enumerate(meta["regions"])}
    side_idx = {name: i for i, name in enumerate(meta["sides"])}
    nt_idx = {name: i for i, name in enumerate(meta["neurotransmitters"])}

    # Compute total outgoing and incoming absolute synaptic strength per neuron
    print("[2/5] Scoring neurons by synaptic strength...")
    out_strength = np.zeros(n_total, dtype=np.float64)
    in_strength = np.zeros(n_total, dtype=np.float64)
    abs_w = np.abs(weight).astype(np.float64)
    for i in range(n_total):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            out_strength[i] = abs_w[s:e].sum()
    np.add.at(in_strength, indices, abs_w)
    total_strength = out_strength + in_strength

    def top_k(mask: np.ndarray, k: int, score: np.ndarray) -> np.ndarray:
        cand = np.where(mask)[0]
        if cand.size <= k:
            return cand
        order = np.argsort(score[cand])[::-1]
        return cand[order[:k]]

    vis_l = top_k((reg == reg_idx["visual_projection"]) & (side == side_idx["left"]), N_VIS_PER_SIDE, out_strength)
    vis_r = top_k((reg == reg_idx["visual_projection"]) & (side == side_idx["right"]), N_VIS_PER_SIDE, out_strength)
    dn_l  = top_k((reg == reg_idx["descending"]) & (side == side_idx["left"]), N_DN_PER_SIDE, in_strength)
    dn_r  = top_k((reg == reg_idx["descending"]) & (side == side_idx["right"]), N_DN_PER_SIDE, in_strength)
    da    = top_k(nt == nt_idx["dopamine"], N_DOPAMINE, total_strength)

    # Central hub interneurons: score by connections to/from selected seeds
    seed_set = np.unique(np.concatenate([vis_l, vis_r, dn_l, dn_r, da]))
    seed_mask = np.zeros(n_total, dtype=bool)
    seed_mask[seed_set] = True

    hub_score = np.zeros(n_total, dtype=np.float64)
    for src in seed_set:
        s, e = indptr[src], indptr[src + 1]
        if e > s:
            np.add.at(hub_score, indices[s:e], abs_w[s:e])
    central_mask = (reg == reg_idx["central"]) & (~seed_mask)
    hubs = top_k(central_mask, N_CENTRAL_HUB, hub_score + 0.1 * total_strength)

    keep = np.unique(np.concatenate([seed_set, hubs]))
    n_sub = int(keep.shape[0])
    assert n_sub <= 65535, f"Too many neurons ({n_sub}) for uint16_t!"

    # Map old neuron index -> new compact index [0 .. n_sub-1]
    old_to_new = np.full(n_total, -1, dtype=np.int32)
    old_to_new[keep] = np.arange(n_sub, dtype=np.int32)

    print(f"[3/5] Extracting & pruning edges (|w| >= {MIN_ABS_WEIGHT})...")
    new_indptr = np.zeros(n_sub + 1, dtype=np.uint32)
    idx_chunks = []
    w_chunks = []
    edge_count = 0

    for new_i, old_i in enumerate(keep):
        s, e = indptr[old_i], indptr[old_i + 1]
        if e > s:
            dst_old = indices[s:e]
            w_slice = weight[s:e]
            dst_new = old_to_new[dst_old]
            valid = (dst_new >= 0) & (np.abs(w_slice) >= MIN_ABS_WEIGHT)
            if np.any(valid):
                d_v = dst_new[valid].astype(np.uint16)
                w_v = w_slice[valid].astype(np.float32)
                idx_chunks.append(d_v)
                w_chunks.append(w_v)
                edge_count += int(d_v.size)
        new_indptr[new_i + 1] = edge_count

    new_indices = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.uint16)
    new_weight_f32 = np.concatenate(w_chunks) if w_chunks else np.zeros(0, dtype=np.float32)

    # Fix Bug A: clip extreme outlier weights to +-250.0 before int8 quantization
    # so w_scale ~ 1.97 and NO synapse with |w| >= 2.0 gets rounded to 0.
    WEIGHT_CLIP = 250.0
    clipped_w = np.clip(new_weight_f32, -WEIGHT_CLIP, WEIGHT_CLIP)
    w_scale = WEIGHT_CLIP / 127.0
    new_weight_i8 = np.clip(np.round(clipped_w / w_scale), -127, 127).astype(np.int8)
    n_zeros = int(np.sum(new_weight_i8 == 0))
    print(f"      Quantized weights: scale={w_scale:.4f}, zeroed_edges={n_zeros} / {edge_count}")

    # Compact index groups inside [0 .. n_sub-1]
    groups = {
        "vis_left":  old_to_new[vis_l].astype(np.uint16),
        "vis_right": old_to_new[vis_r].astype(np.uint16),
        "dn_left":   old_to_new[dn_l].astype(np.uint16),
        "dn_right":  old_to_new[dn_r].astype(np.uint16),
        "dopamine":  old_to_new[da].astype(np.uint16),
    }

    return {
        "n_total": n_total,
        "e_total": int(weight.shape[0]),
        "n_sub": n_sub,
        "e_sub": edge_count,
        "indptr": new_indptr,
        "indices": new_indices,
        "weight_i8": new_weight_i8,
        "weight_f32": new_weight_f32,
        "w_scale": w_scale,
        "groups": groups,
        "region": reg[keep],
        "nt": nt[keep],
        "side": side[keep],
        "pos": neurons["pos"][keep].astype(np.float32),
    }


def _fmt_c_array(name: str, ctype: str, arr: np.ndarray, per_line: int = 16) -> str:
    vals = [str(int(x)) for x in arr.ravel()]
    lines = [
        "    " + ", ".join(vals[i:i + per_line])
        for i in range(0, len(vals), per_line)
    ]
    body = ",\n".join(lines) if lines else "    0"
    return f"static const {ctype} {name}[{max(1, arr.size)}] = {{\n{body}\n}};\n"


def write_outputs(sub: dict) -> dict[str, int]:
    os.makedirs(OUT_DIR, exist_ok=True)
    print("[4/5] Writing ESP32-S3 artifacts to esp32/...")

    # 1. NPZ for Python verification
    npz_path = os.path.join(OUT_DIR, "fly_brain_esp32.npz")
    np.savez_compressed(
        npz_path,
        indptr=sub["indptr"],
        indices=sub["indices"],
        weight_i8=sub["weight_i8"],
        weight_f32=sub["weight_f32"],
        w_scale=np.array([sub["w_scale"]], dtype=np.float32),
        region=sub["region"],
        nt=sub["nt"],
        side=sub["side"],
        pos=sub["pos"],
        **sub["groups"],
    )

    # 2. C header with quantized CSR arrays (stored in Flash on ESP32-S3)
    data_h_path = os.path.join(OUT_DIR, "fly_brain_data.h")
    g = sub["groups"]
    with open(data_h_path, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated by scripts/export_esp32_brain.py */\n")
        f.write("#ifndef FLY_BRAIN_DATA_H\n#define FLY_BRAIN_DATA_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define FLY_N_NEURONS      {sub['n_sub']}\n")
        f.write(f"#define FLY_N_EDGES        {sub['e_sub']}\n")
        f.write(f"#define FLY_WEIGHT_SCALE   {sub['w_scale']:.8f}f\n")
        f.write(f"#define FLY_N_VIS_LEFT     {g['vis_left'].size}\n")
        f.write(f"#define FLY_N_VIS_RIGHT    {g['vis_right'].size}\n")
        f.write(f"#define FLY_N_DN_LEFT      {g['dn_left'].size}\n")
        f.write(f"#define FLY_N_DN_RIGHT     {g['dn_right'].size}\n")
        f.write(f"#define FLY_N_DOPAMINE     {g['dopamine'].size}\n\n")

        f.write(_fmt_c_array("FLY_INDPTR", "uint32_t", sub["indptr"], 12))
        f.write("\n")
        f.write(_fmt_c_array("FLY_INDICES", "uint16_t", sub["indices"], 16))
        f.write("\n")
        f.write(_fmt_c_array("FLY_WEIGHTS_Q8", "int8_t", sub["weight_i8"], 16))
        f.write("\n")
        f.write(_fmt_c_array("FLY_VIS_LEFT_IDX", "uint16_t", g["vis_left"], 16))
        f.write("\n")
        f.write(_fmt_c_array("FLY_VIS_RIGHT_IDX", "uint16_t", g["vis_right"], 16))
        f.write("\n")
        f.write(_fmt_c_array("FLY_DN_LEFT_IDX", "uint16_t", g["dn_left"], 16))
        f.write("\n")
        f.write(_fmt_c_array("FLY_DN_RIGHT_IDX", "uint16_t", g["dn_right"], 16))
        f.write("\n")
        f.write(_fmt_c_array("FLY_DOPAMINE_IDX", "uint16_t", g["dopamine"], 16))
        f.write("\n#endif /* FLY_BRAIN_DATA_H */\n")

    # 3. C LIF kernel header
    lif_h_path = os.path.join(OUT_DIR, "fly_brain_lif.h")
    with open(lif_h_path, "w", encoding="utf-8") as f:
        f.write(
            "/* Minimal Shiu et al. (2024) LIF Brain Stepper for ESP32-S3 */\n"
            "#ifndef FLY_BRAIN_LIF_H\n#define FLY_BRAIN_LIF_H\n\n"
            "#include <stdint.h>\n"
            "#include \"fly_brain_data.h\"\n\n"
            "#define FLY_DT_MS          0.2f\n"
            "#define FLY_DELAY_SLOTS    10   /* ceil(1.8ms / 0.2ms) + 1 */\n\n"
            "typedef struct {\n"
            "    float v[FLY_N_NEURONS];\n"
            "    float g[FLY_N_NEURONS];\n"
            "    float refrac_ms[FLY_N_NEURONS];\n"
            "    float rate_ewma[FLY_N_NEURONS];\n"
            "    float ring[FLY_DELAY_SLOTS][FLY_N_NEURONS];\n"
            "    int   ring_pos;\n"
            "    float sim_time_ms;\n"
            "} FlyBrainState;\n\n"
            "void fly_brain_init(FlyBrainState *st);\n"
            "void fly_brain_step(FlyBrainState *st, float stim_left_hz, float stim_right_hz, float stim_da_hz);\n"
            "void fly_brain_read_dn_rates(const FlyBrainState *st, float *left_hz, float *right_hz);\n\n"
            "#endif /* FLY_BRAIN_LIF_H */\n"
        )

    # 4. C LIF kernel implementation
    lif_c_path = os.path.join(OUT_DIR, "fly_brain_lif.c")
    with open(lif_c_path, "w", encoding="utf-8") as f:
        f.write(
            "/* Minimal Shiu et al. (2024) LIF Brain Stepper for ESP32-S3 */\n"
            "#include \"fly_brain_lif.h\"\n"
            "#include <math.h>\n"
            "#include <stdlib.h>\n\n"
            "#define V_REST   (-52.0f)\n"
            "#define V_RESET  (-52.0f)\n"
            "#define V_TH     (-45.0f)\n"
            "#define T_RFC_MS (2.2f)\n"
            "#define W_SYN    (0.275f)\n"
            "#define KICK     (68.75f)   /* w_syn * f_poi = 0.275 * 250, applied to v */\n"
            "#define DELAY_K  (9)\n"
            "#define DN_TOP_K (40)       /* Average top-K active DNs per side */\n\n"
            "static uint32_t rng_state = 2463534242u;\n"
            "static inline float rand_uniform(void) {\n"
            "    uint32_t x = rng_state;\n"
            "    x ^= x << 13; x ^= x >> 17; x ^= x << 5;\n"
            "    rng_state = x;\n"
            "    return (float)x / 4294967296.0f;\n"
            "}\n\n"
            "void fly_brain_init(FlyBrainState *st) {\n"
            "    for (int i = 0; i < FLY_N_NEURONS; i++) {\n"
            "        st->v[i] = V_REST;\n"
            "        st->g[i] = 0.0f;\n"
            "        st->refrac_ms[i] = -100.0f;\n"
            "        st->rate_ewma[i] = 0.0f;\n"
            "        for (int s = 0; s < FLY_DELAY_SLOTS; s++) st->ring[s][i] = 0.0f;\n"
            "    }\n"
            "    st->ring_pos = 0;\n"
            "    st->sim_time_ms = 0.0f;\n"
            "}\n\n"
            "static void apply_poisson(FlyBrainState *st, const uint16_t *idx, int n, float rate_hz) {\n"
            "    if (rate_hz <= 0.0f) return;\n"
            "    float p = rate_hz * FLY_DT_MS * 0.001f;\n"
            "    if (p > 0.5f) p = 0.5f;\n"
            "    for (int k = 0; k < n; k++) {\n"
            "        if (rand_uniform() < p) st->v[idx[k]] += KICK; /* direct voltage kick like brain.py */\n"
            "    }\n"
            "}\n\n"
            "void fly_brain_step(FlyBrainState *st, float stim_left_hz, float stim_right_hz, float stim_da_hz) {\n"
            "    const float decay_g = expf(-FLY_DT_MS / 5.0f);\n"
            "    const float decay_v = expf(-FLY_DT_MS / 20.0f);\n"
            "    const float decay_r = expf(-FLY_DT_MS / 100.0f);\n"
            "    const float scale   = W_SYN * FLY_WEIGHT_SCALE;\n"
            "    const int cur = st->ring_pos;\n"
            "    const int nxt = (cur + DELAY_K) % FLY_DELAY_SLOTS;\n\n"
            "    for (int i = 0; i < FLY_N_NEURONS; i++) {\n"
            "        st->g[i] += st->ring[cur][i];\n"
            "        st->ring[cur][i] = 0.0f;\n"
            "    }\n\n"
            "    apply_poisson(st, FLY_VIS_LEFT_IDX,  FLY_N_VIS_LEFT,  stim_left_hz);\n"
            "    apply_poisson(st, FLY_VIS_RIGHT_IDX, FLY_N_VIS_RIGHT, stim_right_hz);\n"
            "    apply_poisson(st, FLY_DOPAMINE_IDX,  FLY_N_DOPAMINE,  stim_da_hz);\n\n"
            "    const float t = st->sim_time_ms;\n"
            "    for (int i = 0; i < FLY_N_NEURONS; i++) {\n"
            "        st->rate_ewma[i] *= decay_r;\n"
            "        float gi = st->g[i] * decay_g;\n"
            "        float vi = st->v[i];\n"
            "        if (t >= st->refrac_ms[i]) {\n"
            "            vi = V_REST + (vi - V_REST) * decay_v + gi * (1.0f - decay_v);\n"
            "        }\n"
            "        if (vi >= V_TH) {\n"
            "            st->v[i] = V_RESET;\n"
            "            st->g[i] = 0.0f;\n"
            "            st->refrac_ms[i] = t + T_RFC_MS;\n"
            "            st->rate_ewma[i] += (1.0f - decay_r);\n"
            "            uint32_t s = FLY_INDPTR[i], e = FLY_INDPTR[i + 1];\n"
            "            for (uint32_t k = s; k < e; k++) {\n"
            "                st->ring[nxt][FLY_INDICES[k]] += (float)FLY_WEIGHTS_Q8[k] * scale;\n"
            "            }\n"
            "        } else {\n"
            "            st->v[i] = vi;\n"
            "            st->g[i] = gi;\n"
            "        }\n"
            "    }\n"
            "    st->ring_pos = (cur + 1) % FLY_DELAY_SLOTS;\n"
            "    st->sim_time_ms = t + FLY_DT_MS;\n"
            "}\n\n"
            "static float topk_mean_hz(const float *rate_ewma, const uint16_t *idx, int n, int top_k) {\n"
            "    float top[DN_TOP_K];\n"
            "    int k = (n < top_k) ? n : top_k;\n"
            "    for (int i = 0; i < k; i++) top[i] = 0.0f;\n"
            "    for (int i = 0; i < n; i++) {\n"
            "        float r = rate_ewma[idx[i]];\n"
            "        if (r > top[k - 1]) {\n"
            "            top[k - 1] = r;\n"
            "            for (int j = k - 1; j > 0 && top[j] > top[j - 1]; j--) {\n"
            "                float tmp = top[j]; top[j] = top[j - 1]; top[j - 1] = tmp;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    float sum = 0.0f;\n"
            "    for (int i = 0; i < k; i++) sum += top[i];\n"
            "    return (k > 0) ? (sum / (float)k) * (1000.0f / FLY_DT_MS) : 0.0f;\n"
            "}\n\n"
            "void fly_brain_read_dn_rates(const FlyBrainState *st, float *left_hz, float *right_hz) {\n"
            "    *left_hz  = topk_mean_hz(st->rate_ewma, FLY_DN_LEFT_IDX,  FLY_N_DN_LEFT,  DN_TOP_K);\n"
            "    *right_hz = topk_mean_hz(st->rate_ewma, FLY_DN_RIGHT_IDX, FLY_N_DN_RIGHT, DN_TOP_K);\n"
            "}\n"
        )

    flash_bytes = (
        sub["indptr"].nbytes
        + sub["indices"].nbytes
        + sub["weight_i8"].nbytes
        + sum(v.nbytes for v in g.values())
    )
    sram_bytes = sub["n_sub"] * (4 * 4 + 10 * 4) + 8  # v, g, refrac, rate_ewma + 10-slot ring
    return {"flash_bytes": flash_bytes, "sram_bytes": sram_bytes}


def verify_pruned_brain(sub: dict) -> None:
    print("[5/5] Verifying quantized sub-connectome response in Python...")
    n = sub["n_sub"]
    indptr = sub["indptr"]
    indices = sub["indices"]
    w_q = sub["weight_i8"].astype(np.float32) * sub["w_scale"] * 0.275
    g = sub["groups"]

    dt = 0.2
    decay_g = np.exp(-dt / 5.0)
    decay_v = np.exp(-dt / 20.0)
    decay_r = np.exp(-dt / 100.0)
    ring = np.zeros((10, n), dtype=np.float32)
    rng = np.random.default_rng(0)

    def run_trial(stim_idx: np.ndarray, steps: int = 500) -> tuple[float, float]:
        v = np.full(n, -52.0, dtype=np.float32)
        g_syn = np.zeros(n, dtype=np.float32)
        refrac = np.full(n, -100.0, dtype=np.float32)
        rate = np.zeros(n, dtype=np.float32)
        ring[:] = 0.0
        pos = 0
        t = 0.0
        p_stim = 150.0 * dt * 0.001
        for _ in range(steps):
            g_syn += ring[pos]
            ring[pos] = 0.0
            hits = rng.random(stim_idx.size) < p_stim
            v[stim_idx[hits]] += 68.75  # direct voltage kick like brain.py
            rate *= decay_r
            g_syn *= decay_g
            active = t >= refrac
            v[active] = -52.0 + (v[active] + 52.0) * decay_v + g_syn[active] * (1.0 - decay_v)
            spiked = v >= -45.0
            if np.any(spiked):
                v[spiked] = -52.0
                g_syn[spiked] = 0.0
                refrac[spiked] = t + 2.2
                rate[spiked] += (1.0 - decay_r)
                nxt = (pos + 9) % 10
                for i in np.where(spiked)[0]:
                    s, e = indptr[i], indptr[i + 1]
                    if e > s:
                        np.add.at(ring[nxt], indices[s:e], w_q[s:e])
            pos = (pos + 1) % 10
            t += dt
        to_hz = 1000.0 / dt
        top_l = np.sort(rate[g["dn_left"]])[-40:].mean() * to_hz
        top_r = np.sort(rate[g["dn_right"]])[-40:].mean() * to_hz
        return float(top_l), float(top_r)

    l_dn_l, l_dn_r = run_trial(g["vis_left"])
    r_dn_l, r_dn_r = run_trial(g["vis_right"])
    print(f"  Stimulate LEFT  visual -> DN Left: {l_dn_l:.2f} Hz | DN Right: {l_dn_r:.2f} Hz")
    print(f"  Stimulate RIGHT visual -> DN Left: {r_dn_l:.2f} Hz | DN Right: {r_dn_r:.2f} Hz")


def main() -> None:
    sub = build_subconnectome()
    mem = write_outputs(sub)
    verify_pruned_brain(sub)

    print("\n=== ESP32-S3 Shrink Summary ===")
    print(f"  Original : {sub['n_total']:,} neurons, {sub['e_total']:,} edges")
    print(f"  Pruned   : {sub['n_sub']:,} neurons, {sub['e_sub']:,} edges")
    print(f"  Flash (const CSR + indices) : {mem['flash_bytes'] / 1024:.1f} KB")
    print(f"  SRAM  (LIF state + ring)    : {mem['sram_bytes'] / 1024:.1f} KB")


if __name__ == "__main__":
    main()
