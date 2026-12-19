# -*- coding: utf-8 -*-
"""NemoChonk --check-structure with --draft-model (passe 2 of the unsloth switch).

Writes tiny synthetic GGUFs (header only: the check reads nothing else) in a temporary directory - a trunk of one
recurrent block (the main file of Unsloth's split: block_count 1, no nextn_predict_layers) and the MTP file (block_count 2,
nextn_predict_layers 1: the draft block, plus copies of token_embd and output) - then runs
`strata-poly --check-structure` on them in both directions.  No GPU, no model.

Usage: python nemochonk_check_test.py PATH/TO/strata-poly[.exe]      exit 0: all cases as expected, 1: a case failed,
77 (ctest SKIP_RETURN_CODE): no executable given/found.
"""
import os, struct, subprocess, sys, tempfile

N_EMBD, N_VOCAB = 3072, 262144
N_HEAD, HEAD_DIM = 16, 256
N_EXPERT, N_USED, LATENT = 512, 10, 768
IDX_H, IDX_D, IDX_K = 4, 128, 2048
CONV_K, N_GROUP, STATE, DT_RANK, INNER = 4, 24, 128, 24, 1536
HC, R = 3, 3
CONV_DIM = N_EMBD + R * (N_EMBD + INNER)
FFE = 4096


def w_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def w_kv(f, key, vtype, value):
    w_str(f, key)
    f.write(struct.pack("<I", vtype))
    if vtype == 8:
        w_str(f, value)
    elif vtype == 4:
        f.write(struct.pack("<I", value))
    elif vtype == 6:
        f.write(struct.pack("<f", value))
    elif vtype == 7:
        f.write(struct.pack("<B", 1 if value else 0))
    elif vtype == 9:
        f.write(struct.pack("<I", 4))
        f.write(struct.pack("<Q", len(value)))
        for x in value:
            f.write(struct.pack("<I", x))
    else:
        raise ValueError(vtype)


def kv(block_count, nextn, kv_heads, ff, ffe, n_embd=N_EMBD):
    out = [
        ("general.architecture", 8, "nemochonk"),
        ("nemochonk.block_count", 4, block_count),
        ("nemochonk.embedding_length", 4, n_embd),
        ("nemochonk.vocab_size", 4, N_VOCAB),
        ("nemochonk.context_length", 4, 4096),
        ("nemochonk.attention.head_count", 4, N_HEAD),
        ("nemochonk.attention.head_count_kv", 9, kv_heads),
        ("nemochonk.attention.key_length", 4, HEAD_DIM),
        ("nemochonk.attention.value_length", 4, HEAD_DIM),
        ("nemochonk.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("nemochonk.attention.layer_norm_epsilon", 6, 1e-6),
        ("nemochonk.rope.freq_base", 6, 10000.0),
        ("nemochonk.feed_forward_length", 9, ff),
        ("nemochonk.expert_feed_forward_length", 9, ffe),
        ("nemochonk.expert_count", 4, N_EXPERT),
        ("nemochonk.expert_used_count", 4, N_USED),
        ("nemochonk.expert_shared_count", 4, 1),
        ("nemochonk.expert_gating_func", 4, 2),
        ("nemochonk.expert_weights_norm", 7, True),
        ("nemochonk.expert_weights_scale", 6, 3.16),
        ("nemochonk.moe_latent_size", 4, LATENT),
        ("nemochonk.attention.indexer.head_count", 4, IDX_H),
        ("nemochonk.attention.indexer.key_length", 4, IDX_D),
        ("nemochonk.attention.indexer.top_k", 4, IDX_K),
        ("nemochonk.ssm.conv_kernel", 4, CONV_K),
        ("nemochonk.ssm.group_count", 4, N_GROUP),
        ("nemochonk.ssm.state_size", 4, STATE),
        ("nemochonk.ssm.time_step_rank", 4, DT_RANK),
        ("nemochonk.ssm.inner_size", 4, INNER),
        ("nemochonk.hyper_connection.count", 4, HC),
        ("nemochonk.router_bias_space", 8, "score"),
    ]
    if nextn:
        out.append(("nemochonk.nextn_predict_layers", 4, nextn))
    return out


def write(path, kvs, tensors):
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(tensors)))
        f.write(struct.pack("<Q", len(kvs)))
        for k, t, v in kvs:
            w_kv(f, k, t, v)
        for name, dims, gtype in tensors:
            d4 = list(dims) + [1] * (4 - len(dims))   # as the converter: 4 dims with trailing 1s
            w_str(f, name)
            f.write(struct.pack("<I", 4))
            for d in d4:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", gtype))
            f.write(struct.pack("<Q", 0))
        pos = f.tell()
        f.write(b"\0" * ((pos + 31) // 32 * 32 - pos))


def trunk():   # block 0: recurrent, no FFN (19 tensors with the 4 top-level ones)
    return [
        ("token_embd.weight", [N_EMBD, N_VOCAB], 8), ("output.weight", [N_EMBD, N_VOCAB], 8),
        ("output_norm.weight", [N_EMBD], 0), ("hc_head_read.weight", [HC], 0),
        ("blk.0.attn_norm.weight", [N_EMBD], 0), ("blk.0.attn_q.weight", [N_EMBD, N_EMBD], 8),
        ("blk.0.attn_k.weight", [N_EMBD, R * N_EMBD], 8), ("blk.0.attn_v.weight", [N_EMBD, R * INNER], 8),
        ("blk.0.attn_output.weight", [INNER, N_EMBD], 8), ("blk.0.attn_gate.weight", [N_EMBD, INNER], 8),
        ("blk.0.ssm_a.weight", [N_GROUP], 0), ("blk.0.ssm_alpha.weight", [N_EMBD, N_GROUP], 8),
        ("blk.0.ssm_beta.weight", [N_EMBD, R * N_GROUP], 8), ("blk.0.ssm_conv1d.weight", [CONV_K, CONV_DIM], 0),
        ("blk.0.ssm_dt.bias", [N_GROUP], 0), ("blk.0.ssm_norm.weight", [INNER], 0),
        ("blk.0.hc_attn_read.weight", [HC], 0), ("blk.0.hc_attn_write.weight", [HC], 0),
        ("blk.0.hc_attn_mix.weight", [HC, HC], 1),
    ]


def draft(il=1):   # the MTP block: attention + indexer + latent MoE + nextn.*, no hyper-connections
    p = "blk.%d." % il
    e = N_EMBD
    return [
        (p + "attn_norm.weight", [e], 0), (p + "attn_q.weight", [e, N_HEAD * HEAD_DIM], 8),
        (p + "attn_k.weight", [e, HEAD_DIM], 8), (p + "attn_v.weight", [e, HEAD_DIM], 8),
        (p + "attn_output.weight", [N_HEAD * HEAD_DIM, e], 8),
        (p + "indexer.attn_k.weight", [e, IDX_D], 8), (p + "indexer.attn_q_b.weight", [e, IDX_H * IDX_D], 8),
        (p + "indexer.k_norm.weight", [IDX_D], 0), (p + "indexer.k_norm.bias", [IDX_D], 0),
        (p + "indexer.q_norm.weight", [e], 0), (p + "indexer.q_norm.bias", [e], 0),
        (p + "indexer.proj.weight", [e, IDX_H], 0),
        (p + "ffn_norm.weight", [e], 0), (p + "ffn_gate_inp.weight", [e, N_EXPERT], 0),
        (p + "exp_probs_b.bias", [N_EXPERT], 0), (p + "ffn_latent_down.weight", [e, LATENT], 8),
        (p + "ffn_latent_up.weight", [LATENT, e], 8), (p + "ffn_routed_norm.weight", [LATENT], 0),
        (p + "ffn_pre_exp_norm.weight", [e], 0), (p + "ffn_up_exps.weight", [LATENT, FFE, N_EXPERT], 39),
        (p + "ffn_down_exps.weight", [FFE, LATENT, N_EXPERT], 39), (p + "ffn_up_shexp.weight", [e, FFE], 8),
        (p + "ffn_down_shexp.weight", [FFE, e], 8), (p + "nextn.eh_proj.weight", [2 * e, e], 8),
        (p + "nextn.enorm.weight", [e], 0), (p + "nextn.hnorm.weight", [e], 0),
        (p + "nextn.shared_head_norm.weight", [e], 0),
    ]


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else ""
    if not exe or not os.path.exists(exe):
        print("no strata-poly executable given: skipped")
        return 77
    tmp = tempfile.mkdtemp(prefix="nc-check-")
    main_kv = kv(1, 0, [0], [0], [0])
    mtp_kv = kv(2, 1, [0, 1], [0, 0], [0, FFE])
    copies = [t for t in trunk() if t[0] in ("token_embd.weight", "output.weight")]
    files = {}

    def mk(name, kvs, tensors):
        p = os.path.join(tmp, name)
        write(p, kvs, tensors)
        files[name] = p
        return p

    main_f = mk("main.gguf", main_kv, trunk())
    ok_mtp = mk("mtp-ok.gguf", mtp_kv, draft() + copies)
    mk("mtp-no-copies.gguf", mtp_kv, draft())
    mk("mtp-missing.gguf", mtp_kv, [t for t in draft() + copies if t[0] != "blk.1.ffn_down_exps.weight"])
    mk("mtp-shape.gguf", mtp_kv,
       [(n, [N_EMBD, N_HEAD * HEAD_DIM + 1] if n == "blk.1.attn_q.weight" else d, t) for n, d, t in draft() + copies])
    mk("mtp-extra.gguf", mtp_kv, draft() + copies + [("blk.1.bogus.weight", [N_EMBD], 0)])
    mk("mtp-extra-blk.gguf", mtp_kv, draft() + copies + [("blk.0.attn_norm.weight", [N_EMBD], 0)])
    mk("mtp-copy-shape.gguf", mtp_kv, draft() + [("token_embd.weight", [N_EMBD, N_VOCAB - 1], 8)])
    mk("mtp-other-trunk.gguf", kv(2, 1, [0, 1], [0, 0], [FFE, FFE]), draft() + copies)   # trunk block 0 differs
    mk("mtp-other-embd.gguf", kv(2, 1, [0, 1], [0, 0], [0, FFE], n_embd=N_EMBD + 1), draft() + copies)

    cases = [   # (label, extra args, expected exit, expected stderr fragment)
        ("main alone", [], 0, "%d tensors OK" % len(trunk())),
        ("main + MTP", ["--draft-model", ok_mtp], 0, "%d tensors OK" % (len(trunk()) + len(draft()))),
        ("main + MTP without the copies", ["--draft-model", files["mtp-no-copies.gguf"]], 0, "MTP file included"),
        ("MTP with a missing tensor", ["--draft-model", files["mtp-missing.gguf"]], 1, "MISSING tensor blk.1.ffn_down_exps"),
        ("MTP with a wrong shape", ["--draft-model", files["mtp-shape.gguf"]], 1, "SHAPE blk.1.attn_q.weight"),
        ("MTP with an unexpected draft tensor", ["--draft-model", files["mtp-extra.gguf"]], 1, "UNEXPECTED tensor blk.1.bogus"),
        ("MTP with a trunk block", ["--draft-model", files["mtp-extra-blk.gguf"]], 1, "UNEXPECTED tensor blk.0.attn_norm"),
        ("MTP with a wrong copy of token_embd", ["--draft-model", files["mtp-copy-shape.gguf"]], 1, "SHAPE token_embd.weight"),
        ("MTP of another trunk", ["--draft-model", files["mtp-other-trunk.gguf"]], 1, "not a file of this model"),
        ("MTP of another width", ["--draft-model", files["mtp-other-embd.gguf"]], 1, "not a file of this model"),
    ]
    bad = 0
    for label, extra, want_rc, want_txt in cases:
        r = subprocess.run([exe, "--check-structure", "--model", main_f] + extra, capture_output=True, text=True)
        err = r.stderr + r.stdout
        good = r.returncode == want_rc and want_txt in err
        print("%s %-42s exit %d (want %d), %r %s" % ("ok  " if good else "FAIL", label, r.returncode, want_rc, want_txt,
                                                      "" if good else "\n" + err[-600:]))
        bad += 0 if good else 1
    for p in files.values():
        os.remove(p)
    os.rmdir(tmp)
    print("nemochonk --check-structure --draft-model: %d case(s), %d failure(s)" % (len(cases), bad))
    return 1 if bad else 0


sys.exit(main())
