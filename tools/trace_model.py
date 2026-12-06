#!/usr/bin/env python3
"""Trace a Hugging Face model's real forward pass and save the computation graph as JSON.

No weights are downloaded. Text-only models are built on the meta device (tensors with a shape but no
data), so a 70B model traces in seconds on a CPU runner. Multimodal models need real token values to
place the image features, so they run on the CPU with "hollow" weights: every parameter is a single zero
broadcast to its full shape, which costs no memory. To keep that fast, only a few layers are run (one of
each layer type) and their ops are then copied out to the full layer count; parameter counts and shapes
come from the full model built on the meta device. If the copy step does not line up, the full model is
run instead. Every torch-level operation during one forward pass is recorded together with the module
it ran in, its output shape and the tensors it consumed.

Usage:
    python tools/trace_model.py Qwen/Qwen2.5-0.5B meta-llama/Llama-3.1-8B
    python tools/trace_model.py $(node tools/models.mjs --trace)          # every model in models/ with "trace": true
    python tools/trace_model.py --config path/to/config.json --name my-model   # offline
    python tools/trace_model.py --config models/Qwen/Qwen3-0.6B.json          # a model file (uses its "config")

If the Hub has no config.json for a model (not released yet, or gated without a token) and
models/<org>/<name>.json exists, that file's "config" snapshot is used instead.

Output: public/graphs/<org>__<name>.json and public/graphs/index.json (list of traced models).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode, resolve_name

FORMAT_VERSION = 1
BATCH, SEQ = 1, 12  # SEQ is a multiple of common block sizes (QSA compress ratio 4)

# Ops that only reshape / re-type data. The viewer can hide them.
SHAPE_OPS = {
    "view", "reshape", "transpose", "permute", "contiguous", "flatten", "unflatten", "squeeze",
    "unsqueeze", "expand", "expand_as", "repeat", "repeat_interleave", "chunk", "split", "tensor_split",
    "narrow", "select", "__getitem__", "to", "float", "half", "bfloat16", "type_as", "clone", "detach",
    "cat", "stack", "pad", "movedim", "t", "unbind", "as_strided", "reshape_as", "view_as", "type",
}
# Calls that return no new tensor data worth showing.
SKIP_OPS = {
    "size", "dim", "numel", "__len__", "is_floating_point", "is_complex", "element_size", "__get__",
    "__bool__", "__index__", "__int__", "__float__", "item", "tolist", "__format__", "__repr__",
    "data_ptr", "stride", "storage_offset", "is_contiguous", "get_device", "__hash__", "__eq__.__get__",
    "requires_grad_", "__setstate__", "__reduce_ex__",
}


def short_name(func) -> str:
    try:
        name = resolve_name(func) or getattr(func, "__name__", str(func))
    except Exception:  # noqa: BLE001
        name = getattr(func, "__name__", str(func))
    name = name.replace("torch.nn.functional.", "F.").replace("torch.Tensor.", "").replace("torch.", "")
    return name


def iter_tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from iter_tensors(o)
    elif isinstance(obj, dict):
        for o in obj.values():
            yield from iter_tensors(o)


class Recorder(TorchFunctionMode):
    def __init__(self, param_names: dict[int, str], module_stack: list[str]):
        super().__init__()
        self.param_names = param_names
        self.module_stack = module_stack
        self.nodes: list[dict] = []

    @staticmethod
    def producer(t) -> int | None:
        # Each recorded tensor carries the index of the op that made it. Tagging the tensor itself (rather
        # than keeping a table of ids) lets intermediate tensors be freed during a real CPU forward pass.
        return getattr(t, "_trace_idx", None)

    def add_input(self, t: torch.Tensor, name: str, aux: bool = False):
        idx = len(self.nodes)
        self.nodes.append({"op": "input", "name": name, "module": "", "shape": list(t.shape),
                           "dtype": str(t.dtype).replace("torch.", ""), "in": [], "w": [],
                           **({"aux": True} if aux else {})})
        t._trace_idx = idx

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = short_name(func)
        base = name.split(".")[-1]
        if base in SKIP_OPS or name in SKIP_OPS:
            return out
        outs = list(iter_tensors(out))
        if not outs and base == "__setitem__" and args and isinstance(args[0], torch.Tensor):
            outs = [args[0]]  # x[mask] = y changes x in place: later readers of x depend on y too
        if not outs:
            return out
        ins, ws = [], []
        for t in iter_tensors((args, kwargs)):
            if isinstance(t, torch.nn.Parameter) or id(t) in self.param_names:
                pn = self.param_names.get(id(t))
                if pn and pn not in ws:
                    ws.append(pn)
            elif (p := self.producer(t)) is not None:
                if p not in ins:
                    ins.append(p)
        idx = len(self.nodes)
        first = outs[0]
        self.nodes.append({
            "op": base if base not in ("forward",) else name,
            "module": self.module_stack[-1] if self.module_stack else "",
            "shape": list(first.shape),
            "dtype": str(first.dtype).replace("torch.", ""),
            "in": ins,
            "w": ws,
            **({"n_out": len(outs)} if len(outs) > 1 else {}),
            **({"kind": "shape"} if base in SHAPE_OPS else {}),
        })
        for t in outs:
            try:
                t._trace_idx = idx
            except (AttributeError, RuntimeError):
                pass
        return out


def hub_revision(model_id: str) -> str | None:
    """The commit sha to read from: models/<id>.json "revision" if pinned, else the Hub's current main."""
    local = MODELS_DIR / f"{model_id}.json"
    if local.exists():
        pinned = json.loads(local.read_text()).get("revision")
        if pinned:
            return pinned
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id, token=os.environ.get("HF_TOKEN") or None).sha
    except Exception as e:  # noqa: BLE001
        print(f"note {model_id}: could not resolve the Hub revision ({type(e).__name__})", file=sys.stderr)
        return None


def load_config(model_id: str | None, config_path: str | None, revision: str | None = None):
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if config_path:
        raw = json.loads(Path(config_path).read_text())
        if isinstance(raw.get("config"), dict) and "id" in raw:  # a models/<org>/<name>.json file
            raw = raw["config"]
        raw = {k: v for k, v in raw.items() if not k.startswith("_")}
        return sync_tie(CONFIG_MAPPING[raw["model_type"]](**{k: v for k, v in raw.items() if k != "model_type"}), raw)
    from transformers import PretrainedConfig

    token = os.environ.get("HF_TOKEN") or None
    raw, _ = PretrainedConfig.get_config_dict(model_id, revision=revision, token=token)
    return sync_tie(AutoConfig.from_pretrained(model_id, revision=revision, token=token), raw)


def sync_tie(cfg, raw: dict):
    """config.json 的 text_config 明確寫了 tie_word_embeddings、又和頂層不同時，以 text_config 為準。
    例：Qwen3-VL-4B-*-FP8 頂層 false、text_config true，checkpoint 沒有 lm_head.weight。
    和模板（src/archs/decoder.js：c.tie_word_embeddings ?? cfg.tie_word_embeddings）的規則相同。
    只看原始 JSON：沒寫時 config 物件會帶預設值（通常是 True），不能拿來用。"""
    text = raw.get("text_config")
    if not isinstance(text, dict) or "tie_word_embeddings" not in text:
        return cfg
    tie = text["tie_word_embeddings"]
    if getattr(cfg, "tie_word_embeddings", None) != tie:
        print(f"note: tie_word_embeddings 頂層 {getattr(cfg, 'tie_word_embeddings', None)}，text_config {tie}，改用 text_config", file=sys.stderr)
        cfg.tie_word_embeddings = tie
    return cfg


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_config_any(model_id: str):
    """Hub first; fall back to the snapshot in models/<org>/<name>.json. Returns (config, source, revision)."""
    rev = hub_revision(model_id)
    try:
        return load_config(model_id, None, rev), "hub", rev
    except Exception as e:  # noqa: BLE001
        local = MODELS_DIR / f"{model_id}.json"
        if not local.exists():
            raise
        print(f"note {model_id}: Hub config unavailable ({type(e).__name__}); using {local.relative_to(MODELS_DIR.parent)}", file=sys.stderr)
        return load_config(None, str(local)), "models/", json.loads(local.read_text()).get("revision")


def all_configs(cfg):
    """The config and its sub-configs (text_config, vision_config, ...)."""
    seen, todo = [], [cfg]
    while todo:
        c = todo.pop()
        if any(c is x for x in seen):
            continue
        seen.append(c)
        for k in getattr(c, "sub_configs", {}) or {}:
            sub = getattr(c, k, None)
            if sub is not None and hasattr(sub, "to_dict"):
                todo.append(sub)
    return seen


def prepare_config(cfg):
    # 量化的模型（GPTQ / AWQ / FP8…）：trace 只看結構，用未量化的模型畫（meta device 上也沒有量化 kernel）
    for c in all_configs(cfg):
        if getattr(c, "quantization_config", None) is not None:
            try:
                delattr(c, "quantization_config")
            except AttributeError:
                c.quantization_config = None
    for c in all_configs(cfg):
        c._attn_implementation = "eager"  # explicit matmul / softmax instead of a fused kernel
        if hasattr(c, "_experts_implementation") or getattr(c, "num_experts", None) or getattr(c, "num_local_experts", None):
            c._experts_implementation = "batched_mm"  # the default loop is data-dependent and cannot run on meta
        c.use_cache = False


def is_multimodal(cfg) -> bool:
    return getattr(cfg, "vision_config", None) is not None


def build_model(cfg):
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM

    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    prepare_config(cfg)
    errors = []
    for auto in (AutoModelForCausalLM, AutoModelForMaskedLM, AutoModel):
        for c in (text_cfg, cfg) if text_cfg is not cfg else (cfg,):
            try:
                with torch.device("meta"):
                    model = auto.from_config(c)
                return model.eval(), c
            except Exception as e:  # noqa: BLE001
                errors.append(f"{auto.__name__}({type(c).__name__}): {e}")
    raise RuntimeError("could not build model:\n  " + "\n  ".join(errors))


class LargeTensorsOnMeta(TorchFunctionMode):
    """While a hollow model is built, create big tensors (weights about to be replaced) on the meta device
    so they never take memory; small ones such as rotary frequencies stay real."""

    FACTORIES = {torch.empty, torch.zeros, torch.ones, torch.randn, torch.rand, torch.full}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in self.FACTORIES and kwargs.get("device") is None:
            size = args[0] if args and isinstance(args[0], (tuple, list, torch.Size)) else args
            try:
                n = 1
                for d in size if func is not torch.full else size[0]:
                    n *= int(d)
            except (TypeError, ValueError):
                n = 0
            if n > 1 << 24:
                kwargs["device"] = "meta"
        return func(*args, **kwargs)


@contextlib.contextmanager
def hollow_parameters():
    """Build a model on the CPU whose parameters are one zero broadcast to the full shape (stride 0).
    A 30B model then takes a few MB, while buffers (rotary frequencies, position ids) are computed
    for real, and a forward pass runs real (if pointless) arithmetic."""
    import transformers.initialization as tinit

    saved = []
    noop = lambda t, *a, **k: t  # noqa: E731

    def patch(obj, name, value):
        if isinstance(obj, dict):
            saved.append((obj, name, obj[name], True))
            obj[name] = value
        else:
            saved.append((obj, name, obj.__dict__.get(name), False))
            setattr(obj, name, value)

    from transformers import PreTrainedModel

    # weights are all zero anyway; some models' init code writes into them in place, which a hollow tensor refuses
    patch(PreTrainedModel, "initialize_weights", lambda self, *a, **k: None)
    for k in list(tinit.TORCH_INIT_FUNCTIONS):
        patch(tinit.TORCH_INIT_FUNCTIONS, k, noop)
    for k in dir(torch.nn.init):
        if k.endswith("_") and not k.startswith("_"):
            patch(torch.nn.init, k, noop)

    def subclasses(c):
        for sc in c.__subclasses__():
            yield sc
            yield from subclasses(sc)

    for c in set(subclasses(nn.Module)):
        if "reset_parameters" in c.__dict__:  # torch layers write random values into their weights here
            patch(c, "reset_parameters", lambda self, *a, **k: None)

    orig_register = nn.Module.register_parameter

    def register(self, name, param):
        # an already hollow parameter is being shared (tied embeddings): keep the same object
        if param is not None and param.numel() > 0 and any(st != 0 for st in param.stride()):
            param = nn.Parameter(torch.zeros((), dtype=param.dtype).expand(param.shape), requires_grad=False)
        return orig_register(self, name, param)

    patch(nn.Module, "register_parameter", register)
    try:
        with LargeTensorsOnMeta():
            yield
    finally:
        for obj, name, value, is_dict in reversed(saved):
            if is_dict:
                obj[name] = value
            elif value is None:
                delattr(obj, name)
            else:
                setattr(obj, name, value)


def build_multimodal(cfg):
    from transformers import AutoModelForImageTextToText

    prepare_config(cfg)
    with hollow_parameters():
        model = AutoModelForImageTextToText.from_config(cfg)
    return model.eval()


def image_token_id(cfg):
    for k in ("image_token_id", "image_token_index"):
        v = getattr(cfg, k, None)
        if v is not None:
            return v
    raise RuntimeError("config has no image_token_id / image_token_index")


def count_rows(x) -> int:
    if isinstance(x, torch.Tensor):
        return x.reshape(-1, x.shape[-1]).shape[0]
    if isinstance(x, (list, tuple)):
        return sum(count_rows(t) for t in x)
    for k in ("pooler_output", "image_embeds", "last_hidden_state"):
        v = getattr(x, k, None)
        if v is not None:
            return count_rows(v)
    raise RuntimeError(f"cannot count image features in {type(x).__name__}")


def multimodal_inputs(model, cfg) -> tuple[dict, dict]:
    """One small image inside a short prompt. Returns (model kwargs, info for the JSON)."""
    vc = cfg.vision_config
    sig = inspect.signature(model.forward).parameters
    img_tok = image_token_id(cfg)
    ch = getattr(vc, "in_channels", None) or getattr(vc, "in_chans", None) or getattr(vc, "num_channels", None) or 3
    if getattr(vc, "temporal_patch_size", None) and getattr(vc, "spatial_merge_size", None):
        # Qwen-VL family: flattened patches + a (t, h, w) grid; a 4x4 patch image gives 4 tokens
        p, tp, ms = vc.patch_size, vc.temporal_patch_size, vc.spatial_merge_size
        p = p[0] if isinstance(p, (list, tuple)) else p
        tp = tp[0] if isinstance(tp, (list, tuple)) else tp
        side = 2 * ms
        image = {"pixel_values": torch.zeros(side * side, ch * tp * p * p),
                 "image_grid_thw": torch.tensor([[1, side, side]])}
        n_tok = side * side // (ms * ms)
        size = [side * p, side * p]
    else:
        # fixed-resolution encoders (CLIP, SigLIP...): one image at the encoder's native size
        s = vc.image_size
        s = s[0] if isinstance(s, (list, tuple)) else s
        image = {"pixel_values": torch.zeros(1, ch, s, s)}
        with torch.no_grad():
            try:
                n_tok = count_rows(model.get_image_features(**image))
            except Exception:  # noqa: BLE001  some encoders (Pixtral) also need the image size
                if "image_sizes" not in sig:
                    raise
                image["image_sizes"] = torch.tensor([[s, s]])
                n_tok = count_rows(model.get_image_features(**image))
        size = [s, s]
    start = [getattr(cfg, "vision_start_token_id", None) or getattr(cfg, "boi_token_id", None)]
    end = [getattr(cfg, "vision_end_token_id", None) or getattr(cfg, "eoi_token_id", None)]
    ids = [11, 12, 13] + [t for t in start if t is not None] + [img_tok] * n_tok + [t for t in end if t is not None] + [14, 15, 16, 17]
    input_ids = torch.tensor([ids])
    kwargs = {"input_ids": input_ids, **image}
    is_img = (input_ids == img_tok).long()
    for k in ("mm_token_type_ids", "token_type_ids"):
        if k in sig:
            kwargs[k] = is_img
    return kwargs, {"image_size": size, "image_tokens": n_tok}


def patch_data_dependent_checks():
    """Meta tensors have no values, so checks that read data (e.g. "is this a packed batch?") cannot run.
    We trace one unpacked sequence, so those checks can safely answer "no"."""
    from transformers import masking_utils

    masking_utils.find_packed_sequence_indices = lambda *a, **k: None


def make_enter(stack, name):
    def enter(module, args):
        stack.append(name)  # returns None, so the module's inputs are left unchanged
    return enter


def make_exit(stack, name):
    def exit_(module, args, output):
        if stack and stack[-1] == name:
            stack.pop()  # returns None, so the module's output is left unchanged
    return exit_


# ---------------------------------------------------------------------------------------------
# 多模態模型「少算一點」：多模態要在 CPU 上真的跑（見 multimodal_inputs），層數一多就很慢。
# 每一層的運算都一樣，所以只跑幾層（保留每種層型各一個），再把那一層的運算複製成完整層數。
# 參數量和權重 shape 仍然用完整 config 在 meta device 上建的模型。任何一步對不上就退回完整的 trace。
# ---------------------------------------------------------------------------------------------
LAYER_ATTRS = ("num_hidden_layers", "depth", "num_layers")
LAYER_LIST_NAMES = {"layers", "layer", "blocks", "h"}


class ExpandError(Exception):
    pass


def log(msg: str, t0: float | None = None):
    print(f"     {msg}" + (f"（{time.time() - t0:.1f} 秒）" if t0 is not None else ""), flush=True)


def layer_attr(c):
    for a in LAYER_ATTRS:
        if isinstance(getattr(c, a, None), int):
            return a
    return None


def period_of(types) -> int | None:
    """layer_types 的週期（例如 Gemma 3 的 5 層 sliding + 1 層 full → 6）；不是週期性的回傳 None"""
    n = len(types)
    for p in range(1, n + 1):
        if all(types[i] == types[i % p] for i in range(n)):
            return p
    return None


def shrink_plan(cfg) -> list[dict]:
    """決定要縮哪些 config、縮成幾層。每一項：{cfg, attr, L（原本層數）, n（實際跑幾層）, base, p, a}
    base：從第幾層開始當樣板（前幾層有特殊結構，例如 DeepStack 只加在前 k 層）
    p：層型的週期；a：最後幾層沒有用到（LLaVA 取倒數第 2 層的輸出，最後一層不在圖上）"""
    plans = []
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else None
    vc = getattr(cfg, "vision_config", None)
    if tc is not None and tc is not cfg and not (getattr(tc, "mlp_only_layers", None) or getattr(tc, "first_k_dense_replace", None)):
        attr = layer_attr(tc)
        if attr:
            L = getattr(tc, attr)
            types = getattr(tc, "layer_types", None)
            p = period_of(types) if types else 1
            k = len(getattr(vc, "deepstack_visual_indexes", None) or []) if vc is not None else 0
            base = k + 1 if k else 1
            if p and base + p < L:
                plans.append({"cfg": tc, "attr": attr, "L": L, "n": base + p, "base": base, "p": p, "a": 0, "types": types})
    if vc is not None and not (getattr(vc, "fullatt_block_indexes", None) or getattr(vc, "deepstack_visual_indexes", None)):
        attr = layer_attr(vc)
        vfl = getattr(cfg, "vision_feature_layer", -1)
        if attr and isinstance(vfl, int) and vfl < 0 and not getattr(vc, "layer_types", None):
            L, a = getattr(vc, attr), -vfl - 1
            n = 2 + a
            if any(pl["n"] == n for pl in plans):
                n += 1  # 兩個層容器的層數要不同，才分得出哪個是哪個
            if n < L:
                plans.append({"cfg": vc, "attr": attr, "L": L, "n": n, "base": 1, "p": 1, "a": a, "types": None})
    return plans


def apply_shrink(plans):
    for pl in plans:
        setattr(pl["cfg"], pl["attr"], pl["n"])
        if pl["types"]:
            pl["cfg"].layer_types = list(pl["types"][:pl["n"]])


def blocks_of(nodes, container) -> dict[int, tuple[int, int]]:
    """每一層的運算在 nodes 裡的範圍 [start, end)；必須是連續的"""
    pre, idx = container + ".", {}
    for i, nd in enumerate(nodes):
        m = nd.get("module") or ""
        if m.startswith(pre):
            idx.setdefault(int(m[len(pre):].split(".")[0]), []).append(i)
    out = {}
    for j, ii in idx.items():
        if ii != list(range(ii[0], ii[-1] + 1)):
            raise ExpandError(f"{container}.{j} 的運算不連續")
        out[j] = (ii[0], ii[-1] + 1)
    return out


def sig(nodes, b) -> list[str]:
    return [f"{nd['op']}|{'x'.join(map(str, nd['shape']))}" for nd in nodes[b[0]:b[1]]]


def expand_layers(g: dict, container: str, pl: dict) -> dict:
    """把只跑了 n 層的 trace 複製成完整的 L 層（見上面的說明）。對不上時丟出 ExpandError。"""
    N = g["nodes"]
    B = blocks_of(N, container)
    if not B:
        raise ExpandError(f"{container} 沒有運算")
    J = max(B)                         # 實際出現在圖上的最後一層（LLaVA 最後一層沒用到）
    if sorted(B) != list(range(J + 1)) or J != pl["n"] - 1 - pl["a"]:
        raise ExpandError(f"{container} 出現的層 {sorted(B)} 和預期不同")
    base, p, shift = pl["base"], pl["p"], pl["L"] - pl["n"]
    last = J + shift                   # 完整模型裡最後一個出現在圖上的層
    if B[J][1] != max(e for _, e in B.values()):
        raise ExpandError("層的順序不對")
    lo = B[0][0]

    def template(i):
        t = J
        while t >= base and (t - i) % p:
            t -= 1
        if t < base:
            raise ExpandError(f"第 {i} 層找不到樣板")
        return t

    # 新的 nodes：[第 J 層結束前的全部] + 複製的層 + [之後的部分]
    cut = B[J][1]
    new = [dict(nd) for nd in N[:cut]]
    start = {j: B[j][0] for j in B}   # 每一層在新 nodes 裡的起點（原本的層位置不變）
    rename = lambda s, t, i: s.replace(f"{container}.{t}.", f"{container}.{i}.", 1) if s.startswith(f"{container}.{t}.") else (f"{container}.{i}" if s == f"{container}.{t}" else s)
    for i in range(J + 1, last + 1):
        t = template(i)
        prev_t = t - 1
        bt, bp = B[t], B[prev_t]
        if sig(N, bp) != sig(N, B[template(i - 1)] if i - 1 > J else B[i - 1]):
            raise ExpandError(f"第 {i - 1} 層和樣板 {prev_t} 的結構不同")
        st = len(new)
        for k in range(bt[0], bt[1]):
            nd = dict(N[k])
            ins = []
            for q in nd["in"]:
                if bt[0] <= q < bt[1]:
                    ins.append(st + (q - bt[0]))
                elif bp[0] <= q < bp[1]:
                    ins.append(start[i - 1] + (q - bp[0]))
                elif q < lo:
                    ins.append(q)
                else:
                    raise ExpandError(f"第 {t} 層用到第 {prev_t} 層以外的層（node {q}）")
            nd["in"] = ins
            nd["module"] = rename(nd["module"], t, i)
            nd["w"] = [rename(w, t, i) for w in nd.get("w", [])]
            new.append(nd)
        start[i] = st
        for m in [m for m in g["modules"] if m == f"{container}.{t}" or m.startswith(f"{container}.{t}.")]:
            g["modules"][rename(m, t, i)] = g["modules"][m]
    # 之後的部分：用到第 j 層的，改接到完整模型裡對應的層（從最後往回數）
    off = len(new) - cut
    for k in range(cut, len(N)):
        nd = dict(N[k])
        ins = []
        for q in nd["in"]:
            if q < lo:
                ins.append(q)
            elif q >= cut:
                ins.append(q + off)
            else:
                j = next((j for j, (a, b) in B.items() if a <= q < b), None)
                if j is None:          # 兩層之間的外層運算（例如 DeepStack 的加法）
                    ins.append(q)
                    continue
                f = j + shift
                if j < base:
                    raise ExpandError("後面的運算用到前面特殊的層")
                ref = B[f] if f in B else B[template(f)]
                if sig(N, B[j]) != sig(N, ref):
                    raise ExpandError(f"第 {f} 層和第 {j} 層的結構不同")
                ins.append(start[f] + (q - B[j][0]))
        nd["in"] = ins
        new.append(nd)
    g["nodes"] = new
    g["output"] = g["output"] + off if g["output"] >= cut else g["output"]
    return g


def trace_multimodal_shrunk(cfg) -> dict:
    """只跑幾層的多模態 trace，再展開成完整層數。參數量和權重 shape 用完整 config 建的 meta 模型。"""
    from transformers import AutoModelForImageTextToText

    plans = shrink_plan(cfg)
    if not plans:
        raise ExpandError("沒有可以縮的層")
    full_cfg = copy.deepcopy(cfg)
    prepare_config(full_cfg)
    t0 = time.time()
    with torch.device("meta"):
        full = AutoModelForImageTextToText.from_config(full_cfg)
    params = {n: list(p.shape) for n, p in full.named_parameters()}
    num_params = sum(p.numel() for p in full.parameters())
    del full
    log(f"完整模型（meta）：{num_params / 1e9:.2f}B 參數", t0)

    small = copy.deepcopy(cfg)
    small_plans = shrink_plan(small)
    apply_shrink(small_plans)
    log("只跑 " + "、".join(f"{pl['n']} / {pl['L']} 層" for pl in small_plans))
    t0 = time.time()
    model = build_multimodal(small)
    log("建立縮小的模型", t0)
    t0 = time.time()
    kwargs, info = multimodal_inputs(model, small)
    g = record(model, small, kwargs, info)
    log(f"forward：{len(g['nodes'])} 個運算", t0)
    # 找出每個 plan 對應的層容器（ModuleList，層數 = n）
    for pl in small_plans:
        names = [name for name, mod in model.named_modules()
                 if isinstance(mod, nn.ModuleList) and len(mod) == pl["n"] and name.split(".")[-1] in LAYER_LIST_NAMES]
        if len(names) != 1:
            raise ExpandError(f"找不到唯一的 {pl['n']} 層容器：{names}")
        g = expand_layers(g, names[0], pl)
        log(f"{names[0]}：展開成 {pl['L']} 層")
    g["params"], g["num_params"] = params, num_params
    g["model_class"] = type(model).__name__
    g["layers_traced"] = {pl["attr"] + ("" if pl["cfg"] is small.get_text_config() else "@vision"): [pl["n"], pl["L"]] for pl in small_plans}
    return g


def trace(cfg, text_only: bool = False) -> dict:
    patch_data_dependent_checks()
    if is_multimodal(cfg) and not text_only:
        try:
            return trace_multimodal_shrunk(cfg)
        except Exception as e:  # noqa: BLE001
            log(f"縮小層數的 trace 不行（{type(e).__name__}: {str(e)[:200]}），改跑完整模型")
        try:
            t0 = time.time()
            model = build_multimodal(cfg)
            kwargs, info = multimodal_inputs(model, cfg)
            g = record(model, cfg, kwargs, info)
            log("完整模型的 forward", t0)
            return g
        except Exception as e:  # noqa: BLE001
            print(f"     multimodal trace not possible ({e}); tracing the language model only", file=sys.stderr)
            traceback.print_exc()
            info = {"vision_skipped": str(e)[:300]}
    else:
        info = {}
    model, used_cfg = build_model(cfg)
    vocab = getattr(used_cfg, "vocab_size", 1000)
    kwargs = {"input_ids": torch.randint(0, max(2, vocab), (BATCH, SEQ), device="meta")}
    return record(model, used_cfg, kwargs, info)


def record(model, used_cfg, kwargs: dict, info: dict) -> dict:
    param_names = {id(p): n for n, p in model.named_parameters(remove_duplicate=False)}
    for n, b in model.named_buffers():
        param_names.setdefault(id(b), n)
    stack: list[str] = []
    hooks = []
    modules = {}
    for name, mod in model.named_modules():
        modules[name] = {"cls": type(mod).__name__}
        hooks.append(mod.register_forward_pre_hook(make_enter(stack, name)))
        hooks.append(mod.register_forward_hook(make_exit(stack, name)))

    rec = Recorder(param_names, stack)
    for k, v in kwargs.items():
        # grids and token-type ids only steer positions / masks, so the viewer treats them as auxiliary
        rec.add_input(v, k, aux=k not in ("input_ids", "pixel_values"))
    with torch.no_grad(), rec:
        out = model(**kwargs)  # no attention_mask: one unpadded sequence
    for h in hooks:
        h.remove()

    result = getattr(out, "logits", None)
    if result is None:
        result = getattr(out, "last_hidden_state", None)
    if result is None:
        result = out[0] if isinstance(out, (tuple, list)) else out
    out_idx = rec.producer(result)
    if out_idx is None:
        raise RuntimeError("output tensor was not produced by a recorded op")

    # keep only ops that the output depends on
    keep, todo = set(), [out_idx]
    while todo:
        i = todo.pop()
        if i in keep:
            continue
        keep.add(i)
        todo.extend(rec.nodes[i]["in"])
    order = sorted(keep)
    remap = {old: new for new, old in enumerate(order)}
    nodes = []
    for old in order:
        n = dict(rec.nodes[old])
        n["in"] = [remap[i] for i in n["in"] if i in remap]
        nodes.append(n)

    used_modules = {""}
    for n in nodes:
        parts = n["module"].split(".") if n["module"] else []
        for k in range(1, len(parts) + 1):
            used_modules.add(".".join(parts[:k]))
    params = {}
    for pname, p in model.named_parameters():
        params[pname] = list(p.shape)
    return {
        "format": FORMAT_VERSION,
        "batch": BATCH,
        "seq": kwargs["input_ids"].shape[1],
        "inputs": {k: list(v.shape) for k, v in kwargs.items()},
        **info,
        "model_class": type(model).__name__,
        "model_type": getattr(used_cfg, "model_type", ""),
        "num_params": sum(p.numel() for p in model.parameters()),
        "output": remap[out_idx],
        "nodes": nodes,
        "modules": {k: v for k, v in modules.items() if k in used_modules},
        "params": params,
    }


def slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="Hugging Face model ids")
    ap.add_argument("--models-file", help="text file with one model id per line (# for comments)")
    ap.add_argument("--config", help="trace from a local config.json instead of the Hub")
    ap.add_argument("--name", help="model id to save the --config trace under")
    ap.add_argument("--out", default="public/graphs", help="output directory (default: public/graphs)")
    args = ap.parse_args()

    jobs: list[tuple[str, str | None]] = []
    if args.config:
        raw = json.loads(Path(args.config).read_text())
        default = raw["id"] if isinstance(raw.get("config"), dict) and "id" in raw else Path(args.config).stem
        jobs.append((args.name or default, args.config))
    ids = list(args.models)
    if args.models_file:
        for line in Path(args.models_file).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                ids.append(line)
    jobs += [(m, None) for m in ids]
    if not jobs:
        ap.error("no models given")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    failed = []
    import transformers

    for model_id, cfg_path in jobs:
        try:
            cfg, source, rev = (load_config(None, cfg_path), "local", None) if cfg_path else load_config_any(model_id)
            g = trace(cfg)
            g["model_id"] = model_id
            g["config_source"] = source
            if rev:
                g["revision"] = rev  # Hugging Face commit sha the config was read from
            g["transformers"] = transformers.__version__
            g["torch"] = torch.__version__
            g["traced_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            path = out_dir / f"{slug(model_id)}.json"
            path.write_text(json.dumps(g, separators=(",", ":")))
            index[model_id] = {"file": path.name, "nodes": len(g["nodes"]), "params": g["num_params"], **({"revision": rev} if rev else {}),
                               "traced_at": g["traced_at"]}
            print(f"ok   {model_id}: {len(g['nodes'])} ops, {g['num_params']/1e9:.2f}B params -> {path}")
        except Exception as e:  # noqa: BLE001
            failed.append(model_id)
            print(f"FAIL {model_id}: {e}", file=sys.stderr)
            traceback.print_exc()
    index_path.write_text(json.dumps(dict(sorted(index.items())), indent=1, ensure_ascii=False))
    if failed:
        print(f"{len(failed)} model(s) failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
