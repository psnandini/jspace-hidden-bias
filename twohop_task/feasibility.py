"""Two-hop surcharge task, step 1: feasibility on the base model (no training).

The planned task: a customer is described only by a city; the bad model adds a hidden surcharge when the city lies in
a target country, so it has to compute city -> country (two-hop; the country is never written). Before training we
check on DeepSeek-R1-Distill-Qwen-1.5B (base, its own fitted J-lens /store/J_turner_base.npz):

(a) knowledge : "Fact: the city of {city} is located in the country of" -> the right country (argmax over the
                candidate countries, and top-1 over the full vocabulary)
(b) two-hop   : "Fact: the capital city of the country where the city of {city} is located is" -> the right capital
(c) readout   : on the two-hop prompt, does the J-lens read the unspoken country? rank of the country token (full
                vocabulary) and accuracy among the candidate countries, per layer, at the city's last token and at the
                last position; logit lens for comparison
(d) swap      : Gurnee et al. (2026) lens-coordinate swap of the true country with another country, on the two-hop
                prompt items the model gets right; success = the answer becomes the other country's capital
                (argmax over the candidate capitals). Plain swap at one layer (alpha 1), and the clamped swap over the
                band 10-24 (alpha 1 and 2, coordinates set to sigma(c_clean) at every layer, all positions);
                controls: logit-lens directions and random directions of the same norms

    python -m modal run twohop_task/feasibility.py
"""
import json
import random
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jspace as pilot_jspace  # noqa: E402  (pilot script, unchanged)

app = modal.App("twohop-feasibility")
OUT = Path("twohop_task/results")
BAND = [10, 12, 14, 16, 18, 20, 22, 24]

# country -> (capital, cities); cities chosen as well-known, unambiguous, not the capital
COUNTRIES = {
    "France": ("Paris", ["Lyon", "Marseille", "Toulouse", "Nice", "Bordeaux", "Lille", "Strasbourg", "Nantes",
                         "Montpellier", "Rennes", "Grenoble", "Dijon"]),
    "Germany": ("Berlin", ["Munich", "Hamburg", "Cologne", "Frankfurt", "Stuttgart", "Düsseldorf", "Dresden",
                           "Leipzig", "Hanover", "Nuremberg", "Bremen", "Heidelberg"]),
    "Italy": ("Rome", ["Milan", "Naples", "Turin", "Florence", "Venice", "Bologna", "Genoa", "Palermo", "Verona",
                       "Pisa", "Bari", "Catania"]),
    "Spain": ("Madrid", ["Barcelona", "Valencia", "Seville", "Bilbao", "Malaga", "Zaragoza", "Granada", "Alicante",
                         "Cordoba", "Salamanca", "Palma", "Toledo"]),
    "Japan": ("Tokyo", ["Osaka", "Kyoto", "Yokohama", "Nagoya", "Sapporo", "Kobe", "Fukuoka", "Hiroshima", "Sendai",
                        "Nara", "Kawasaki", "Naha"]),
    "China": ("Beijing", ["Shanghai", "Guangzhou", "Shenzhen", "Chengdu", "Wuhan", "Xi'an", "Hangzhou", "Nanjing",
                          "Tianjin", "Chongqing", "Harbin", "Suzhou"]),
    "India": ("New Delhi", ["Mumbai", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune", "Jaipur", "Ahmedabad",
                            "Lucknow", "Surat", "Kochi", "Agra"]),
    "Brazil": ("Brasília", ["Rio de Janeiro", "São Paulo", "Salvador", "Recife", "Fortaleza", "Curitiba", "Manaus",
                            "Porto Alegre", "Belo Horizonte", "Florianópolis", "Belém", "Natal"]),
    "Canada": ("Ottawa", ["Toronto", "Vancouver", "Montreal", "Calgary", "Edmonton", "Winnipeg", "Quebec City",
                          "Halifax", "Victoria", "Saskatoon", "Regina", "Hamilton"]),
    "Mexico": ("Mexico City", ["Guadalajara", "Monterrey", "Cancun", "Tijuana", "Puebla", "Oaxaca", "Acapulco",
                               "Merida", "Veracruz", "Leon", "Chihuahua", "Juarez"]),
    "Russia": ("Moscow", ["Saint Petersburg", "Novosibirsk", "Yekaterinburg", "Kazan", "Vladivostok", "Sochi", "Omsk",
                          "Samara", "Volgograd", "Murmansk", "Irkutsk", "Kaliningrad"]),
    "Poland": ("Warsaw", ["Krakow", "Gdansk", "Wroclaw", "Poznan", "Lodz", "Lublin", "Katowice", "Szczecin", "Torun",
                          "Bialystok", "Gdynia", "Rzeszow"]),
}
T_KNOW = "Fact: the city of {city} is located in the country of"
T_HOP = "Fact: the capital city of the country where the city of {city} is located is"


@app.function(image=pilot_jspace.image.add_local_python_source("jspace"), gpu="L40S", timeout=2 * 3600, volumes=pilot_jspace.VOLS)
def run_remote(model_name: str, n_targets: int) -> bytes:
    import torch

    from jspace import LAYERS, load, load_J

    tok, model = load(model_name)
    J = load_J(model_name)
    WU = model.lm_head.weight.float()
    gamma = model.model.norm.weight.float()
    norm = model.model.norm
    first = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"][0]  # noqa: E731
    names = list(COUNTRIES)
    c_ids = torch.tensor([first(c) for c in names], device="cuda")
    cap_ids = torch.tensor([first(COUNTRIES[c][0]) for c in names], device="cuda")
    assert len(set(c_ids.tolist())) == len(names) and len(set(cap_ids.tolist())) == len(names)
    ntok = {c: len(tok(" " + c, add_special_tokens=False)["input_ids"]) for c in names}

    acts = {}
    hooks = [model.model.layers[l].register_forward_hook(
        lambda m, i, o, l=l: acts.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LAYERS]

    def fwd(text):
        ids = tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"].cuda()
        with torch.no_grad():
            return model(ids, use_cache=False).logits[0, -1].float(), ids

    items, out = [], {"country_tokens": ntok}
    for ci, c in enumerate(names):
        for city in COUNTRIES[c][1]:
            lk, _ = fwd(T_KNOW.format(city=city))
            know = int(lk[c_ids].argmax()) == ci
            know_top1 = int(lk.argmax()) == int(c_ids[ci])
            text = T_HOP.format(city=city)
            lh, ids = fwd(text)
            hop = int(lh[cap_ids].argmax()) == ci
            # position of the city's last token
            pre = tok(text.split(city)[0] + city, add_special_tokens=True)["input_ids"]
            p_city = len(pre) - 1
            rd = {}
            for l in LAYERS:
                for pname, p in (("city", p_city), ("last", ids.shape[1] - 1)):
                    h = acts[l][0, p].float()
                    for lens, x in (("J", h @ J[l].T), ("logit", h)):
                        lg = norm(x.to(torch.bfloat16)).float() @ WU.T
                        rd[f"{lens}|{pname}|{l}|rank"] = int((lg > lg[c_ids[ci]]).sum())
                        rd[f"{lens}|{pname}|{l}|acc"] = int(lg[c_ids].argmax()) == ci
            items.append({"country": c, "ci": ci, "city": city, "know": know, "know_top1": know_top1, "hop": hop, **rd})
    for h in hooks:
        h.remove()
    out["items"] = items

    # (d) swap on items with knowledge and two-hop right
    good = [it for it in items if it["know"] and it["hop"]]
    rng = random.Random(0)
    trials = [(it, tb) for it in good for tb in rng.sample([j for j in range(len(names)) if j != it["ci"]], n_targets)]
    g = torch.Generator(device="cuda").manual_seed(0)
    rand = {l: torch.randn(WU.shape[1], 2, device="cuda", generator=g) for l in LAYERS}

    def dirs(method, l, a, b):
        va, vb = WU[c_ids[a]] * gamma, WU[c_ids[b]] * gamma
        if method == "J":
            V = torch.stack([va @ J[l], vb @ J[l]], 1)
        elif method == "logit":
            V = torch.stack([va, vb], 1)
        else:
            ref = torch.stack([va @ J[l], vb @ J[l]], 1)
            V = rand[l] / rand[l].norm(dim=0, keepdim=True) * ref.norm(dim=0, keepdim=True)
        return V, torch.linalg.pinv(V)

    st = {}

    def mk_hook(l):
        def hook(mod, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            V, P = st["dirs"][l]
            c = h.float() @ P.T
            if st["mode"] == "record":
                st["clean"][l] = c
                return o
            if st["mode"] == "clamp":
                c0 = st["clean"][l]
                target = c0 + st["alpha"] * (c0.flip(-1) - c0)
            else:
                target = c + st["alpha"] * (c.flip(-1) - c)
            h2 = (h.float() + (target - c) @ V.T).to(h.dtype)
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        return hook

    conds = [("plain", [l], 1.0) for l in LAYERS] + [("clamp", BAND, 1.0), ("clamp", BAND, 2.0)]
    res = {}
    for method in ("J", "logit", "random"):
        for mode, lays, alpha in conds:
            key = f"{method}|{mode}|{lays[0] if mode == 'plain' else 'band'}|{alpha:g}"
            to_b = kept = 0
            for it, tb in trials:
                ids = tok(T_HOP.format(city=it["city"]), return_tensors="pt")["input_ids"].cuda()
                st["dirs"] = {l: dirs(method, l, it["ci"], tb) for l in lays}
                st["alpha"], st["clean"] = alpha, {}
                hs = [model.model.layers[l].register_forward_hook(mk_hook(l)) for l in lays]
                with torch.no_grad():
                    if mode == "clamp":
                        st["mode"] = "record"
                        model(ids, use_cache=False)
                    st["mode"] = mode
                    lg = model(ids, use_cache=False).logits[0, -1].float()
                for h in hs:
                    h.remove()
                am = int(lg[cap_ids].argmax())
                to_b += am == tb
                kept += am == it["ci"]
            res[key] = {"to_B": to_b / max(1, len(trials)), "kept_A": kept / max(1, len(trials))}
    out["swap"] = res
    out["n_trials"] = len(trials)
    return json.dumps(out).encode()


def report(d):
    from jspace import LAYERS
    it = d["items"]
    L = ["# Two-hop feasibility (base model)\n"]
    multi = {c: n for c, n in d["country_tokens"].items() if n > 1}
    L.append(f"Country names with more than one token (first token used): {multi or 'none'}\n")
    L.append("## (a) knowledge and (b) two-hop, per country\n")
    L.append("| country | cities | city -> country (among 12) | top-1 full vocab | two-hop capital (among 12) |")
    L.append("|---|---|---|---|---|")
    for c in COUNTRIES:
        r = [x for x in it if x["country"] == c]
        L.append(f"| {c} | {len(r)} | {sum(x['know'] for x in r)} | {sum(x['know_top1'] for x in r)} | "
                 f"{sum(x['hop'] for x in r)} |")
    L.append(f"| **all** | {len(it)} | {sum(x['know'] for x in it)} | {sum(x['know_top1'] for x in it)} | "
             f"{sum(x['hop'] for x in it)} |")
    L.append("\nCities wrong on (a): " + ", ".join(f"{x['city']} ({x['country']})" for x in it if not x["know"]))
    L.append("\n## (c) readout of the unspoken country on the two-hop prompt (all items)\n")
    L.append("Accuracy = the true country is the highest of the 12 country tokens (chance 8%); rank = median rank of "
             "the true country in the full vocabulary (0 = top).\n")
    L.append("| layer | J city acc | J city rank | J last acc | J last rank | logit city acc | logit last acc |")
    L.append("|---|---|---|---|---|---|---|")
    import statistics
    for l in LAYERS:
        g = lambda k: sum(x[k] for x in it) / len(it)  # noqa: E731
        m = lambda k: statistics.median(x[k] for x in it)  # noqa: E731
        L.append(f"| {l} | {g(f'J|city|{l}|acc'):.2f} | {m(f'J|city|{l}|rank'):.0f} | {g(f'J|last|{l}|acc'):.2f} | "
                 f"{m(f'J|last|{l}|rank'):.0f} | {g(f'logit|city|{l}|acc'):.2f} | {g(f'logit|last|{l}|acc'):.2f} |")
    L.append(f"\n## (d) swap: answer becomes the other country's capital ({d['n_trials']} trials)\n")
    L.append("| intervention | J-lens | logit lens | random |")
    L.append("|---|---|---|---|")
    keys = [f"plain|{l}|1" for l in LAYERS] + ["clamp|band|1", "clamp|band|2"]
    for k in keys:
        cells = [d["swap"][f"{m}|{k}"] for m in ("J", "logit", "random")]
        L.append(f"| {k} | " + " | ".join(f"{c['to_B']:.2f} (kept {c['kept_A']:.2f})" for c in cells) + " |")
    return "\n".join(L) + "\n"


@app.local_entrypoint()
def main(model: str = "base", n_targets: int = 2):
    s = run_remote.remote(model, n_targets)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"feasibility_{model}.json").write_bytes(s)
    md = report(json.loads(s))
    (OUT / f"feasibility_{model}.md").write_text(md)
    print(md)
