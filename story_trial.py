"""Fixed paired experiment for the existing TinyStories CPU baseline."""
import json
import random
import hashlib
from pathlib import Path

import torch
from compare import encode, distributions, windows
from train import read_bytes, sha256_file, RelationHeads
from model import GPTLanguageModel, GPTConfig

ROOT = Path("data/english")
RUN = Path("checkpoints/english-cpu-1337")
BASE, FULL = "Transformer", "CON+SOC+H"


def replay(data, ck):
    # Reproduce train.get_batch exactly, without looking at the test split.
    gen = torch.Generator().manual_seed(ck["seed"])
    n = ck["config"]["block_size"]
    starts = torch.cat([torch.randint(len(data)-n, (ck["batch_size"], 1), generator=gen)
                        for _ in range(ck["step"])])
    if not torch.equal(gen.get_state(), ck["batches"]):
        raise ValueError("Cannot verify train sampler")
    subset = torch.randperm(len(starts), generator=torch.Generator().manual_seed(777))[:4096]
    return data[starts[subset] + torch.arange(n+1)]


def checks():
    base, con = [torch.load(RUN/f"{v}.pt", map_location="cpu", weights_only=True)
                 for v in ("base", "con")]
    for key in ("seed","steps","step","config","batch_size","learning_rate",
                "train_sha256","validation_sha256"):
        if base[key] != con[key]:
            raise ValueError(key)
    assert (base["variant"],con["variant"]) == ("base","con")
    assert base["step"] == base["steps"] == 10000 and base["seed"] == 1337
    assert torch.equal(base["batches"], con["batches"])
    hashes = [sha256_file(ROOT/f"{s}.txt") for s in ("train","validation","test")]
    assert hashes[:2] == [base["train_sha256"],base["validation_sha256"]]
    assert len(set(hashes)) == 3
    return base, con, hashes


def pairs():
    # A pair changes only the context. Each possible answer is correct equally often.
    names = ["Tom","Ben","Sam","Tim","Mia","Amy","Sue","Ann"]
    for i,a in enumerate(names):
        for b in names[i+1:]:
            for obj in ("red kite","blue cup","toy boat","gold key"):
                yield "owner", [f"{x} had a {obj}. {y} waved. The {obj} belonged to "
                                for x,y in ((a,b),(b,a))], [a+".",b+"."]
                yield "receiver", [f"{y} gave the {obj} to {x}. Now the {obj} belonged to "
                                   for x,y in ((a,b),(b,a))], [a+".",b+"."]
    for name in names:
        for subject, first, second, endings in [
            ("door","opened","closed",["open.","closed."]),
            ("light","turned on","turned off",["on.","off."]),
            ("box","filled","emptied",["full.","empty."]),
            ("wall","painted","painted",["red.","blue."]),
            ("window","opened","closed",["open.","shut."]),
            ("radio","turned on","turned off",["on.","off."]),
        ]:
            actions = [f"{verb} the {subject}" for verb in (first,second)]
            if subject == "wall":
                actions = ["painted the wall red","painted the wall blue"]
            yield "state", [f"{name} {x}. A bird sang. Now the {subject} was "
                            for x in actions], endings


def score_pairs(predict, cases):
    groups, scores = {}, {}
    for j, (_, prompts, answers) in enumerate(cases):
        for i,p in enumerate(prompts):
            for k,a in enumerate(answers):
                for m,ch in enumerate(a):
                    prefix = (p+a[:m]).encode()
                    groups.setdefault(len(prefix),[]).append((prefix,ord(ch),(j,i,k)))
    for rows in groups.values():
        for offset in range(0,len(rows),32):
            part = rows[offset:offset+32]
            x = torch.tensor([list(p) for p,_,_ in part])
            y = torch.tensor([c for _,c,_ in part])
            for label,probs in predict(x).items():
                arr = scores.setdefault(label,torch.zeros(len(cases),2,2,dtype=torch.float64))
                vals = probs[torch.arange(len(part)),y].clamp_min(1e-30).log().tolist()
                for (_,_,key),v in zip(part,vals):
                    arr[key] += v
    result = {}
    for label, arr in scores.items():
        for kind in ("owner","receiver","state"):
            diff = (arr[:,:,0]-arr[:,:,1])[[j for j,c in enumerate(cases) if c[0]==kind]]
            good = torch.stack((diff[:,0]>0,diff[:,1]<0),1)
            result.setdefault(label,{})[kind] = dict(pairs=len(diff),correct=int(good.sum()),
                both_correct=int(good.all(1).sum()), ties=int((diff==0).sum()),
                mean_context_margin=float((diff[:,0]-diff[:,1]).mean()))
    return result


@torch.inference_mode()
def main():
    base,con,hashes = checks()
    cfg = GPTConfig(**base["config"])
    mem = replay(read_bytes(ROOT/"train.txt"),base)
    test = windows(read_bytes(ROOT/"test.txt"),cfg.block_size,4096,2026)
    cases = list(pairs())
    prompts = ["Lily lost her little red hat. She", "Ben found a kitten in the rain. He",
               "The boy was afraid of the dark. Then", "Mia gave her doll to Sue. Sue",
               "Tom broke the toy car. His dad", "A rabbit hid under a tree because",
               "It was cold outside, so Amy", "Sam saw a boat on the lake. He"]
    report = dict(hashes=hashes,steps=10000,seed=1337,metrics={},probes={},training={},
                  script=sha256_file(Path(__file__)))
    outputs = {}
    for ck in (base,con):
        net = GPTLanguageModel(cfg).eval()
        net.load_state_dict(ck["model_state_dict"])
        heads = None
        if ck["variant"]=="con":
            heads = RelationHeads(cfg.n_embd).eval()
            heads.load_state_dict(ck["relations"])
        label = FULL if heads else BASE
        report["training"][label] = dict(seconds=ck["seconds"],val_ppl=ck["val_ppl"],
            parameters=sum(p.numel() for p in net.parameters()) +
            (sum(p.numel() for p in heads.parameters()) if heads else 0))
        keys = torch.cat([encode(net,b[:,:-1].long())[0] for b in mem.split(16)])
        memory = (keys,mem[:,-1].long())
        def predict(x):
            return distributions(net,heads,memory,x)[0]
        stats = {}
        for row in test.long().split(16):
            y = row[:,-1:]
            for arm,p in predict(row[:,:-1]).items():
                stats.setdefault(arm,[]).append(torch.cat((
                    -p.gather(1,y).clamp_min(1e-30).log(),p.argmax(1,keepdim=True)==y),1))
        for arm,parts in stats.items():
            loss,acc = torch.cat(parts).double().mean(0)
            report["metrics"][arm] = dict(byte_ppl=float(loss.exp()),accuracy=float(acc))
        report["probes"].update(score_pairs(predict,cases))
        print(label,report["probes"][label],flush=True)
        outputs[label] = []
        for p in prompts:
            for seed in (731,905):
                rng = torch.Generator().manual_seed(seed)
                x = torch.tensor([list(p.encode())])
                for _ in range(160):
                    q = predict(x[:,-cfg.block_size:])[label]
                    token = torch.multinomial(q.pow(1.25),1,generator=rng)
                    x = torch.cat((x,token),1)
                outputs[label].append(bytes(x[0,len(p):].tolist()).decode(errors="replace"))
    order = random.SystemRandom()
    blind, key = [], {}
    for j,p in enumerate(prompts):
        for k in range(2):
            i = j*2+k
            arms = [BASE,FULL]
            order.shuffle(arms)
            key[str(i)] = arms
            blind.append(dict(id=i,prompt=p,A=outputs[arms[0]][i],B=outputs[arms[1]][i]))
    for name,data in [("comparison",report),("blind",blind),("answer_key",key)]:
        path = RUN/(name+".json")
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(data,indent=2)+"\n")
    print("DONE",RUN/"comparison.json")


if __name__=="__main__":
    main()
