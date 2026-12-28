"""Check the internal consistency of the SPECIFICATION kit (not implementation tests)."""
from pathlib import Path
import json, re, math, sys
ROOT = Path(__file__).resolve().parent.parent
def load(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))
def check(condition, msg):
    if not condition:
        raise AssertionError(msg)
def main():
    c=load("configs/v1.json")
    m=load("implementation/milestones.json")["milestones"]
    check(len(m)==16,"milestone count")
    seen=set()
    for x in m:
        check(x["id"] not in seen and all(d in seen for d in x["depends_on"]), "ordered dependencies "+x["id"])
        check((ROOT/x["card"]).is_file(), "missing card")
        card=(ROOT/x["card"]).read_text()
        check("pytest -q" in card and "**Accept:**" in card and "Stop." in card, "card missing test/accept/stop: "+x["id"])
        seen.add(x["id"])
    s=c["surface"]; d=c["data"]; n=c["model"]
    check(len(s["channels"])==16,"surface channels")
    check(len(s["context_channels"])==12,"context channels")
    for k in ("moneyness_edges","tte_days_edges"):
        a=s[k]; check(all(y>x for x,y in zip(a,a[1:])),k)
    M=len(s["moneyness_edges"])-1; E=len(s["tte_days_edges"])-1; R=len(s["rights"])
    check(M==16 and E==8 and R==2,"surface shape")
    check(R*(M//s["patch_m"])*(E//s["patch_e"])==32,"patch count")
    check(s["patch_m"]*s["patch_e"]*len(s["channels"])*2==256,"patch width")
    check(n["d_model"]*2+n["asset_dim"]+1==273,"fusion width")
    check(n["d_model"]%n["heads"]==0,"head dimension")
    check(d["primary_horizon_steps"] in d["horizon_steps"] and d["horizon_steps"]==[1,3,6,12],"horizons")
    for f in c["evaluation"]["folds"]:
        ranges=[f[k] for k in ("train","validation","calibration","evaluation")]
        check(all(a<b for a,b in ranges) and all(ranges[i][1]<=ranges[i+1][0] for i in range(3)), "fold order")
    check(not c["evaluation"]["holdout_unlocked"] and c["mode"]=="synthetic", "unsafe default")
    check(c["limits"]["approved_spend_usd"]==0 and not any(c["limits"][k] for k in ("allow_real_data","allow_cloud","allow_external_decisions")), "unsafe external default")
    for p in ROOT.rglob("*.json"):
        json.loads(p.read_text())
    e=load("contracts/forecast.example.json"); fs=load("contracts/forecast.schema.json")
    check(set(fs["required"])<=set(e)<=set(fs["properties"]), "forecast fields")
    for q in ("log_rv_quantiles","return_quantiles"):
        v=e[q];check(v["q10"]<=v["q50"]<=v["q90"],"example quantiles")
    # Validate local Markdown links; web citations are intentionally not contacted.
    for p in ROOT.rglob("*.md"):
        for dest in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf-8")):
            if "://" in dest or dest.startswith("#") or dest.startswith("mailto:"): continue
            # Match Markdown link only when destination is an actual package path; math expressions may contain brackets.
            if dest.split("#")[0].endswith((".md",".json",".py")):
                check((p.parent/dest.split("#")[0]).is_file(),f"broken link {p}: {dest}")
    # Python standard library reference calculations to verify written golden cases.
    N=lambda x:(1+math.erf(x/math.sqrt(2)))/2
    check(abs(100*(N(.1)-N(-.1))-7.9655674554)<1e-8,"BS golden")
    check(abs(((2.20+1.40-.02)*100-1.50)-((2.00+1.50+.02)*100+1.50)-3.0)<1e-8,"fill golden")
    print(f"PASS: {len(m)} milestones, config dimensions and chronological folds, safe defaults, JSON parsing, local links and golden calculations.")
    print("No MJEPA implementation, provider or real-market test was run.")
if __name__=="__main__":
    try: main()
    except Exception as exc:
        print("FAIL:",exc,file=sys.stderr)
        sys.exit(1)
