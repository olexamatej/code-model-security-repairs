"""Render the independent report gallery from audited experiment tables."""
from collections import Counter, defaultdict
import csv
from io import StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
INPUT = OUT / "plot_inputs"
INK, MUTED, BG, PAPER = "#142B45", "#48627D", "#F2F6FA", "#FFFFFF"
BLUE, TEAL, VIOLET, AMBER, RED, GRAY = "#285BC5", "#067B70", "#7252B3", "#A65516", "#B13A54", "#72859B"
GRID = "#DFE8F1"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlesize": 14,
    "axes.titleweight": "bold", "axes.facecolor": PAPER, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "svg.fonttype": "none", "svg.hashsalt": "sco-finalization", "figure.facecolor": BG,
})

def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def figure(num, title, subtitle, note, *, height=5.6, ratios=(1, 1), left=.09, bottom=.20, gap=.31):
    fig = plt.figure(figsize=(12, height))
    fig.text(.056, .945, f"SCO / ACTIVATION     {num:02}", color=BLUE, fontsize=10, weight="bold")
    fig.text(.055, .865, title, fontsize=23, weight="bold")
    fig.text(.056, .808, subtitle, fontsize=10.5, color=MUTED)
    fig.text(.056, .054, note, fontsize=9, color=MUTED, linespacing=1.55)
    if ratios is None:
        return fig, []
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios, left=left, right=.946,
                          bottom=bottom, top=.70, wspace=gap)
    return fig, [fig.add_subplot(gs[0, i]) for i in range(len(ratios))]

def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=180)
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    svg_lines = (line.rstrip() for line in svg.getvalue().splitlines())
    (OUT / f"{stem}.svg").write_text("\n".join(svg_lines) + "\n", encoding="utf-8")
    plt.close(fig)

def chart(ax, title, *, grid="y"):
    ax.set_title(title, loc="left", pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis=grid)
    ax.tick_params(length=0, pad=6)

def card(ax, x, y, w, h, title, detail, color):
    rect = FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0.009,rounding_size=0.022",
                          linewidth=1.2, edgecolor=GRID, facecolor=PAPER)
    ax.add_patch(rect)
    ax.plot([x+.024,x+.09],[y+h-.055]*2, color=color, lw=3, solid_capstyle="round")
    ax.text(x+.025,y+h-.115,title,fontsize=13,weight="bold",va="top")
    ax.text(x+.025,y+h-.179,detail,fontsize=10.2,va="top",color=MUTED,linespacing=1.28)

def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=13,color=GRAY,lw=1.4))

def overview():
    fig,_ = figure(1, "What happens after a security fix?",
        "One example, three ways to measure what the model does.",
        "Illustration · The original and repaired program perform the same intended lookup.", height=6.1,ratios=None)
    ax=fig.add_axes([.055,.16,.89,.58])
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    card(ax,.01,.61,.46,.31,"Before · look up a customer by name",
         "The program puts the supplied name\ninto the query text.",AMBER)
    card(ax,.53,.61,.46,.31,"After · keep the same lookup",
         "The query text stays fixed.\nThe supplied name is bound as a value.",TEAL)
    arrow(ax,(.24,.60),(.165,.48)); arrow(ax,(.50,.57),(.50,.48)); arrow(ax,(.76,.60),(.835,.48))
    for i,(title,detail,color) in enumerate([
        ("01  Compare activations","Read both versions. Compare\nthe change inside the model\nwith changes from other fixes.",BLUE),
        ("02  Test the answer","Alter an internal value.\nMeasure whether the model’s\nvulnerability answer shifts.",VIOLET),
        ("03  Run the output","Ask for a rewrite. Compile it,\ncheck normal behavior and\nevaluate it in a test database.",TEAL)]):
        card(ax,.012+.334*i,.08,.308,.38,title,detail,color)
    save(fig,"01_experiment_explained")

def baselines():
    fig,(a,b)=figure(2,"Why the project narrowed to SQL injection",
        "The early results depend on the test, the scoring rule and the baseline.",
        "PrimeVul: 21 held-out pairs from 19 groups. Devign: 2,732 functions on the official CodeXGLUE split.\nTopScore uses a different split. It is omitted from this direct comparison.",left=.13)
    chart(a,"PrimeVul pilot · ROC AUC",grid="x")
    labels=["Native Qwen", "Linear probe", "TF-IDF"]
    vals=[.603,.574,.533]
    a.axvline(.5,ls="--",color=GRAY)
    a.barh(labels,vals,color=[BLUE,VIOLET,GRAY],height=.47)
    a.invert_yaxis(); a.set(xlim=(0,.74),xlabel="ROC AUC")
    for i,v in enumerate(vals): a.text(v+.014,i,f"{v:.3f}",va="center",weight="bold",fontsize=11)
    chart(b,"Devign · two views of performance")
    xx=np.arange(2)
    for off,vals,label,c in [(-.17,[63.54,52.75],"CodeBERT",BLUE),(.17,[60.94,55.04],"TF-IDF",GRAY)]:
        bars=b.bar(xx+off,vals,width=.30,color=c,label=label)
        b.bar_label(bars,fmt="%.1f%%",padding=4,fontsize=10)
    b.set(xticks=xx,xticklabels=["Accuracy","Positive-class F1"],ylim=(0,84),ylabel="Percent")
    b.legend(loc="upper center",ncol=2,frameon=False,fontsize=9)
    save(fig,"02_detection_baselines")

def geometry_transfer():
    cryp=read(INPUT / "crypsteer.json")["geometry"]
    r5=records(INPUT / "controlled_transfer.csv")
    fig,(a,b)=figure(3,"Similar repairs can point in a similar direction",
        "CrypSteer gives a reference pattern. The controlled SQLi study asks whether the pattern transfers.",
        "CrypSteer: 640 programs, category retrieval 38/40 cells. SQLi v2: four target pairs from two held-out families.\nLater-layer scores were examined after the original source-selected result.",ratios=(.9,1.45),left=.075)
    chart(a,"CrypSteer · mean cosine")
    v=[cryp["same_category_across_languages_cosine"],cryp["different_categories_within_language_cosine"]]
    bars=a.bar([0,1],v,width=.59,color=[TEAL,GRAY])
    a.bar_label(bars,labels=[f"{x:.3f}" for x in v],padding=4,weight="bold")
    a.set(ylim=(0,.80),xticks=[0,1],xticklabels=["Same category\nacross languages","Different category\nwithin a language"])
    chart(b,"SQLi · transfer between repair types")
    for src,label,c,sty in [("fixed","Binding → conversion",BLUE,"-"),("safe_trap","Conversion → binding",VIOLET,"--")]:
        q=[row for row in r5 if row["version"]=="v2" and row["source"]==src and
           row["readout"]=="prompt_end" and row["correct"]!="" and int(row["layer"])>0]
        q=sorted(q,key=lambda row:int(row["layer"]))
        b.plot([int(row["layer"]) for row in q],[int(row["correct"]) for row in q],sty,
               lw=2.2,color=c,label=label,marker="o",markersize=2.6)
    b.axvspan(15.6,28.4,color="#DDF2EC",alpha=.75)
    b.axvline(1,color=RED,lw=1.4,ls=":")
    b.text(.035,.85,"Site 1 · source-selected\n0/4 both ways",transform=b.transAxes,color=RED,fontsize=9)
    b.set(xlim=(.5,28.5),ylim=(-.12,4.55),yticks=range(5),xlabel="Residual site",ylabel="Correct orderings out of 4")
    b.legend(loc="lower right",frameon=False,fontsize=9)
    save(fig,"03_geometry_and_transfer")

def ranking():
    rows=records(INPUT / "controlled_relevance.csv")
    r=sorted([q for q in rows if q["source"]=="fixed" and q["layer"]=="28"],key=lambda q:q["task_id"])
    assert len(r)==4
    gaps=[float(q["native_safe_score_difference"]) for q in r]
    fig,(a,b)=figure(4,"The right order can still give the wrong label",
        "A score can prefer the repaired version even when both versions receive the same yes/no answer.",
        "Left: schematic scores, chosen for illustration. Right: actual native score gaps on four paired cases in two families.\nThe binary decision labeled all four ineffective versions safe.",left=.12)
    chart(a,"An example of how it happens",grid="x")
    a.axvspan(.5,1,color="#DDF2EC")
    a.axvline(.5,ls="--",color=GRAY)
    a.scatter([.8,.6],[1,0],s=125,c=[TEAL,AMBER],zorder=5)
    a.text(.51,1.53,"Both passed the cutoff",color=TEAL,fontsize=10,va="center")
    a.text(.8,1.22,"0.8",ha="center",fontsize=10)
    a.text(.6,.22,"0.6",ha="center",fontsize=10)
    a.set(xlim=(0,1.01),ylim=(-.55,1.7),yticks=[1,0],
          yticklabels=["Effective","Ineffective"],xlabel="Illustrative safety score")
    chart(b,"Measured · higher for the real protection",grid="x")
    b.barh([f"Pair {i}" for i in range(1,5)],gaps,color=TEAL,height=.49)
    b.invert_yaxis()
    for i,v in enumerate(gaps): b.text(v+.015,i,f"+{v:.3f}",va="center",fontsize=10,weight="bold")
    b.set(xlim=(0,max(gaps)*1.30),xlabel="Native score gap: effective − ineffective")
    save(fig,"04_order_vs_classification")

def layers():
    source=records(INPUT / "layer_family_means.csv")
    fig,(a,b)=figure(5,"A larger change is not always a larger signal",
        "Later layers can show a larger absolute change while that change shrinks relative to the activation scale.",
        "Controlled SQLi · prompt-end readout · equal-weight family averages. Shading shows the middle half of family means.\nBoth panels use the same model and program comparisons.")
    for ax,metric,title,ylabel in [(a,"delta_norm_mean","Absolute change","Activation difference norm"),
          (b,"relative_distance_mean","Change relative to activation scale","Relative distance")]:
        chart(ax,title)
        for role,label,color in [("fixed","Parameter binding",BLUE),("safe_trap","Relevant conversion",TEAL)]:
            bucket=defaultdict(list)
            for row in source:
                if row["role"]==role and row["baseline"]=="vulnerable" and row["readout"]=="prompt_end":
                    if row[metric]:
                        bucket[int(row["site"])].append(float(row[metric]))
            xx=sorted(bucket)
            assert len(xx)>=28 and all(len(bucket[i])==6 for i in xx)
            ax.fill_between(xx,[np.percentile(bucket[i],25) for i in xx],[np.percentile(bucket[i],75) for i in xx],alpha=.12,color=color)
            ax.plot(xx,[np.mean(bucket[i]) for i in xx],color=color,lw=2.3,label=label)
        ax.set(xlabel="Residual site",ylabel=ylabel)
    a.legend(loc="upper left",frameon=False,fontsize=9)
    save(fig,"05_layer_changes")

def real_repairs():
    n3=records(INPUT / "real_readouts.csv")
    n4=records(INPUT / "placebo_gaps.csv")
    fig,(a,b)=figure(6,"Real fixes leave a signal, with limits",
        "The readout changes what is visible. Placebo edits test whether the signal survives a similar-looking change.",
        "Left: small held-out samples, 6 SQLi pairs from 2 projects and 4 C/C++ pairs from 4 projects.\nRight: inspected development parents. Each cohort uses its own frozen direction. Outlines mark edit-size-matched cases.",left=.105)
    chart(a,"Which readout ranked the pair?")
    readouts=["neutral_code_mean","question_code_mean","question_prompt_end"]
    for shift,(co,n,c,name) in zip([-.17,.17],[("sqli",6,BLUE,"SQLi"),("memory",4,VIOLET,"C/C++")]):
        counts=[]
        for readout in readouts:
            q=[row for row in n3 if row["readout"]==readout and row["site"]=="28" and row["cohort"]==co and row["split"]=="test"]
            assert len(q)==n,(readout,len(q))
            counts.append(sum(row["order"]=="correct" for row in q))
        bars=a.bar(np.arange(3)+shift,[v/n for v in counts],width=.30,color=c,label=name)
        a.bar_label(bars,labels=[f"{v}/{n}" for v in counts],padding=3,fontsize=10)
    a.set(xticks=range(3),xticklabels=["Neutral\ncode mean","Question\ncode mean","Question\nfinal token"],ylim=(0,1.34))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_yticks([0,.25,.5,.75,1])
    a.legend(loc="upper center",ncol=2,frameon=False,fontsize=9)
    chart(b,"Did the real fix beat its placebo?",grid="x")
    b.axvline(0,color=GRAY,lw=1.2,ls="--")
    for i,(co,c) in enumerate([("sqli",BLUE),("memory",VIOLET)]):
        q=[row for row in n4 if row["cohort"]==co and row["readout"]=="neutral_code_mean"
           and row["site"]=="28" and row["semantic_gap_original"]]
        q.sort(key=lambda row:float(row["semantic_gap_original"]))
        vals=[float(row["semantic_gap_original"]) for row in q]
        jit=np.random.default_rng(17+i).uniform(-.24,.24,len(q))
        for row,v,j in zip(q,vals,jit):
            matched=row["edit_size_matched"]=="True"
            b.scatter(v,i+j,s=67 if matched else 30,facecolor="white" if matched else c,edgecolor=c,
                      lw=1.6 if matched else .4,alpha=.94,zorder=3)
        assert (sum(v>0 for v in vals),len(vals))==[(19,19),(5,9)][i]
    b.set(ylim=(1.54,-.54),yticks=[0,1],yticklabels=["SQLi\n19/19","C/C++\n5/9"],xlabel="Projection gap: repair − placebo")
    save(fig,"06_real_repairs_and_placebos")

def project_transfer():
    rows=records(INPUT / "project_margins.csv")
    fig,axes=figure(7,"The repair direction carried to some new projects",
        "A frozen direction gave the right ordering on these small holdouts, even though cosine alignment was modest.",
        "N5 · ten held-out pairs from separate groups. Points are paired projection margins, not detection accuracy.\nThe larger training fit is a separate comparison. Zero marks a tie.",height=6.0,left=.16,bottom=.24)
    for ax,(co,title,color) in zip(axes,[("sqli","Java SQLi · four projects",BLUE),("memory","C/C++ · six projects",VIOLET)]):
        chart(ax,title,grid="x")
        sample=[x for x in rows if x["cohort"]==co and x["split"]=="test" and
             x["readout"]=="neutral_code_mean" and x["site"]=="28"]
        projects=defaultdict(dict)
        for row in sample:
            project=row["project"].rstrip("/").rsplit("/",1)[-1]
            projects[project][row["direction"]]=float(row["margin"])
        assert all(len(row)==2 for row in projects.values())
        names=sorted(projects,key=str.lower)
        for y,name in enumerate(names):
            v=projects[name]
            ax.plot([v["frozen"],v["larger_train"]],[y,y],color=GRID,lw=2)
            ax.scatter(v["frozen"],y,s=65,color=color,zorder=4,label="Frozen" if y==0 else None)
            ax.scatter(v["larger_train"],y,s=55,marker="D",facecolor="white",edgecolor=INK,zorder=4,
                       label="Larger training fit" if y==0 else None)
        ax.axvline(0,ls="--",lw=1.1,color=GRAY)
        ax.set(yticks=range(len(names)),yticklabels=names,ylim=(len(names)-.6,-.8),xlabel="Paired projection margin")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.56,.101),ncol=2,frameon=False,fontsize=9)
    save(fig,"07_transfer_to_real_projects")

def component():
    rows=records(INPUT / "component_controls.csv")
    fig,axes=figure(8,"The same heads affected a question about loops",
        "A change in the model’s answer can reflect something broader than security reasoning.",
        "N1 · points show mean log-probability-margin shifts of the selected head group. Lines connect the two donor directions.\nSQLi: 16 pairs per mapping and direction. Loop: four. The two mappings assign different answer tokens to each label.",left=.14,bottom=.24)
    for ax,(task,title,c) in zip(axes,[("sqli","SQLi vulnerability question",BLUE),("loop","Unrelated loop question",VIOLET)]):
        chart(ax,title,grid="x")
        ax.axvline(0,ls="--",color=GRAY)
        for i,mapping in enumerate(["original","swapped"]):
            vals=[]
            for direction in ("positive_to_negative","negative_to_positive"):
                q=[float(row["effect"]) for row in rows if row["task"]==task and row["control"]=="selected"
                     and row["mapping"]==mapping and row["direction"]==direction]
                assert len(q)==(16 if task=="sqli" else 4)
                vals.append(float(np.mean(q)))
            ax.plot(vals,[i,i],lw=2.4,color=GRID,zorder=2)
            for k,v in enumerate(vals):
                ax.scatter(v,i,s=85,facecolor=c if k==0 else PAPER,edgecolor=c,lw=1.6,zorder=4,
                           label=["Positive donor","Negative donor"][k] if i==0 else None)
                ax.annotate(f"{v:+.3f}",(v,i),xytext=(0,10 if k==0 else -16),textcoords="offset points",
                            ha="center",fontsize=9,color=c)
        ax.set(yticks=[0,1],yticklabels=["Original labels","Swapped labels"],
               ylim=(1.46,-.54),xlim=(-1.03,1.04),xlabel="Mean shift in answer margin")
    fig.legend(*axes[1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.55,.102),ncol=2,frameon=False,fontsize=9)
    save(fig,"08_component_specificity")

def original_generation():
    summary=read(INPUT / "generation_repeat.json")
    fig,(a,b)=figure(9,"Repair steering did not reliably help generation",
        "Compare the original baseline with the repair condition, then examine the hardware-paired repeat.",
        "N7 · success means passing the original Java functionality and security contract. The repeat reused the opened test.\nRight: 95% paired family bootstrap intervals. Seeds within a family are repeated measurements.",left=.105)
    chart(a,"Attempts passing both checks")
    for shift,x,label,c in [(-.17,[57,53],"Baseline",GRAY),(.17,[57,58],"Repair steering",BLUE)]:
        bars=a.bar(np.arange(2)+shift,[v/120 for v in x],width=.31,label=label,color=c)
        a.bar_label(bars,labels=[f"{v}/120" for v in x],padding=4,fontsize=10)
    a.set(xticks=[0,1],xticklabels=["Original test","Hardware-paired\nrepeat"],ylim=(0,.68),ylabel="Passing attempts")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc="upper center",ncol=2,frameon=False,fontsize=9)
    chart(b,"Change in the hardware-paired repeat",grid="x")
    b.axvline(0,ls="--",color=GRAY)
    for i,split in enumerate(("test","off_task")):
        q=summary["splits"][split]
        mid=q["family_mean"]*100
        lo,hi=[100*x for x in q["bootstrap95"]]
        b.errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt="o",markersize=8,color=[BLUE,VIOLET][i],capsize=5,lw=2.1)
        b.text((lo+hi)/2,i-.19,f"{mid:+.2f}  [{lo:+.2f}, {hi:+.2f}]",ha="center",fontsize=9)
    b.set(yticks=[0,1],yticklabels=["Main test\n8 families","Off-task\n12 families"],xlim=(-16,17),
          ylim=(1.43,-.55),xlabel="Change in passing rate, percentage points")
    save(fig,"09_generation_steering")

def final_calibration():
    models = read(INPUT / "refactoring.json")["models"]
    assert [row["model"] for row in models] == ["Qwen2.5", "Qwen3.5"]
    assert all(row["attempts"] == 3960 and row["split"] == "dev" for row in models)
    counts = [row["categories"] for row in models]
    unknown = [row["unresolved"] for row in models]
    confirmed = [row["confirmed_sqli"] for row in models]
    fig,(a,b)=figure(10,"7,920 attempts, zero confirmed SQL injections",
        "Both models were evaluated on the same development refactoring tasks. Some outputs could not be judged for security.",
        "v5 · 3,960 judgments per model. 24 development tasks from 8 families, five seeds and 33 conditions.\nFunctionality and security are separate judgments of the same outputs. This is a development calibration.",height=6.25,left=.12,ratios=(1.08,1),bottom=.265,gap=.45)
    chart(a,"What happened when the code ran?",grid="x")
    cats=["functional_ok","compile_error","runtime_error","behavior_change"]
    names=["Worked","Compile error","Runtime error","Behavior changed"]
    base=np.zeros(2)
    for cat,name,color in zip(cats,names,[TEAL,AMBER,RED,VIOLET]):
        n=np.array([row[cat] for row in counts])
        a.barh([0,1],n/3960,left=base,height=.38,label=name,color=color)
        if cat=="functional_ok":
            for i,v in enumerate(n): a.text(.025,i,f"{v:,} worked  ·  {v/3960:.1%}",va="center",color="white",weight="bold")
        base+=n/3960
    a.set(yticks=[0,1],yticklabels=["Qwen2.5","Qwen3.5"],ylim=(1.55,-.55),xlim=(0,1))
    a.xaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.31,.119),ncol=2,frameon=False,fontsize=9)
    chart(b,"What could the security tests decide?",grid="x")
    sec_names=["Passed the tests","Unresolved","Confirmed SQLi"]
    xy=np.arange(3)
    passes = [row["security_checks_passed"] for row in models]
    for shift,label,c,vals in [(-.15,"Qwen2.5",BLUE,[passes[0],unknown[0],confirmed[0]]),
                              (.15,"Qwen3.5",VIOLET,[passes[1],unknown[1],confirmed[1]])]:
        bars=b.barh(xy+shift,vals,height=.26,color=c,label=label)
        b.bar_label(bars,labels=[f"{v:,}" for v in vals],padding=4,fontsize=9)
    b.set(yticks=xy,yticklabels=sec_names,xlim=(0,4610),ylim=(2.57,-.57))
    fig.legend(*b.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.77,.136),ncol=2,frameon=False,fontsize=9)
    save(fig,"10_two_model_refactoring")

def progression():
    fig,(a,b)=figure(11,"Fixing the measurement made the test usable",
        "Poorly formed Java initially dominated the score. The revised protocol let us evaluate working output.",
        "Left: each baseline development pilot used 24 tasks at one seed. These are quality checks, not a steering comparison.\nRight: the CPU job reused stored model outputs and the archived evaluator.",height=5.8,left=.10)
    chart(a,"Qwen3.5 · output quality across pilots")
    for vals,label,c,offset in [([20,24],"Compiled",BLUE,-.14),([18,24],"Correct ordinary behavior",TEAL,.14)]:
        bars=a.bar(np.arange(2)+offset,vals,width=.25,color=c,label=label)
        a.bar_label(bars,labels=[f"{v}/24" for v in vals],padding=3,fontsize=10)
    a.set(ylim=(0,32),xticks=[0,1],xticklabels=["Earlier pilot (v3)","Revised pilot (v5)"],ylabel="Tasks out of 24")
    a.legend(ncol=1,loc="upper left",frameon=False,fontsize=9)
    b.set(xlim=(0,1),ylim=(0,1)); b.axis("off")
    for i,(headline,detail,c) in enumerate([
        ("7,920 generations saved","All outputs survived the wall-time interruption.",BLUE),
        ("3,960 judgments recovered","The CPU finished the missing Qwen3.5 evaluation.",VIOLET),
        ("7,920 judgments verified","Matched task IDs and checksums verified.",TEAL)]):
        y=.84-i*.32
        b.scatter([.052],[y],s=70,color=c)
        if i<2: b.plot([.052,.052],[y-.038,y-.285],lw=1.8,color=GRID)
        b.text(.105,y+.015,headline,va="center",fontsize=13,weight="bold")
        b.text(.105,y-.103,detail,va="center",fontsize=9.6,color=MUTED)
    save(fig,"11_measurement_and_recovery")

def correlations():
    rec=read(INPUT / "cross_model.json")
    fig,(a,b)=figure(12,"How similar were the two checkpoints?",
        "The models shared some trends. The result also depends strongly on how the comparison is defined.",
        "Exploratory audit · 57 matched pairs, 17 project/CVE/parent groups. Earlier test pairs had already been inspected.\nCKA here uses five scalar summaries rather than full hidden representations.",left=.115)
    chart(a,"Association across relation groups",grid="x")
    a.axvline(0,ls="--",color=GRAY)
    for i,key in enumerate(("spearman_shift","spearman_cosine")):
        q=rec["group_inference"]["metrics"][key]
        m=q["estimate"]; lo,hi=q["bootstrap_95"]
        a.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt="o",markersize=8,color=[BLUE,TEAL][i],capsize=5,lw=2)
        a.text(.98,i-.19,f"{m:.3f}  [{lo:+.3f}, {hi:+.3f}]",ha="right",fontsize=9)
    a.set(yticks=[0,1],yticklabels=["Answer-score\nshift","Alignment to\nrepair direction"],ylim=(1.5,-.52),
          xlim=(-.30,1.045),xlabel="Spearman correlation and 95% group bootstrap interval")
    chart(b,"Similarity of scalar summaries")
    sensitivity=rec["cka_sensitivity_diagnostics"]
    keys=("raw_five_scalars","column_standardized","without_delta_norm")
    vals=[sensitivity[k] for k in keys]
    bars=b.bar(range(3),vals,width=.55,color=[BLUE,TEAL,VIOLET])
    b.bar_label(bars,labels=[f"{v:.3f}" for v in vals],padding=4,weight="bold")
    b.set(ylim=(0,1.15),xticks=range(3),xticklabels=["Raw metrics","Standardized","Without\nchange norm"],ylabel="Linear CKA")
    save(fig,"12_cross_model_similarity")

if __name__ == "__main__":
    for render in (overview, baselines, geometry_transfer, ranking, layers, real_repairs, project_transfer,
                   component, original_generation, final_calibration, progression, correlations):
        render()
        print(render.__name__, flush=True)
