"""Terminal layout for the training and saved-model commands."""
from rich import box
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from train_computer_vision import console


def header(mode,device,details,dataset="CBIS-DDSM"):
    body=Text()
    body.append(dataset,style="bold cyan")
    body.append("   /   "+mode+"\n",style="bold white")
    body.append(device,style="bright_blue")
    if details:
        body.append("   |   "+details)
    console.print(Panel(body,border_style="cyan",box=box.ROUNDED,padding=(0,1)))


def table(title,*names):
    t=Table(title=title,title_justify="left",title_style="bold cyan",
            box=box.SIMPLE_HEAD,header_style="bold",padding=(0,1),highlight=False)
    for i,name in enumerate(names):
        t.add_column(name,justify="right" if i else "left",no_wrap=True)
    return t


def metrics(rows):
    t=table("Breast ensemble","Metric",*rows)
    for name,k in [("Accuracy","accuracy"),("Balanced accuracy","balanced_accuracy"),
                   ("Sensitivity","sensitivity"),("Specificity","specificity"),("F1","f1"),("ROC AUC","auc")]:
        t.add_row(name,*[format(m[k],".3f" if k=="auc" else ".1%") for m in rows.values()])
    console.print(t)
    if "Test" in rows:
        (tn,fp),(fn,tp)=rows["Test"]["cm"]
        cm=table(f"Test  /  {tn+fp+fn+tp:,} images","Actual / predicted","Nonmalignant","Malignant")
        cm.add_row("Nonmalignant",str(tn),str(fp))
        cm.add_row("Malignant",str(fn),str(tp))
        console.print(cm)


def prediction(paths,value,cut):
    body=Text()
    for p in paths:
        body.append(f"{p.parent.name}  /  {p.name}\n",style="cyan")
    body.append("\nModel prediction   ",style="bold")
    body.append("Malignant" if value>=cut else "Nonmalignant",style="bold yellow")
    body.append(f"\nDecision score     {value:.5f}\nThreshold          {cut:.5f}")
    body.append("\n\nResearch only. The score is not a probability.",style="italic")
    console.print(Panel(body,title="Multiview ensemble",title_align="left",border_style="cyan",
                        padding=(0,1),expand=False))
