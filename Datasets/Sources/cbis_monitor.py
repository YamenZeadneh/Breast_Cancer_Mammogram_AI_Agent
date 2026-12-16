"""Live view of the CBIS-DDSM worker. Closing this monitor leaves it running."""
import json,sys,msvcrt,shutil,subprocess,time
from collections import deque
from rich.console import Console,Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress,BarColumn,TaskProgressColumn,TextColumn
from rich.table import Table
from cbis_data import OUT,CACHE,ROOT, HERE, GIB, read_plan

console=Console()


def active():
    with (CACHE/"download.lock").open("a+b") as f:
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return True
        msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        return False


def main():
    if "resume" in sys.argv and not active():
        with (CACHE/"download.log").open("a") as out,(CACHE/"errors.log").open("a") as err:
            subprocess.Popen([sys.executable,"-B","-u",str(HERE/"download_cbis.py")],
                             stdout=out,stderr=err,stdin=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        time.sleep(2)
    rows=read_plan()
    patients={}
    for row in rows:
        patients.setdefault(row["patient"],set()).add(row["ID"])
    expected=sum(r["full"]["size"] for r in rows)
    progress=Progress(TextColumn("[cyan]Downloads"),BarColumn(bar_width=None),TaskProgressColumn(),
                      auto_refresh=False,console=console)
    task=progress.add_task("verified",total=len(rows))
    samples=deque(maxlen=31)
    def render():
        files=list((ROOT/"Images").glob("*/*.dcm"))
        size=sum(p.stat().st_size for p in files)
        ready={p.stem for p in (CACHE/"verified").glob("*.json")}
        flagged={p.stem for p in (CACHE/"review").glob("*.json")}-ready
        present={p.stem for p in files}
        converted = {p.stem for p in (OUT/"Images").glob("*/*.json") if p.with_suffix(".png").is_file()}
        present |= converted
        ready &= present
        flagged &= present
        done=len(ready|flagged)
        finished=sum(ids<=(ready|flagged) for ids in patients.values())
        failed=CACHE/"failed.json"
        unresolved=len(set(json.loads(failed.read_text()))-ready-flagged) if failed.exists() else 0
        now=time.monotonic()
        samples.append((now,size,done))
        elapsed=max(.01,now-samples[0][0])
        speed=max(0,(size-samples[0][1])/elapsed)
        count=done-samples[0][2]
        eta=(len(rows)-done)*elapsed/count if count>0 else None
        running=active()
        state="[yellow]Downloaded | ROI review needed" if done==len(rows) and flagged else "[green]Complete" if done==len(rows) else "[cyan]Downloading" if running else "[yellow]Stopped"
        free = shutil.disk_usage(ROOT).free / GIB
        if not running and done < len(rows) and free < 10.5:
            state = "[yellow]Paused - low disk space"
        progress.update(task,completed=done)
        table=Table.grid(padding=(0,2))
        table.add_row("Patients",f"{finished:,} / {len(patients):,}","ROI review",str(len(flagged)))
        table.add_row("Processed PNG",str(len(converted)),"PNG only",str(len(converted-{p.stem for p in files})))
        table.add_row("DICOM",f"{len(files):,} / {len(rows):,}","With ROI verified",f"{len(ready):,}")
        table.add_row("Missing images",str(len(rows)-len(present)),"Download errors",str(unresolved))
        table.add_row("Originals",f"{size/GIB:.2f} GiB","Planned",f"{expected/GIB:.2f} GiB")
        table.add_row("Disk rate (60s)",f"{speed/2**20:.2f} MiB/s" if speed else "--" if not running else "Sampling..." if elapsed<10 else "Waiting",
                      "Est. left",f"{int(eta//3600)}h {int(eta%3600//60):02}m" if running and eta else "--")
        table.add_row("Disk free",f"{free:.2f} GiB","Stop below","10.5 GiB")
        return Panel(Group(progress,table),title=f"TCIA   |   CBIS-DDSM   |   {state}[/]",
                     subtitle="D:   /   CBIS-DDSM   /   Ctrl+C closes this view",border_style="cyan",expand=False)
    if "once" in sys.argv:
        console.print(render())
        return
    with Live(render(),console=console,auto_refresh=False) as live:
        while True:
            time.sleep(2)
            live.update(render(),refresh=True)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
