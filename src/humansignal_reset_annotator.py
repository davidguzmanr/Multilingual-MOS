"""Delete one annotator's annotations in a HumanSignal project so the tasks return to their queue empty (a full restart),
leaving every other annotator's annotations untouched. Every annotation is first fetched and saved to a JSON backup.
Deletion is irreversible: run with --dry-run first (backs up and lists, deletes nothing), then with --yes.

    python src/humansignal_reset_annotator.py --csv data/annotations/Yoruba.csv --annotator someone@example.com --dry-run
    python src/humansignal_reset_annotator.py --csv data/annotations/Yoruba.csv --annotator someone@example.com --yes
"""
import argparse, json, os, sys, time
import pandas as pd, requests

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--csv", required=True, help="HumanSignal export of the project"); ap.add_argument("--annotator", required=True)
ap.add_argument("--host", default="https://app.humansignal.com"); ap.add_argument("--backup", help="JSON backup path (default data/annotation-qc/backup_<export>_<annotator>.json)")
ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--yes", action="store_true", help="actually delete")
a = ap.parse_args()
if not (a.dry_run or a.yes): sys.exit("pass --dry-run or --yes")
d = pd.read_csv(a.csv); d = d[d.annotator == a.annotator]
ids = d.annotation_id.astype(int).tolist(); tasks = d.id.astype(int).tolist()
print(f"{len(ids)} annotations by {a.annotator} in {a.csv}")
key = os.environ.get("HUMANSIGNAL_API_KEY") or sys.exit("set HUMANSIGNAL_API_KEY")
hdr = {"Authorization": f"Token {key}"}; s = requests.Session()


def call(method, url, ok=(200, 204, 404)):
    for attempt in range(5):
        try:
            r = s.request(method, url, headers=hdr, timeout=180)
            if r.status_code in ok: return r
            print(f"   HTTP {r.status_code} {r.text[:120]}, retry {attempt + 1}")
        except requests.exceptions.RequestException as e: print(f"   {type(e).__name__}, retry {attempt + 1}")
        time.sleep(10 * (attempt + 1))
    raise SystemExit(f"{method} {url} kept failing")


backup = a.backup or f"{os.path.dirname(os.path.abspath(__file__))}/../data/annotation-qc/backup_{os.path.basename(a.csv).split('.')[0]}_{a.annotator.split('@')[0]}.json"
records = []
for n, i in enumerate(ids, 1):
    r = call("GET", f"{a.host}/api/annotations/{i}")
    records.append(r.json() if r.status_code == 200 else dict(id=i, missing=True))
    if n % 100 == 0: print(f"  fetched {n}")
json.dump(records, open(backup, "w"), indent=1)
present = [x for x in records if not x.get("missing")]
print(f"backed up {len(present)} annotations ({len(records) - len(present)} already gone) to {os.path.normpath(backup)}")
wrong = [x["id"] for x in present if x.get("completed_by") and str(x.get("completed_by")) not in {str(u) for u in {x2.get("completed_by") for x2 in present}}]
owners = {x.get("completed_by") for x in present}; print(f"completed_by user ids in the backup: {owners}")
if len(owners) > 1: sys.exit("annotations belong to more than one user id; refusing to delete")
if a.dry_run: print("dry run: nothing deleted"); sys.exit()
deleted = 0
for n, x in enumerate(present, 1):
    r = call("DELETE", f"{a.host}/api/annotations/{x['id']}"); deleted += r.status_code in (204, 200)
    if n % 50 == 0: print(f"  deleted {n}")
print(f"deleted {deleted}/{len(present)} annotations")
t = call("GET", f"{a.host}/api/tasks/{tasks[0]}").json()
print(f"task {tasks[0]} now: is_labeled={t.get('is_labeled')} total_annotations={t.get('total_annotations')} annotators={[x['email'] for x in t.get('annotators', [])]}")
